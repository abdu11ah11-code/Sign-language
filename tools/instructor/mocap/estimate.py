"""Stage 2: 3D hands and body for every frame of every reference clip, on the graphics card.

    python estimate.py hands   # wrist and 24 finger joints, per hand
    python estimate.py body    # shoulders, elbows, wrists, torso and head in depth

Models: NVIDIA EgoHand v1 (OpenMDW-1.1) and the GEM-X body model (NVIDIA Open Model License; code
Apache 2.0). Output is camera space in metres.
Nothing here decides what a sign is: these are measurements, checked later by ``checks.py``.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from boxes import SIDES, recentre, squares  # noqa: E402

ROOT = Path(__file__).resolve().parents[3] / ".build"


def load(task):
    from gem.pose.api import body_config, build_pose_model, convert_pose_state_dict, hand_config
    from gem.pose.predictor import PoseInferenceConfig, PosePredictor
    from safetensors.torch import load_file

    release = hand_config() if task == "hand" else body_config()
    name = "egohand_fp16" if task == "hand" else "body_fp16"
    state = load_file(ROOT / "weights" / f"{name}.safetensors", device="cuda")
    state = convert_pose_state_dict(state, task=task)
    with torch.device("meta"):
        model = build_pose_model(release)
    model.load_state_dict(state, strict=True, assign=True)
    model = model.cuda().eval()
    # The large image encoder runs in half precision; the geometry heads keep full precision.
    for child, part in model.named_children():
        if child != "backbone":
            part.float()
    assets = ROOT / "gemx" / "assets" / "soma"
    if task == "hand":
        from gem.pose.geometry.hand import HandGeometry
        geometry = HandGeometry(assets)
    else:
        from gem.pose.geometry.body import BodyGeometry
        geometry = BodyGeometry(assets, device="cuda", scale_parameterization="packed")
    camera = {k: v for k, v in (release.conditioning or {}).items()
              if k in {"camera_mode", "focal_length", "focal_length_mode"}}
    return PosePredictor(model, geometry, PoseInferenceConfig(**{**camera, **release.inference}))


def frames(path):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def camera(w, h):
    """A webcam's usual field of view; the distance it implies cancels out in the retarget."""
    f = 1.15 * max(w, h)
    return torch.tensor([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=torch.float32)


def run(predictor, images, boxes, k, right=None, batch=32):
    keep = []
    for i in range(0, len(images), batch):
        im, bb = images[i:i + batch], torch.tensor(boxes[i:i + batch])
        kk = k[None].expand(len(im), -1, -1)
        r = None if right is None else torch.full((len(im),), right, dtype=torch.bool)
        with torch.autocast("cuda", dtype=torch.float16):
            data = predictor.prepare(im, bb, kk, right_hand=r)
            out = predictor.predict_batch(data)
        row = {"joints": out.joints_camera, "trans": out.camera_translation}
        for key in ("wrist_orient", "hand_pose", "global_orient", "body_pose"):
            if key in out.parameters:
                row[key] = out.parameters[key]
        kp = out.head.auxiliary.get("kp2d") if right is not None else None
        if kp is not None:
            mu = kp["mu"].float().clone()
            if right:
                mu[..., 0] *= -1  # the crop was flipped; put the points back in the picture
            row["kp"] = mu * bb[:, None, 2:].to(mu) + bb[:, None, :2].to(mu)
            row["kp_seen"] = kp["presence"].float()
            if "sigma" in kp:
                row["kp_sigma"] = kp["sigma"].float()
        keep.append({a: b.detach().float().cpu().numpy() for a, b in row.items()})
    return {a: np.concatenate([r[a] for r in keep]) for a in keep[0]}


def body_box(track, wh):
    """A square around the head, shoulders and hands."""
    p = track["pose"][:, :25, :2] * wh
    q = np.clip(p, 0, np.asarray(wh))
    lo, hi = np.nanmin(q, (0, 1)), np.nanmax(q, (0, 1))
    size = float(max(hi - lo) * 1.1)
    return np.tile([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, size], (len(p), 1)).astype(np.float32)


def raised(track, wh, side, reach=8):
    """The frames in which this hand is up in signing space, with a margin around them."""
    p = track["pose"]
    unit = np.nanmedian(np.linalg.norm((p[:, 11, :2] - p[:, 12, :2]) * wh, axis=1)) / wh[1]
    floor = np.nanmedian(p[:, 11:13, 1]) + 1.25 * unit
    seen = np.isfinite(track["lh" if side == "left" else "rh"]).all((1, 2))
    up = (p[:, 15 if side == "left" else 16, 1] < floor) | seen
    return np.convolve(up, np.ones(2 * reach + 1), mode="same") > 0


def spread(rows, on, n):
    """Results for the frames in ``on``, with NaN everywhere else."""
    out = {}
    for key, v in rows.items():
        full = np.full((n, *v.shape[1:]), np.nan, np.float32)
        full[on] = v
        out[key] = full
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["hands", "body"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out_dir = ROOT / "ref" / a.task
    out_dir.mkdir(exist_ok=True)
    videos = {g: v for v in (ROOT / "ref" / "videos").glob("*.mp4") for g in [v.stem]}
    index = json.loads((ROOT / "ref" / "index.json").read_text())
    model = None
    began, count = time.time(), 0
    while True:
        todo = [g for g in index if (not a.only or g in a.only)
                and (a.force or not (out_dir / f"{g}.npz").exists())]
        ready = [g for g in todo if (ROOT / "ref" / "mp" / f"{g}.npz").exists()]
        if not todo:
            break
        if not ready:
            time.sleep(10)
            continue
        for g in ready:
            track = dict(np.load(ROOT / "ref" / "mp" / f"{g}.npz", allow_pickle=False))
            images = frames(videos[Path(index[g]).stem])
            h, w = images[0].shape[:2]
            wh, k = np.array([w, h]), camera(w, h)
            n = min(len(images), len(track["pose"]))
            images = images[:n]
            track = {a_: (b[:n] if getattr(b, "ndim", 0) else b) for a_, b in track.items()}
            model = model or load("hand" if a.task == "hands" else "body")
            res = {"wh": wh, "K": k.numpy()}
            if a.task == "hands":
                for s in SIDES:
                    on = raised(track, wh, s)
                    box, found = squares(track, s, wh)
                    res[f"{s}_on"], res[f"{s}_tracked"] = on, found
                    if on.any():
                        pick = [im for im, u in zip(images, on) if u]
                        r = run(model, pick, box[on], k, right=s == "right")
                        # A second look, better centred, where the first one was off.
                        moved, redo = recentre(box[on], r["kp"], r["kp_seen"], wh)
                        if redo.any():
                            again = run(model, [im for im, u in zip(pick, redo) if u], moved[redo], k, right=s == "right")
                            for x, v in again.items():
                                r[x][redo] = v
                            box[np.flatnonzero(on)[redo]] = moved[redo]
                        res.update({f"{s}_{x}": v for x, v in spread(r, on, n).items()})
                    res[f"{s}_box"] = box
            else:
                # The arms move slowly enough for every second frame; the hands need all of them.
                on = (raised(track, wh, "left") | raised(track, wh, "right")) & (np.arange(n) % 2 == 0)
                r = run(model, [im for im, u in zip(images, on) if u], body_box(track, wh)[on], k)
                res.update(on=on, **spread(r, on, n))
            np.savez_compressed(out_dir / f"{g}.npz", **res)
            count += n
            print(g, n, f"{count / (time.time() - began):.1f} frames/s", flush=True)
        if a.force:
            break
    print("done", count, flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    main()
