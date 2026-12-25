"""Packs the hand for the page: one small binary file and one JSON file that says what is in it.

    python tools/landing/pack.py <work folder> <asset folder>
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from letters import FINGERS, Hand, turn  # noqa: E402


def room(hand, pose):
    """The box a shape fills on the page, seen from the front, measured from its wrist (metres)."""
    P, R = hand.world(hand.local({f: pose[f] for f in FINGERS}))
    yaw, lean, *wrist = pose["arm"]
    J = hand.joints
    at = ((P[J] + np.einsum("nkij,nkj->nki", R[J], hand.pos[:, None] - hand.rest[J])) * hand.weights[..., None]).sum(1)
    if any(wrist):                                                     # the wrist turns everything past it
        W = turn(hand.axes["wrist"][0], np.radians(wrist[0])) @ turn(hand.axes["wrist"][1], np.radians(wrist[1]))
        bent = at @ W.T
        k = np.clip((at[:, 1:2] + 0.012) / 0.024, 0, 1)
        at = at * (1 - k) + bent * k
    at = at @ turn([0, 1, 0], np.radians(yaw)).T @ turn([0, 0, 1], -np.radians(lean)).T
    lo, hi = at.min(0), at.max(0)
    return [round(float(v), 4) for v in (lo[0], hi[0], lo[1], hi[1])]


def smooth(values, tri, rounds):
    """Averages a value per vertex with its neighbours', a few times."""
    e = np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]
    e = np.r_[e, e[:, ::-1]]
    count = np.bincount(e[:, 0], minlength=len(values)) + 1
    for _ in range(rounds):
        values = (values + np.bincount(e[:, 0], values[e[:, 1]], len(values))) / count
    return values


def main(work, out):
    work, out = Path(work), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    m, info = np.load(work / "hand.npz"), json.loads((work / "hand.json").read_text())
    letters = json.loads((work / "letters.json").read_text())
    pos, nor, uv, tri = m["pos"], m["nor"], m["uv"], m["tri"]
    n, reach = len(pos), float(np.abs(pos).max())
    # vertices that sit on a seam of the skin picture are doubled; weld them for smoothing
    _, one = np.unique(pos.round(5), axis=0, return_inverse=True)
    one = one.ravel()
    side = np.clip((nor[:, 2] + 0.15) / 0.5, 0, 1)
    mean = np.bincount(one, side) / np.bincount(one)
    palm = smooth(mean, one[tri], 6)[one]
    shade = work / "shade.npz"
    ao = np.load(shade) if shade.is_file() else {}
    parts = [
        ("pos", (pos / reach * 32767).round().astype("<i2"), 3),
        ("nor", np.c_[(nor * 127).round(), np.zeros(n)].astype("i1"), 4),
        ("uv", (np.clip(uv, 0, 1) * 65535).round().astype("<u2"), 2),
        ("joints", m["joints"].astype("u1"), 4),
        ("weights", (m["weights"] * 255).round().astype("u1"), 4),
        ("skin", np.c_[m["open"], m["thick"], (palm * 255).round(), np.zeros(n)].astype("u1"), 4),
        ("tri", tri.astype("<u2"), 1),
        ("ao", np.concatenate([ao[k] if k in ao else np.full(n, 255, "u1") for k in letters]).astype("u1"), 1),
    ]
    # the light hand for crowds, posed: the same corners once per pose
    light = np.load(work / "light.npz")
    crowd = [k[4:] for k in light.files if k.startswith("pos_")]
    parts += [
        ("cpos", np.concatenate([(light[f"pos_{k}"] / reach * 32767).round() for k in crowd]).clip(-32767, 32767).astype("<i2"), 3),
        ("cnor", np.concatenate([np.c_[(light[f"nor_{k}"] * 127).round(), np.zeros(len(light["col"]))] for k in crowd]).astype("i1"), 4),
        ("ccol", np.concatenate([np.c_[light["col"], light[f"ao_{k}"]] for k in crowd]).astype("u1"), 4),
        ("ctri", light["tri"].astype("<u2"), 1),
    ]
    blob, table = b"", {}
    for name, a, width in parts:
        blob += b"\0" * (-len(blob) % 4)
        table[name] = [len(blob), a.size, width]
        blob += a.tobytes()
    (out / "hand.bin").write_bytes(blob)
    hand = Hand(work)
    for pose in letters.values():
        pose["box"] = room(hand, pose)
    keep = {k: info[k] for k in ("bones", "parent", "rest", "tips", "axes", "bent")}
    (out / "hand.json").write_text(json.dumps(dict(**keep, reach=reach, count=n, crowd=crowd, parts=table, letters=letters), separators=(",", ":")))
    for name in ("colour", "normal", "surface"):
        shutil.copy(work / f"{name}.webp", out / f"{name}.webp")
    print("hand.bin", len(blob) // 1024, "KB, hand.json", (out / "hand.json").stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main(*sys.argv[1:3])
