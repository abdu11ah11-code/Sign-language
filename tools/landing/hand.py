"""Cuts the instructor's right hand out of ``instructor.glb`` for the landing page.

The hand is turned so the forearm points up and the palm faces the viewer, its skin is moved
to a small picture of its own, and every joint gets the axes it really bends about, so a
handshape is a short list of degrees (see ``letters.json``).

    python tools/landing/hand.py <out folder>
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

STATIC = Path("src/sign_bridge/ui/static")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
BONES = ["lowerarm_r", "hand_r"] + [f"{f}_0{k}_r" for f in FINGERS for k in (1, 2, 3)]
PARENT = [-1, 0] + [p for i in range(5) for p in (1, 2 + 3 * i, 3 + 3 * i)]
TYPES = {5126: np.float32, 5121: np.uint8, 5123: np.uint16, 5125: np.uint32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class Glb:
    def __init__(self, path):
        raw = Path(path).read_bytes()
        size = struct.unpack_from("<I", raw, 12)[0]
        self.j, self.bin = json.loads(raw[20:20 + size]), raw[28 + size:]

    def read(self, i):
        a = self.j["accessors"][i]
        v, n, t = self.j["bufferViews"][a["bufferView"]], WIDTH[a["type"]], TYPES[a["componentType"]]
        start, step = v.get("byteOffset", 0) + a.get("byteOffset", 0), n * np.dtype(t).itemsize
        row = v.get("byteStride", 0) or step
        rows = np.frombuffer(self.bin, np.uint8, row * a["count"] - (row - step), start)
        if row != step:
            rows = np.lib.stride_tricks.as_strided(rows, (a["count"], step), (row, 1)).copy()
        return np.frombuffer(rows.tobytes(), t).reshape(-1, n)

    def mesh(self, name):
        p = next(m for m in self.j["meshes"] if m["name"] == name)["primitives"][0]
        joints = [self.j["nodes"][n]["name"] for n in self.j["skins"][0]["joints"]]
        return {k: self.read(v) for k, v in p["attributes"].items()}, self.read(p["indices"]).reshape(-1, 3).astype(int), joints


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rest = {k: np.array(v) for k, v in json.loads((STATIC / "skeleton.json").read_text())["rest"].items()}
    A, tri, joints = Glb(STATIC / "instructor.glb").mesh("skin_arms")
    pos, nor, uv, col = A["POSITION"].astype(float), A["NORMAL"].astype(float), A["TEXCOORD_0"].astype(float), A["COLOR_0"]

    # -- weights on the 17 bones of one forearm and hand ----------------------------------------
    where = {n: BONES.index(n) if n in BONES else 0 for n in joints}
    W = np.zeros((len(pos), len(BONES)))
    for k in range(4):
        np.add.at(W, (np.arange(len(pos)), [where[joints[i]] for i in A["JOINTS_0"][:, k]]), A["WEIGHTS_0"][:, k] / 255)
    right = pos[:, 0] < 0

    # -- skin islands of the right hand; the forearm above them is under the sleeve -------------
    n = len(pos)
    links = np.r_[tri[:, :2], tri[:, 1:]]
    _, lab = connected_components(coo_matrix((np.ones(len(links)), links.T), shape=(n, n)), False)
    keep = np.zeros(n, bool)
    islands = []
    for i in np.unique(lab):
        q = lab == i
        if not right[q].all() or W[q][:, 1:].sum() < 0.3 * q.sum():
            continue
        keep |= q
        islands.append(q)

    # -- hand space: wrist at the origin, forearm up (y), palm to the viewer (z) -----------------
    wrist, elbow = rest["hand_r"], rest["lowerarm_r"]
    ahead, across = unit(rest["middle_01_r"] - wrist), unit(rest["index_01_r"] - rest["pinky_01_r"])
    palm = -unit(np.cross(ahead, across))
    up = unit(wrist - elbow)
    face = unit(palm - up * (palm @ up))
    R = np.stack([np.cross(up, face), up, face])          # rows: right, up, towards the viewer
    P = {k: R @ (rest[k] - wrist) for k in rest if k.endswith("_r")}
    pos, nor = (pos - wrist) @ R.T, nor @ R.T
    palm, across, ahead = R @ palm, R @ across, R @ ahead

    # -- the axes of every joint, and how bent it is in the model's own pose ---------------------
    axes, bent = {}, {}
    fore = np.array([0.0, 1.0, 0.0])
    axes["wrist"] = [unit(np.cross(fore, palm)), unit(np.cross(fore, unit(across - fore * (across @ fore))))]
    for f in FINGERS:
        q = [P[f"{f}_0{k}_r"] for k in (1, 2, 3)] + [P[f"{f}_tip_r"]]
        along = [unit(q[k + 1] - q[k]) for k in range(3)]
        hinge = []
        for k in range(3):
            w = W[:, BONES.index(f"{f}_0{k + 1 if f != 'thumb' else 3}_r")]
            c = pos[keep & (w > 0.6)]
            c = c - c.mean(0)
            c = c - np.outer(c @ along[k], along[k])
            wide = np.linalg.eigh(c.T @ c)[1][:, 2]
            if f != "thumb":
                ref = unit(np.cross(along[k], palm))
                wide = wide * np.sign(wide @ ref)
                wide = unit(0.5 * wide + 0.5 * ref) if k else ref
            else:
                nail = wide * np.sign(wide @ across)
                wide = np.cross(nail, along[k])
            hinge.append(unit(wide - along[k] * (wide @ along[k])))
        base = [ahead] + along
        lean = []
        for k in range(3):
            a, b, h = base[k], along[k], hinge[k]
            if k == 0 and f != "thumb":
                a = unit(palm * 0 + ahead)
            a, b = unit(a - h * (a @ h)), unit(b - h * (b @ h))
            lean.append(float(np.degrees(np.arctan2(np.cross(a, b) @ h, a @ b))))
        bent[f] = lean
        axes[f] = hinge
        if f != "thumb":
            axes[f + "_side"] = [unit(np.cross(along[0], unit(across - along[0] * (across @ along[0]))))]

    # -- a skin picture of its own ---------------------------------------------------------------
    big, pad, wide = 4096, 10, 1600
    boxes = []
    for q in islands:
        lo, hi = np.floor(uv[q].min(0) * big).astype(int) - pad, np.ceil(uv[q].max(0) * big).astype(int) + pad
        boxes.append([q, lo, hi - lo])
    boxes.sort(key=lambda b: -b[2][1])
    x = y = shelf = 0
    for b in boxes:
        if x + b[2][0] > wide:
            x, y, shelf = 0, y + shelf, 0
        b.append(np.array([x, y]))
        x, shelf = x + b[2][0], max(shelf, b[2][1])
    size = np.array([wide, int(np.ceil((y + shelf) / 64) * 64)])
    new = uv.copy()
    for q, lo, _, at in boxes:
        new[q] = (uv[q] * big - lo + at) / size
    print("skin picture", size, "islands", len(boxes))

    def cover(shape, scale):
        """Which pixels of the new picture carry skin (the drawn triangles)."""
        from PIL import ImageDraw
        im = Image.new("L", (shape[0], shape[1]))
        d = ImageDraw.Draw(im)
        for t in tri[keep[tri].all(1)]:
            d.polygon([tuple(p) for p in new[t] * size / scale], fill=255, outline=255)
        return np.array(im) > 0

    for name, scale, quality in (("colour", 1, 88), ("normal", 1, 90), ("surface", 2, 82)):
        src = Image.open(STATIC / f"instructor/arms_{name}.webp").convert("RGB")
        if src.width != big:
            src = src.resize((big, big), Image.LANCZOS)
        im = Image.new("RGB", tuple(size))
        for q, lo, wh, at in boxes:
            im.paste(src.crop((*lo, *(lo + wh))), tuple(at))
        if scale != 1:
            im = im.resize(tuple(size // scale), Image.LANCZOS)
        a = np.array(im)
        on = cover(im.size, scale)
        near = distance_transform_edt(~on, return_distances=False, return_indices=True)
        im = Image.fromarray(a[near[0], near[1]])            # skin colour runs on past every edge
        im.save(out / f"{name}.png")
        im.save(out / f"{name}.webp", quality=quality, method=6)
        print(name, im.size, (out / f"{name}.webp").stat().st_size // 1024, "KB")

    # -- the mesh --------------------------------------------------------------------------------
    order = np.flatnonzero(keep)
    back = -np.ones(n, int)
    back[order] = np.arange(len(order))
    faces = back[tri[keep[tri].all(1)]]
    top = np.argsort(-W[order], 1)[:, :4]
    ww = np.take_along_axis(W[order], top, 1)
    ww /= ww.sum(1, keepdims=True)
    np.savez(out / "hand.npz", pos=pos[order], nor=nor[order], uv=new[order], tri=faces, joints=top, weights=ww,
             open=col[order, 0], thick=col[order, 1])
    data = dict(bones=[b[:-2] for b in BONES], parent=PARENT, rest=[P[b].round(6).tolist() for b in BONES],
                tips={f: P[f"{f}_tip_r"].round(6).tolist() for f in FINGERS},
                axes={k: [a.round(5).tolist() for a in v] for k, v in axes.items()},
                bent={k: [round(a, 1) for a in v] for k, v in bent.items()}, size=size.tolist())
    (out / "hand.json").write_text(json.dumps(data))
    print("vertices", len(order), "triangles", len(faces))
    print("lowest forearm point", pos[order, 1].min().round(3), "highest", pos[order, 1].max().round(3))
    print("thumb side", P["index_01_r"].round(3), P["pinky_01_r"].round(3), P["thumb_tip_r"].round(3))
    print("bent", data["bent"])


if __name__ == "__main__":
    main(sys.argv[1])
