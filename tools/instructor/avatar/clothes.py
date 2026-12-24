"""Stage 2 of the character: fits the shirt and trousers to this body, keeping their folds.

    blender -b --factory-startup -P clothes.py -- <folder with body.npz, shirt.npz, pants.npz>

Cloth is moved with the body it lies on, then pushed out of the skin with a smoothed correction, so
a fold stays a fold. Also lists the skin that the clothes cover, which is then left out.
"""
import os
import sys

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

folder = sys.argv[sys.argv.index("--") + 1]
body = np.load(os.path.join(folder, "body.npz"))
base, shaped, slot = body["verts"], body["shaped"], body["slot"]
skin = body["quads"][np.isin(slot, [1, 2])]


def vertex_normals(v, quads):
    n = np.cross(v[quads[:, 2]] - v[quads[:, 0]], v[quads[:, 3]] - v[quads[:, 1]])
    out = np.zeros_like(v)
    for k in range(4):
        np.add.at(out, quads[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def smoother(n, quads):
    a = np.concatenate([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]])
    a = np.unique(np.sort(a, 1), axis=0)
    deg = np.zeros(n)
    np.add.at(deg, a[:, 0], 1), np.add.at(deg, a[:, 1], 1)

    def step(x, k):
        for _ in range(k):
            s = np.zeros_like(x)
            np.add.at(s, a[:, 0], x[a[:, 1]]), np.add.at(s, a[:, 1], x[a[:, 0]])
            x = 0.5 * x + 0.5 * s / deg.reshape(-1, *[1] * (x.ndim - 1))
        return x
    return step, a


tris = np.concatenate([skin[:, [0, 1, 2]], skin[:, [0, 2, 3]]])
tree = BVHTree.FromPolygons(shaped.tolist(), tris.tolist())
kd = KDTree(len(base))
used = np.unique(skin)
for i in used:
    kd.insert(base[i], int(i))
kd.balance()
move = shaped - base
norm = vertex_normals(shaped, skin)
covered = np.zeros(len(shaped), bool)

for name, gap in (("shirt", 0.0055), ("pants", 0.004)):
    c = np.load(os.path.join(folder, name + ".npz"))
    v, quads = c["verts"].copy(), c["quads"]
    step, edges = smoother(len(v), quads)
    d = np.zeros_like(v)
    for i, p in enumerate(v):
        near = kd.find_n(p, 6)
        w = np.array([1 / (q[2] + 2e-3) for q in near])
        d[i] = (move[[q[1] for q in near]] * w[:, None]).sum(0) / w.sum()
    v = v + step(d, 12)
    for turn in range(14):
        push = np.zeros_like(v)
        for i, p in enumerate(v):
            loc, nrm, tri, dist = tree.find_nearest(Vector(p))
            b = tris[tri]
            w = 1 / (np.linalg.norm(shaped[b] - np.array(loc), axis=1) + 1e-5)
            n = (norm[b] * w[:, None]).sum(0)
            n /= np.linalg.norm(n)
            depth = (p - np.array(loc)) @ n
            if dist < 0.06 and depth < gap:
                push[i] = n * (gap - depth)
        worst = np.linalg.norm(push, axis=1).max()
        soft = step(push, 6) if turn < 11 else push
        v = v + np.where(np.linalg.norm(push, axis=1, keepdims=True) > np.linalg.norm(soft, axis=1, keepdims=True),
                         0.6 * push + 0.4 * soft, soft)
        if worst < 2e-4:
            break
    v = np.where(True, v, v)
    # Which body triangle carries each cloth point, for its skinning.
    tri, bary = np.zeros(len(v), int), np.zeros((len(v), 3))
    for i, p in enumerate(v):
        loc, _, t, _ = tree.find_nearest(Vector(p))
        a, b, e = shaped[tris[t]]
        m = np.linalg.lstsq(np.stack([a, b, e], 1), np.array(loc), rcond=None)[0]
        m = np.clip(m, 0, 1)
        tri[i], bary[i] = t, m / m.sum()
    # Open edges belong to one quad only; skin near them may be seen from outside.
    e4 = np.sort(np.concatenate([quads[:, [k, (k + 1) % 4]] for k in range(4)]), 1)
    uniq, count = np.unique(e4, axis=0, return_counts=True)
    rim = KDTree(int((count == 1).sum()) * 2)
    for k, i in enumerate(uniq[count == 1].ravel()):
        rim.insert(v[i], k)
    rim.balance()
    cloth = BVHTree.FromPolygons(v.tolist(), quads.tolist())
    for i in used:
        o = Vector(shaped[i] + norm[i] * 1e-4)
        hit = cloth.ray_cast(o, Vector(norm[i]), 0.12)
        if hit[3] is not None and rim.find(shaped[i])[2] > 0.022:
            covered[i] = True
    np.savez(os.path.join(folder, name + "_fit.npz"), verts=v, quads=quads, uv=c["uv"],
             carrier=tris[tri], bary=bary)
    print(name, "fitted, deepest point left", round(worst * 1000, 2), "mm; rim", rim is not None, flush=True)
np.save(os.path.join(folder, "covered.npy"), covered)
print("covered skin points", covered.sum(), "of", len(used))
