"""A light version of the hand for crowds: about 1,500 triangles instead of 8,000, already
posed, with the colour of the skin and the soft shadows stored at its corners.

    python tools/landing/light.py <work folder>
"""
import heapq
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).parent))
from letters import FINGERS, Hand  # noqa: E402

POSES = ("OPEN", "FIST", "REST", "ILY")


def posed(hand, normals, pose):
    P, R = hand.world(hand.local({f: pose[f] for f in FINGERS}))
    J, W = hand.joints, hand.weights[..., None]
    at = ((P[J] + np.einsum("nkij,nkj->nki", R[J], hand.pos[:, None] - hand.rest[J])) * W).sum(1)
    n = (np.einsum("nkij,nj->nki", R[J], normals) * W).sum(1)
    return at, n / np.linalg.norm(n, axis=1, keepdims=True)


def simplify(points, tri, want):
    """Quadric edge collapse onto existing corners. ``points``: the same corners in several poses,
    so the light hand keeps its shape in all of them. Returns the corners and triangles kept."""
    n = len(points[0])
    Q = np.zeros((len(points), n, 4, 4))
    for k, p in enumerate(points):
        a, b, c = p[tri[:, 0]], p[tri[:, 1]], p[tri[:, 2]]
        m = np.cross(b - a, c - a)
        area = np.linalg.norm(m, axis=1, keepdims=True)
        m = m / np.maximum(area, 1e-12)
        plane = np.c_[m, -(m * a).sum(1)]
        K = np.einsum("ni,nj->nij", plane, plane) * area[:, :, None]
        for j in range(3):
            np.add.at(Q[k], tri[:, j], K)
    faces = {i: list(map(int, t)) for i, t in enumerate(tri)}
    near = [set() for _ in range(n)]
    for i, t in faces.items():
        for v in t:
            near[v].add(i)
    edges = {}
    for t in tri:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            edges[(min(a, b), max(a, b))] = edges.get((min(a, b), max(a, b)), 0) + 1
    rim = {int(v) for e, c in edges.items() if c == 1 for v in e}
    H = [np.c_[p, np.ones(n)] for p in points]
    stamp = np.zeros(n, int)
    alive = np.ones(n, bool)

    def cost(a, b):                                                    # a moves onto b
        if a in rim and b not in rim:
            return np.inf
        return sum(H[k][b] @ (Q[k][a] + Q[k][b]) @ H[k][b] for k in range(len(points))) + 1e-9 * np.linalg.norm(points[0][a] - points[0][b])

    heap = []

    def push(a, b):
        c = cost(a, b)
        if np.isfinite(c):
            heapq.heappush(heap, (c, a, b, stamp[a], stamp[b]))

    for a, b in edges:
        push(int(a), int(b)); push(int(b), int(a))
    while len(faces) > want and heap:
        _, a, b, sa, sb = heapq.heappop(heap)
        if not (alive[a] and alive[b]) or stamp[a] != sa or stamp[b] != sb:
            continue
        ring_a = {v for i in near[a] for v in faces[i]} - {a}
        ring_b = {v for i in near[b] for v in faces[i]} - {b}
        gone = near[a] & near[b]
        if len(ring_a & ring_b) != len(gone):                          # would pinch the surface
            continue
        flips = False
        for i in near[a] - gone:
            t = faces[i]
            u = [b if v == a else v for v in t]
            for p in points:
                m0 = np.cross(p[t[1]] - p[t[0]], p[t[2]] - p[t[0]])
                m1 = np.cross(p[u[1]] - p[u[0]], p[u[2]] - p[u[0]])
                if m0 @ m1 < 0.25 * np.linalg.norm(m0) * np.linalg.norm(m1):
                    flips = True
        if flips:
            continue
        for i in gone:
            for v in faces.pop(i):
                near[v].discard(i)
        for i in list(near[a]):
            faces[i] = [b if v == a else v for v in faces[i]]
            near[b].add(i)
        near[a].clear(); alive[a] = False
        for q in Q:
            q[b] += q[a]
        stamp[b] += 1
        for v in {v for i in near[b] for v in faces[i]} - {b}:
            push(b, v); push(v, b)
    keep = np.array(sorted({v for t in faces.values() for v in t}))
    new = np.full(n, -1); new[keep] = np.arange(len(keep))
    return keep, new[np.array(list(faces.values()))]


def main(work, want=1500):
    work = Path(work)
    hand, m = Hand(work), np.load(work / "hand.npz")
    letters, shade = json.loads((work / "letters.json").read_text()), np.load(work / "shade.npz")
    _, first, one = np.unique(m["pos"].round(5), axis=0, return_index=True, return_inverse=True)
    tri = one.ravel()[m["tri"]]
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 2] != tri[:, 0])]
    full = {k: posed(hand, m["nor"], letters[k]) for k in POSES}
    keep, light = simplify([full[k][0][first] for k in ("OPEN", "FIST")], tri, int(want))
    at = first[keep]
    im = Image.open(work / "colour.png").convert("RGB").filter(ImageFilter.GaussianBlur(3))
    px = np.asarray(im)
    uv = np.clip(m["uv"][at], 0, 1)
    col = px[(uv[:, 1] * (px.shape[0] - 1)).round().astype(int), (uv[:, 0] * (px.shape[1] - 1)).round().astype(int)]
    np.savez(work / "light.npz", tri=light, col=col, corner=at, **{f"pos_{k}": full[k][0][at] for k in POSES},
             **{f"nor_{k}": full[k][1][at] for k in POSES}, **{f"ao_{k}": shade[k][at] for k in POSES})
    print("light hand", len(at), "corners", len(light), "triangles")


if __name__ == "__main__":
    main(*sys.argv[1:])
