"""Grows the instructor's hair: a short, neat side part, combed strand by strand.

The scalp area comes from the character's own hair styles; length, direction and lift are set here.
Axes are the character's: x to its left, y up, z forward.
"""
import numpy as np
from scipy.spatial import cKDTree

POINTS = 8


def ramp(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-9)


def groom(points, normals, tris, scalp, crown, ears, count=28000, seed=5):
    """Strands ``(count, POINTS, 3)`` on the skin near the ``scalp`` root points.

    ``tris`` is the skin without the ears. Roots are drawn three times: hairs move to where the
    first ones, combed away from the parting, leave the scalp bare.
    """
    rng = np.random.default_rng(seed)
    a, b, c = (points[tris[:, k]] for k in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    near = cKDTree(scalp)
    root, norm, pool = [], [], 4 * count
    while sum(map(len, root)) < pool:
        t = rng.choice(len(tris), 60000, p=area / area.sum())
        u, v = rng.random((2, len(t), 1))
        u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
        p = a[t] + u * (b - a)[t] + v * (c - a)[t]
        n = unit(normals[tris[t, 0]] * (1 - u - v) + normals[tris[t, 1]] * u + normals[tris[t, 2]] * v)
        far = near.query(p, k=6)[0].mean(1)
        ok = rng.random(len(p)) < (1 - ramp(0.004, 0.0085, far)) * (0.55 + 0.45 * ramp(0.3, 0.7, n[:, 1]))
        root.append(p[ok]), norm.append(n[ok])
    p, n = np.concatenate(root)[:pool], np.concatenate(norm)[:pool]

    bare = np.unique(tris)
    skull, ear, weight = cKDTree(points[bare]), cKDTree(points[ears]), np.ones(pool)
    for _ in range(3):
        pick = rng.choice(pool, int(1.06 * count), replace=False, p=weight / weight.sum())
        out = strands(p[pick], n[pick], crown, skull, normals[bare], points[bare], rng)
        over = cKDTree(out[:, 2:].reshape(-1, 3)).query_ball_point(p + n * 0.002, 0.004, return_length=True)
        weight = weight * np.clip(np.percentile(over, 20) / (over + 1.0), 1.0, 3.0)
    # Hairs that would stand off the side of the head or run through an ear are left out.
    i = skull.query(out)[1]
    off = ((out - points[bare][i]) * normals[bare][i]).sum(-1).max(1)
    clear = ear.query(out)[0].min(1) > 0.0022
    flat = (off < 0.0075) | (ramp(0.30, 0.72, n[pick, 1]) > 0.25)
    out = out[clear & flat][:count]
    return out[:len(out) // 8 * 8]


def strands(p, n, crown, skin, normals, points, rng):
    """Combs one hair from every root."""
    count = len(p)
    x, y, z = (p - crown).T
    top = ramp(0.30, 0.72, n[:, 1])
    front = ramp(-0.02, 0.06, z)
    # Brushed forward and across to its right; the back falls straight down.
    sweep = np.stack([-0.75 - 0.15 * front, 0.0 * x, 0.35 + 0.35 * front], 1)
    sweep += ramp(-0.035, -0.085, z)[:, None] * np.array([0.35, 0, -1.1])
    down = np.stack([-0.10 * front, -1.0 + 0.0 * x, 0.25 * front - 0.25], 1)
    comb = unit(down * (1 - top)[:, None] + sweep * top[:, None])

    # Neighbouring hairs lie together in small locks, with a few loose ones.
    lock = cKDTree(p[:count // 26]).query(p)[1]
    noise = rng.normal(size=(count // 26, 3))
    comb = unit(comb + 0.22 * noise[lock] + 0.10 * rng.normal(size=p.shape))
    length = 0.006 + 0.013 * ramp(0.0, 0.09, y) + top * (0.017 + 0.013 * front)
    length *= rng.uniform(0.8, 1.05, count) * (1 + 0.10 * noise[lock, 0])
    lift = (0.35 + 0.55 * top + 0.25 * top * front) * (1 + 0.15 * noise[lock, 1])
    high = (0.0015 + 0.0065 * top + 0.004 * top * front) * rng.uniform(0.15, 1.0, count)

    out = np.empty((count, POINTS, 3))
    out[:, 0] = p - n * 0.0006
    d = unit(comb + (lift[:, None]) * n * 1.6)
    step = (length / (POINTS - 1))[:, None]
    for k in range(1, POINTS):
        s = k / (POINTS - 1)
        q = out[:, k - 1] + d * step
        i = skin.query(q)[1]
        up = normals[i]
        gap = ((q - points[i]) * up).sum(1)
        want = high * min(1.0, 2.2 * s)
        q += up * (np.maximum(want - gap, 0) * 0.8)[:, None]
        out[:, k] = q
        flat = unit(comb - (comb * up).sum(1, keepdims=True) * up)
        d = unit(flat + up * (lift * (1 - 1.25 * s))[:, None] * 0.7 + np.array([0, -0.10, 0]) * s)
    # Ends of a lock drift together.
    tip = np.zeros((count // 26, 3))
    np.add.at(tip, lock, out[:, -1] - out[:, 0])
    tip /= np.bincount(lock, minlength=len(tip)).clip(1)[:, None]
    pull = (tip[lock] + p[lock] - out[:, -1])[:, None] * np.linspace(0, 1, POINTS)[None, :, None] ** 2
    return out + pull * 0.22 * (rng.random((count, 1, 1)) < 0.9)


def density(points, scalp):
    """How much each skin point belongs to the hairy part of the head, 0 to 1."""
    return 1 - ramp(0.0035, 0.0095, cKDTree(scalp).query(points, k=12)[0].mean(1))


def paint(strands, points, tris, tex, size, width, soft):
    """Draws strands into a skin texture as a 0 to 1 mask, so brows keep a soft base."""
    import cv2
    a, b, c = (points[tris[:, k]] for k in range(3))
    n = unit(np.cross(b - a, c - a))
    flat = np.concatenate(strands)
    cand = cKDTree((a + b + c) / 3).query(flat, k=8)[1]
    best, uv = np.full(len(flat), np.inf), np.zeros((len(flat), 2))
    for k in range(cand.shape[1]):
        t = cand[:, k]
        v0, v1, v2 = b[t] - a[t], c[t] - a[t], flat - a[t]
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        q = (d00 * d11 - d01 * d01).clip(1e-18)
        v, w = (d11 * d20 - d01 * d21) / q, (d00 * d21 - d01 * d20) / q
        out = np.maximum(0, np.maximum(-np.minimum(v, w), v + w - 1))
        gap = np.abs((v2 * n[t]).sum(1)) + out * 0.05
        better = gap < best
        best[better] = gap[better]
        uv[better] = (tex[t, 0] * (1 - v - w)[:, None] + tex[t, 1] * v[:, None] + tex[t, 2] * w[:, None])[better]
    img = np.zeros((size * 2, size * 2), np.float32)
    xy = np.stack([uv[:, 0], 1 - uv[:, 1]], 1) * size * 2
    at = 0
    for s in strands:
        q = xy[at:at + len(s)]
        at += len(s)
        if np.abs(np.diff(q, axis=0)).max() < size * 0.05:
            line = np.zeros((1, 1))
            cv2.polylines(img, [np.round(q * 16).astype(np.int32)], False, 1.0, width, cv2.LINE_AA, 4)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return np.clip(0.7 * img + 0.6 * cv2.GaussianBlur(img, (0, 0), soft), 0, 1)
