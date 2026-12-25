"""How much of the sky every point of the hand sees, for each handshape. Baked once, so the page
gets soft contact shadows between the fingers without working them out in the browser.

    python tools/landing/shade.py <work folder>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from letters import FINGERS, Hand  # noqa: E402
from pack import smooth  # noqa: E402

RAYS, REACH = 96, 0.055


def directions(n):
    """Evenly spread directions on the half sphere around +z, more of them near the pole."""
    k = np.arange(n) + 0.5
    z, a = np.sqrt(1 - k / n), np.pi * (1 + 5 ** 0.5) * k
    r = np.sqrt(1 - z * z)
    return np.c_[r * np.cos(a), r * np.sin(a), z]


def main(work):
    work = Path(work)
    hand, m = Hand(work), np.load(work / "hand.npz")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pos, nor, tri = m["pos"], m["nor"], m["tri"]
    letters = json.loads((work / "letters.json").read_text())
    _, first, one = np.unique(pos.round(5), axis=0, return_index=True, return_inverse=True)
    one = one.ravel()
    local, out = torch.tensor(directions(RAYS), dtype=torch.float32, device=dev), {}
    for name, p in letters.items():
        P, R = hand.world(hand.local({f: p[f] for f in FINGERS}))
        J, W = hand.joints, hand.weights
        at = P[J] + np.einsum("nkij,nkj->nki", R[J], pos[:, None] - hand.rest[J])
        at = (at * W[..., None]).sum(1)
        n = (np.einsum("nkij,nj->nki", R[J], nor) * W[..., None]).sum(1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        x = torch.tensor(at[first], dtype=torch.float32, device=dev)
        z = torch.tensor(n[first], dtype=torch.float32, device=dev)
        side = torch.where(z[:, :1].abs() < 0.9, torch.tensor([[1.0, 0, 0]], device=dev), torch.tensor([[0, 1.0, 0]], device=dev))
        u = torch.nn.functional.normalize(torch.cross(side.expand_as(z), z, dim=1), dim=1)
        d = local[None, :, :1] * u[:, None] + local[None, :, 1:2] * torch.cross(z, u, dim=1)[:, None] + local[None, :, 2:] * z[:, None]
        start = x + z * 0.0007
        a, b, c = (torch.tensor(at[tri[:, k]], dtype=torch.float32, device=dev) for k in range(3))
        e1, e2 = b - a, c - a
        open_ = torch.zeros(len(x), device=dev)
        for i in range(0, len(x), 24):
            o, dd = start[i:i + 24, None, None], d[i:i + 24, :, None]        # points x rays x triangles
            h = torch.cross(dd.expand(-1, -1, len(a), -1), e2[None, None].expand(dd.shape[0], RAYS, -1, -1), dim=-1)
            det = (e1 * h).sum(-1)
            inv = 1 / torch.where(det.abs() < 1e-12, torch.full_like(det, 1e-12), det)
            s = o - a
            uu = (s * h).sum(-1) * inv
            qv = torch.cross(s, e1[None, None].expand_as(s), dim=-1)
            vv = (dd * qv).sum(-1) * inv
            t = (e2 * qv).sum(-1) * inv
            hit = (uu >= 0) & (vv >= 0) & (uu + vv <= 1) & (t > 1e-4) & (t < REACH) & (det.abs() > 1e-12)
            near = torch.where(hit, t, torch.full_like(t, REACH)).min(-1).values
            open_[i:i + 24] = (near / REACH).clamp(0, 1).pow(0.6).mean(1)
        v = open_.cpu().numpy()
        v = smooth(v, one[tri], 1)
        v = np.clip(v / np.quantile(v, 0.97), 0, 1)
        out[name] = (v[one] * 255).round().astype("u1")
        print(name, "mean", round(float(v.mean()), 3), "least", round(float(v.min()), 3), flush=True)
    np.savez(work / "shade.npz", **out)


if __name__ == "__main__":
    main(sys.argv[1])
