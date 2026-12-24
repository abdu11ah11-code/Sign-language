"""Fits the instructor's joints to the goals of each clip.

    python solve.py [--only BOOK HAVE ...]

Every frame of a clip is solved together. The fit follows the measured hand shape, palm
direction, place and movement; it may not bend a joint further than a real one, may not push a
hand into the body or into the other hand, and fills badly seen frames from their neighbours.
Where linguists coded that a sign touches the body or the other hand, the last centimetre that a
single camera cannot see is closed.
"""
import argparse
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from rig import FINGERS, HIGH, LOW, RAD, SIZE, SLOT, Rig, rest_pose, rotvec, unit  # noqa: E402
from places import regions  # noqa: E402
from targets import ROOT, Goals, Reference  # noqa: E402

BONES = ["clavicle", "upperarm", "lowerarm", "hand"] + [f"{f}_0{k}" for k in (1, 2, 3) for f in FINGERS]
CM = 0.01


def huber(e2, k=1.0):
    """Squared error that grows only linearly beyond ``k``."""
    return 2 * k * (torch.sqrt(e2 + k * k) - k)


class Arms:
    """Both arms of the rig as one batch, for speed."""

    def __init__(self, rig, device):
        t = lambda f: torch.stack([torch.as_tensor(np.asarray(f(s)), dtype=torch.float32) for s in "lr"]).to(device)
        ax, r = rig.axes, rig.rest
        self.a = {k: t(lambda s: ax[s][k]) for k in ("lift", "reach", "elbow", "pron", "flex", "tilt", "palm", "ahead", "upper")}
        self.h = [t(lambda s: np.stack([ax[s][f"{f}{k}"].numpy() for f in FINGERS])) for k in (1, 2, 3)]
        self.spread = t(lambda s: np.stack([ax[s][f"{f}s"].numpy() for f in FINGERS[1:]]))
        self.root = t(lambda s: r[f"clavicle_{s}"] - r["spine_03"])
        self.up = t(lambda s: r[f"upperarm_{s}"] - r[f"clavicle_{s}"])
        self.fore = t(lambda s: r[f"lowerarm_{s}"] - r[f"upperarm_{s}"])
        self.hand = t(lambda s: r[f"hand_{s}"] - r[f"lowerarm_{s}"])
        name = lambda f, k, s: f"{f}_0{k}_{s}" if k < 4 else f"{f}_tip_{s}"
        self.f = [t(lambda s: np.stack([r[name(f, k, s)] - r[name(f, k - 1, s) if k > 1 else f"hand_{s}"] for f in FINGERS]))
                  for k in (1, 2, 3, 4)]
        b = rig.balls
        self.bone = torch.tensor([BONES.index(n) for n in b["l"]["kind"]], device=device)
        self.offset = t(lambda s: b[s]["offset"])
        self.radius = t(lambda s: b[s]["radius"])
        self.kind = b["l"]["kind"]

    def local(self, x):
        """Local rotations ``(n, 2, 19, 3, 3)`` from angles ``(n, 2, SIZE)``."""
        a, g = self.a, lambda k: x[..., SLOT[k]]
        turn = lambda axis, angle: rotvec(angle[..., None] * axis)
        clav = turn(a["lift"], g("clavicle")[..., 0]) @ turn(a["reach"], g("clavicle")[..., 1])
        hand = turn(a["pron"], g("pronation")[..., 0]) @ turn(a["flex"], g("wrist")[..., 0]) @ turn(a["tilt"], g("wrist")[..., 1])
        four = torch.stack([g(f) for f in FINGERS[1:]], -2)                      # (n, 2, 4, 4)
        first = turn(self.h[0][:, 1:], four[..., 0]) @ turn(self.spread, four[..., 1])
        one = torch.cat([rotvec(g("cmc"))[..., None, :, :], first], -3)
        two = turn(self.h[1], torch.cat([g("thumb")[..., :1], four[..., 2]], -1))
        three = turn(self.h[2], torch.cat([g("thumb")[..., 1:], four[..., 3]], -1))
        arm = torch.stack([clav, rotvec(g("shoulder")), turn(a["elbow"], g("elbow")[..., 0]), hand], -3)
        return torch.cat([arm, one, two, three], -3)

    def world(self, x, R, P):
        """World rotations ``(n, 2, 19, 3, 3)``, the 21 hand points, and shoulder and elbow."""
        q = self.local(x)
        R, P = R[:, None], P[:, None]
        go = lambda m, v: (m @ v[..., None])[..., 0]
        rs, p = [], P + go(R, self.root)
        r = R @ q[:, :, 0]
        rs.append(r)
        shoulder = p + go(r, self.up)
        r = r @ q[:, :, 1]
        rs.append(r)
        elbow = shoulder + go(r, self.fore)
        r = r @ q[:, :, 2]
        rs.append(r)
        wrist = elbow + go(r, self.hand)
        r = r @ q[:, :, 3]
        rs.append(r)
        one = wrist[:, :, None] + go(r[:, :, None], self.f[0])
        r1 = r[:, :, None] @ q[:, :, 4:9]
        two = one + go(r1, self.f[1])
        r2 = r1 @ q[:, :, 9:14]
        three = two + go(r2, self.f[2])
        r3 = r2 @ q[:, :, 14:19]
        tip = three + go(r3, self.f[3])
        rot = torch.cat([torch.stack(rs, 2), r1, r2, r3], 2)
        chain = torch.stack([one, two, three, tip], 3)                            # (n, 2, 5, 4, 3)
        points = torch.cat([wrist[:, :, None], chain.flatten(2, 3)], 2)
        start = torch.cat([torch.stack([p.expand_as(shoulder), shoulder, elbow, wrist], 2), one, two, three], 2)
        balls = start[:, :, self.bone] + (rot[:, :, self.bone] @ self.offset[..., None])[..., 0]
        return dict(rot=rot, points=points, chain=chain, shoulder=shoulder, elbow=elbow, balls=balls, local=q)


class Body:
    """Points on the instructor's head, neck and shirt that a hand can touch."""

    def __init__(self, rig, device, places, seed=0):
        self.places = places
        rng = np.random.default_rng(seed)
        self.names = ["spine_01", "spine_02", "spine_03", "neck_01", "neck_02", "head"]
        col = [rig.index[n] for n in self.names]
        clav = [rig.index[f"clavicle_{s}"] for s in "lr"]
        rows = []
        for p, nrm, w, count, low in ((rig.skin, rig.skin_n, rig.skin_w, 2600, 1.30), (rig.shirt, rig.shirt_n, rig.shirt_w, 1700, 0.8)):
            v = w[:, col].copy()
            v[:, 2] += w[:, clav].sum(1)
            ok = np.flatnonzero((v.sum(1) > 0.75) & (p[:, 1] > low))
            pick = self._even(p[ok], count, rng)
            i = ok[pick]
            rows.append((p[i], nrm[i], v[i] / v[i].sum(1, keepdims=True), np.full(len(i), len(rows))))
        t = lambda k: torch.tensor(np.concatenate([r[k] for r in rows]), device=device, dtype=torch.float32)
        self.p, self.n, self.w, self.part = t(0), unit_t(t(1)), t(2), t(3)
        self.rest = torch.tensor(np.stack([rig.rest[n] for n in self.names]), device=device, dtype=torch.float32)

    def site(self, names):
        """Which points belong to the named places (all points when none is named): ``(1, k)``."""
        out = torch.zeros(1, len(self.p), dtype=torch.bool, device=self.p.device)
        for name in names:
            d = torch.cdist(self.p, torch.tensor(self.places[name][1], dtype=torch.float32, device=self.p.device)).amin(1)
            out[0] |= d <= max(0.022, float(d.topk(8, largest=False).values.max()))
        return out if names else ~out

    @staticmethod
    def _even(p, count, rng):
        """Points spread evenly (one per cell of a grid that is made fine enough)."""
        size = 0.03
        while True:
            order = rng.permutation(len(p))
            _, i = np.unique(np.floor(p[order] / size).astype(int), axis=0, return_index=True)
            if len(i) >= min(count, len(p) * 0.8):
                return order[i]
            size *= 0.93

    def posed(self, trunk, device):
        R = torch.stack([trunk[0][n] for n in self.names], 1).to(device)
        P = torch.stack([trunk[1][n] for n in self.names], 1).to(device)
        at = torch.einsum("nbij,kbj->nkbi", R, self.p[:, None] - self.rest) + P[:, None]
        p = (at * self.w[None, :, :, None]).sum(2)
        n = torch.einsum("nbij,kj,kb->nki", R, self.n, self.w)
        return p, unit_t(n)


def unit_t(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def start(goals, rig):
    """A first pose per frame: two-bone reach for the wrist, elbow as seen, hand turned as seen."""
    n = goals.count
    rest = rest_pose(rig)
    x = np.stack([rest[s].numpy()[None].repeat(n, 0) for s in "lr"], 1).astype(float)
    Rs, Ps = (g.numpy().astype(float) for g in goals.base)
    for k, s in enumerate("lr"):
        a = {m: v.numpy().astype(float) for m, v in rig.axes[s].items()}
        r = rig.rest
        up, fo = r[f"lowerarm_{s}"] - r[f"upperarm_{s}"], r[f"hand_{s}"] - r[f"lowerarm_{s}"]
        lu, lf = np.linalg.norm(up), np.linalg.norm(fo)
        bend0 = np.arccos(unit(up) @ unit(fo))
        home = np.stack([a["upper"], a["elbow"], np.cross(a["upper"], a["elbow"])], 1)
        hand0 = np.stack([np.cross(a["palm"], a["ahead"]), a["ahead"], a["palm"]], 1)
        last = None
        for t in np.flatnonzero(goals.used[s]):
            if goals.sure[s][t] < 0.05:
                continue
            S = Ps[t] + Rs[t] @ (r[f"upperarm_{s}"] - r["spine_03"])
            to = Rs[t].T @ (goals.goal[s][t, 0] - S)
            d = np.clip(np.linalg.norm(to), 0.09, (lu + lf) * 0.995)
            to = unit(to)
            hint = Rs[t].T @ goals.elbow[s][t]
            side = unit(hint - to * (hint @ to))
            ca = np.clip((lu * lu + d * d - lf * lf) / (2 * lu * d), -1, 1)
            u = to * ca + side * np.sqrt(1 - ca * ca)
            f = unit(to * d - u * lu)
            hinge = unit(np.cross(u, f))
            Ru = np.stack([u, hinge, np.cross(u, hinge)], 1) @ home.T
            bend = np.arccos(np.clip(u @ f, -1, 1)) - bend0
            Re = Rotation.from_rotvec(a["elbow"] * bend).as_matrix()
            ahead, palm = goals.ahead[s][t], goals.palm[s][t]
            palm = unit(palm - ahead * (palm @ ahead))
            Rh = np.stack([np.cross(palm, ahead), ahead, palm], 1) @ hand0.T
            loc = Rotation.from_matrix((Rs[t] @ Ru @ Re).T @ Rh)
            v = loc.as_rotvec()
            # Split the hand's turn: along the forearm, then the two wrist bends.
            axis = a["pron"]
            q = loc.as_quat()
            pron = 2 * np.arctan2(q[:3] @ axis, q[3])
            pron = (pron + np.pi) % (2 * np.pi) - np.pi
            if pron < -1.9:
                pron += 2 * np.pi
            rest_ = (Rotation.from_rotvec(axis * -pron) * loc).as_rotvec()
            vec = Rotation.from_matrix(Ru).as_rotvec()
            if last is not None and np.linalg.norm(vec - last) > np.pi:       # stay on one branch
                m = np.linalg.norm(vec)
                alt = vec * (1 - 2 * np.pi / max(m, 1e-6))
                vec = alt if np.linalg.norm(alt - last) < np.linalg.norm(vec - last) else vec
            last = vec
            x[t, k, SLOT["shoulder"]] = vec
            x[t, k, SLOT["elbow"]] = bend
            x[t, k, SLOT["pronation"]] = np.clip(pron, -0.85, 2.2)
            x[t, k, SLOT["wrist"]] = [np.clip(rest_ @ a["flex"], -1, 1.2), np.clip(rest_ @ a["tilt"], -0.6, 0.4)]
        good = goals.used[s] & (goals.sure[s] >= 0.05)
        t = np.flatnonzero(good)
        if len(t):                                             # between good frames, and into rest
            ends = np.concatenate([[max(t[0] - goals.PAD, 0)], t, [min(t[-1] + goals.PAD, n - 1)]])
            vals = np.concatenate([rest[s].numpy()[None], x[t, k], rest[s].numpy()[None]])
            for c in range(SIZE):
                x[:, k, c] = np.interp(np.arange(n), ends, vals[:, c])
    return x


class Batch:
    """Several clips behind one another; only smoothness needs to know where one ends."""

    #: How hard overlaps, missed touches and jumps count; raised for clips that failed on them.
    firm = 1.0
    #: The fastest a joint may turn about one axis, in radians a frame.
    fast = 0.70

    def __init__(self, goals, rig, arms, body, device, touch):
        self.goals, self.arms, self.device = goals, arms, device
        t = lambda f, dtype=torch.float32: torch.tensor(np.concatenate([np.asarray(f(g)) for g in goals]), dtype=dtype, device=device)
        two = lambda f: t(lambda g: np.stack([f(g, s) for s in "lr"], 1))
        self.R = torch.cat([g.base[0] for g in goals]).to(device)
        self.P = torch.cat([g.base[1] for g in goals]).to(device)
        self.x0 = t(lambda g: start(g, rig))
        self.sure, self.used = two(lambda g, s: g.sure[s]), two(lambda g, s: g.used[s])
        self.goal, self.weight = two(lambda g, s: g.goal[s]), two(lambda g, s: g.weight[s])
        self.ahead, self.palm = two(lambda g, s: g.ahead[s]), two(lambda g, s: g.palm[s])
        self.bones, self.pinch = two(lambda g, s: g.bones[s]), two(lambda g, s: g.pinch[s] * g.hand_scale)
        self.elbow = two(lambda g, s: g.elbow[s])
        self.shift = two(lambda g, s: g.shoulder[s])
        self.fix_on, self.fix_pinch = two(lambda g, s: g.fix_on[s]), two(lambda g, s: g.fix_pinch[s])
        self.fix_low, self.fix_high = two(lambda g, s: g.fix_low[s]), two(lambda g, s: g.fix_high[s])
        self.loose = 1 - (self.sure / 0.15).clamp(0, 1)          # frames in which the hand was not seen
        self.pair, self.pair_weight = t(lambda g: g.pair), t(lambda g: g.pair_weight)
        self.clip = t(lambda g: np.full(g.count, goals.index(g)), torch.long)
        rest = rest_pose(rig)
        self.rest = torch.stack([rest["l"], rest["r"]]).to(device)
        # The arms go back to rest where they are not used, gently near a used stretch.
        away = []
        for g in goals:
            row = []
            for s in "lr":
                on = np.flatnonzero(g.used[s])
                k = np.arange(g.count)
                d = np.abs(k[:, None] - on[None]).min(1) if len(on) else np.full(g.count, 99)
                row.append(np.clip((d - 3) / 9.0, 0, 1) ** 2)
            away.append(np.stack(row, 1))
        self.away = torch.tensor(np.concatenate(away), dtype=torch.float32, device=device)
        c = self.clip
        self.inner = ((c[2:] == c[:-2]))[:, None, None].float()
        skins = [body.posed(g.trunk_all, device) for g in goals]
        self.skin, self.skin_n = torch.cat([a for a, _ in skins]), torch.cat([b for _, b in skins])
        # Body points at the places the coding names, for the clips that touch them.
        self.site = torch.cat([body.site(g.sites).expand(g.count, -1) for g in goals])
        self.touch = touch                                      # per clip: a set of "body" and "hands"
        self.low, self.high = LOW.to(device), HIGH.to(device)
        self.stiff = torch.ones(SIZE, device=device) * 0.05
        self.stiff[SLOT["clavicle"]] = 0.015
        self.stiff[SLOT["shoulder"]] = 0.045
        self.stiff[SLOT["elbow"]] = 0.045
        self.stiff[SLOT["pronation"]] = 0.06
        self.stiff[SLOT["wrist"]] = 0.045
        self.top = torch.full((SIZE,), self.fast, device=device)   # radians a frame
        self.hand_balls = torch.tensor([k != "lowerarm" for k in arms.kind], device=device)
        self.near = None

    def neighbours(self, balls):
        """For every ball, the closest point of the body surface (kept fixed for some steps)."""
        out, site = [], []
        with torch.no_grad():
            for i in range(0, len(balls), 64):
                d = torch.cdist(balls[i:i + 64].flatten(1, 2), self.skin[i:i + 64])
                out.append(d.argmin(2))
                site.append((d + 9.0 * ~self.site[i:i + 64][:, None]).argmin(2))
        self.near, self.near_site = torch.cat(out), torch.cat(site)

    def site_gaps(self, balls):
        """Distance between each ball's surface and the coded place on the body."""
        flat = balls.flatten(1, 2)
        p = torch.gather(self.skin, 1, self.near_site[..., None].expand(-1, -1, 3))
        return (flat - p).norm(dim=-1).view(balls.shape[:3]) - self.arms.radius

    def gaps(self, balls):
        """Distance between each ball's surface and the body (negative = inside)."""
        flat = balls.flatten(1, 2)
        take = lambda v: torch.gather(v, 1, self.near[..., None].expand(-1, -1, 3))
        off = flat - take(self.skin)
        n = take(self.skin_n)
        along = (off * n).sum(-1)
        side = (off - along[..., None] * n).norm(dim=-1)
        gap = torch.where(along > 0, off.norm(dim=-1), along + (side - 0.02).clamp_min(0))
        return gap.view(balls.shape[:3]) - self.arms.radius

    def loss(self, x, stage, contact=None):
        w = self.arms.world(x, self.R, self.P)
        sure = self.sure
        terms = {}
        rot = w["rot"][:, :, 3]
        a = (rot @ self.arms.a["ahead"][..., None])[..., 0]
        p = (rot @ self.arms.a["palm"][..., None])[..., 0]
        terms["turn"] = (sure * huber((((a - self.ahead) ** 2).sum(-1) + ((p - self.palm) ** 2).sum(-1)) / 0.13 ** 2, 3)).sum()
        seg = unit_t(w["chain"][:, :, :, 1:] - w["chain"][:, :, :, :-1])
        e = ((seg - self.bones) ** 2).sum(-1) / 0.16 ** 2
        per = torch.tensor([[0.4, 1, 0.8]] + [[1, 1, 0.5]] * 4, device=x.device)
        own = torch.cat([torch.ones_like(self.fix_on[..., :1]), 1 - 0.95 * self.fix_on], -1)
        terms["shape"] = (sure[..., None, None] * own[..., None] * per * huber(e, 3)).sum() / 5
        d = (w["points"] - self.goal) / torch.tensor([1.0, 1.0, 1.8], device=x.device) / CM
        terms["place"] = (sure * (self.weight * huber((d ** 2).sum(-1), 2)).sum(-1)).sum()
        terms["elbow"] = (sure * ((unit_t(w["elbow"] - w["shoulder"]) - self.elbow) ** 2).sum(-1)).sum() / 0.22 ** 2
        moved = w["shoulder"] - (self.P[:, None] + (self.R[:, None] @ (self.arms.root + self.arms.up)[..., None])[..., 0])
        want = (self.R[:, None] @ self.shift[..., None])[..., 0]
        terms["shrug"] = ((moved - want * self.used[..., None]) ** 2).sum() / (1.2 * CM) ** 2
        both = (sure[:, 0] * sure[:, 1]).sqrt()
        off = w["points"][:, 1][:, None] - w["points"][:, 0][:, :, None]
        d = (off - self.pair) / torch.tensor([0.8, 0.8, 1.8], device=x.device) / CM
        terms["pair"] = (both * (self.pair_weight * huber((d ** 2).sum(-1), 2)).sum((1, 2))).sum() * 1.5
        # Habits of a relaxed hand, weak enough that any clear measurement wins.
        four = torch.stack([x[..., SLOT[f]] for f in FINGERS[1:]], -2)
        terms["habit"] = ((four[..., 3] - 0.62 * four[..., 2]) ** 2).sum() / 0.4 ** 2 * 0.2 + (four[..., 1] ** 2).sum() / 0.3 ** 2 * 0.15 \
            + (x[..., SLOT["cmc"]] ** 2).sum() / 0.5 ** 2 * 0.1
        bend = four[..., 0] + four[..., 2] + four[..., 3]
        miss = (self.fix_low - bend).clamp_min(0) + (bend - self.fix_high).clamp_min(0)
        terms["coded"] = (self.fix_on * miss ** 2).sum() / 0.15 ** 2
        terms["limit"] = (((x - self.high).clamp_min(0) ** 2 + (self.low - x).clamp_min(0) ** 2) / 0.04 ** 2).sum()
        acc = (x[2:] - 2 * x[1:-1] + x[:-2]) / self.stiff
        # A clear measurement may start or stop sharply; frames without one may not jump.
        loose = torch.minimum(self.loose[1:-1], torch.maximum(self.loose[2:], self.loose[:-2]))[..., None]
        terms["smooth"] = (self.inner * (huber(acc ** 2, 3) + loose * acc ** 2)).sum() * 0.05
        # No joint of a signing arm turns faster than about 1200 degrees a second.
        quick = ((x[1:] - x[:-1]).abs() - self.top).clamp_min(0)
        same = (self.clip[1:] == self.clip[:-1])[:, None, None]
        terms["quick"] = (same * quick ** 2).sum() / 0.12 ** 2
        terms["rest"] = (self.away[..., None] * (x - self.rest) ** 2).sum() / 0.12 ** 2
        if stage > 0:
            balls = w["balls"]
            if self.near is None:
                self.neighbours(balls)
            gap = self.gaps(balls)
            terms["body"] = ((-gap).clamp_min(0) ** 2).sum() / (0.25 * CM) ** 2
            l, r = balls[:, 0], balls[:, 1]
            sep = torch.cdist(l, r) - self.arms.radius[0][:, None] - self.arms.radius[1][None]
            on = (self.used[:, 0] * self.used[:, 1])[:, None, None]
            terms["hands"] = (on * (-sep - 0.001).clamp_min(0) ** 2).sum() / (0.25 * CM) ** 2
            terms["pinch"] = self._pinch(balls, sure)
            terms["self"] = self._self(balls)
            if contact is not None:
                hb = self.hand_balls
                soft = lambda g: -0.004 * torch.logsumexp(-g / 0.004, 1)
                place = self.site_gaps(balls)
                skin = torch.stack([soft(place[:, k][:, hb]) for k in (0, 1)], 1)
                terms["touch"] = (contact[:, :2] * skin.clamp_min(0) ** 2).sum() / (0.35 * CM) ** 2
                across = soft(torch.cat([sep[:, hb].flatten(1), sep[:, :, hb].flatten(1)], 1))
                terms["touch"] = terms["touch"] + (contact[:, 2] * across.clamp_min(0) ** 2).sum() / (0.35 * CM) ** 2
        for k in ("body", "hands", "touch", "quick"):
            if k in terms:
                terms[k] = terms[k] * self.firm
        return terms, w

    def _tips(self):
        k = self.arms.kind
        return [max(i for i, n in enumerate(k) if n == f"{f}_03") for f in FINGERS]

    def _pinch(self, balls, sure):
        i = self._tips()
        r = self.arms.radius[:, i]
        gap = (balls[:, :, i[1:]] - balls[:, :, i[:1]]).norm(dim=-1) - r[:, 1:] - r[:, :1]
        t = ((0.030 - self.pinch) / 0.014).clamp(0, 1)
        return ((sure[..., None] * t + 2 * self.fix_pinch) * gap ** 2).sum() / (0.35 * CM) ** 2 * 0.5

    def _self(self, balls):
        """Fingertips stop at the palm, and the thumb at the fingers."""
        k = self.arms.kind
        if not hasattr(self, "_pairs"):
            pairs = []
            for i, a in enumerate(k):
                for j, b in enumerate(k):
                    if j <= i or "lowerarm" in (a, b):
                        continue
                    fa, fb = a.split("_")[0], b.split("_")[0]
                    tip = lambda n: n.endswith("_03") or n.endswith("_02")
                    if fa == fb or not (tip(a) or tip(b)):
                        continue
                    if "thumb" in (fa, fb) or "hand" in (fa, fb):
                        pairs.append((i, j))
            self._pairs = torch.tensor(pairs, device=self.device).T
        i, j = self._pairs
        r = self.arms.radius
        gap = (balls[:, :, i] - balls[:, :, j]).norm(dim=-1) - 0.88 * (r[:, i] + r[:, j])
        return ((-gap).clamp_min(0) ** 2).sum() / (0.35 * CM) ** 2

    def contacts(self, x):
        """Which frames should touch, for the clips whose coding says they do: (n, left/right/hands)."""
        with torch.no_grad():
            w = self.arms.world(x, self.R, self.P)
            self.neighbours(w["balls"])
            hb = self.hand_balls
            gap = self.site_gaps(w["balls"])[:, :, hb].amin(2)
            sep = torch.cdist(w["balls"][:, 0], w["balls"][:, 1]) - self.arms.radius[0][:, None] - self.arms.radius[1][None]
            across = torch.minimum(sep[:, hb].amin((1, 2)), sep[:, :, hb].amin((1, 2)))
        out = torch.zeros(len(x), 3, device=x.device)
        self.found = []
        for c, kind in enumerate(self.touch):
            m = self.clip == c
            row = {}
            for col, g, on in ((0, gap[:, 0], self.used[:, 0]), (1, gap[:, 1], self.used[:, 1]),
                               (2, across, self.used[:, 0] * self.used[:, 1])):
                if ("hands" if col == 2 else "body") not in kind:
                    continue
                ok = m & (on > 0)
                if not ok.any():
                    continue
                v = g[ok].clamp_min(0)
                low = float(v.min())
                row["lrh"[col]] = low
                if low < 0.075:
                    out[ok, col] = torch.exp(-((v - low) / 0.012) ** 2)
            self.found.append(row)
        if any("body" in k for k in self.touch):                  # the hand that comes closest touches
            for c, row in enumerate(self.found):
                if "l" in row and "r" in row and abs(row["l"] - row["r"]) > 0.03:
                    out[self.clip == c, 1 if row["l"] < row["r"] else 0] = 0
        return out

    def clearance(self, balls):
        """Per frame: smallest gap hand to body and hand to hand, and the deepest overlap (metres)."""
        with torch.no_grad():
            self.neighbours(balls)
            gap = self.gaps(balls)
            hb = self.hand_balls
            use = torch.where(self.used > 0, 0.0, 9.0)
            sep = torch.cdist(balls[:, 0], balls[:, 1]) - self.arms.radius[0][:, None] - self.arms.radius[1][None]
            both = use.sum(1)
            across = torch.minimum(sep[:, hb].amin((1, 2)), sep[:, :, hb].amin((1, 2))) + both
            body = (gap[:, :, hb].amin(2) + use).amin(1)
            site = (self.site_gaps(balls)[:, :, hb].amin(2) + use).amin(1)
            deep = torch.maximum((-gap[:, :, hb].amin(2) * (use == 0)).amax(1), -across * (both == 0)).clamp_min(0)
        return body, site, across, deep

    def run(self, steps=(150, 260, 160), log=False):
        x = self.x0.clone().requires_grad_(True)
        contact = None
        for stage, (count, rate) in enumerate(zip(steps, (0.04, 0.02, 0.01))):
            if stage == 2:
                contact = self.contacts(x)
            opt = torch.optim.Adam([x], lr=rate, betas=(0.9, 0.98))
            for i in range(count):
                if stage > 0 and i % 30 == 0:
                    self.near = None
                for g in opt.param_groups:
                    g["lr"] = rate * (0.15 + 0.85 * (1 + np.cos(np.pi * i / count)) / 2)
                opt.zero_grad(set_to_none=True)
                terms, _ = self.loss(x, stage, contact)
                sum(terms.values()).backward()
                opt.step()
            if log:
                n = float(self.used.sum())
                print(f"  stage {stage}", " ".join(f"{k} {float(v) / n:.2f}" for k, v in terms.items()), flush=True)
        self.contact = contact
        return x.detach()


def touching(code):
    """What the sign is coded to touch: a set of "body" and "hands"."""
    out = set()
    for p in code.parts if code else ():
        if p.contact and p.major in ("Head", "Body"):
            out.add("body")
        elif p.contact and (p.major in ("Hand", "Arm") or p.two_handed):
            out.add("hands")
    return out


@lru_cache(maxsize=1)
def corrections():
    """The corrections made by hand, by clip (corrections.json)."""
    return json.loads((Path(__file__).parent / "corrections.json").read_text(encoding="utf-8"))["signs"]


CLOSED, OPEN = (205, 265), (0, 32)                            # bend of a finger's three joints together, degrees


def correct(g, fix):
    """Takes a hand-made correction over: which fingers to close or straighten instead of the measured ones."""
    n = g.count
    g.fix_on = {s: np.zeros((n, 4), np.float32) for s in "lr"}
    g.fix_low, g.fix_high = ({s: np.zeros((n, 4), np.float32) for s in "lr"} for _ in range(2))
    g.fix_pinch = {s: np.zeros((n, 4), np.float32) for s in "lr"}
    g.closed_by_hand = {s: np.zeros((n, 4), bool) for s in "lr"}
    for s in fix["hands"] if fix else ():
        on = g.used[s].astype(np.float32)
        for names, (low, high) in ((fix.get("closed", ()), CLOSED), (fix.get("open", ()), OPEN)):
            for f in names:
                k = FINGERS.index(f) - 1
                g.fix_on[s][:, k], g.fix_low[s][:, k], g.fix_high[s][:, k] = on, low * RAD, high * RAD
                g.closed_by_hand[s][:, k] = low > 90
                joints = slice(6 + 4 * k, 9 + 4 * k)             # beyond the knuckle: no longer measured
                g.weight[s][:, joints] *= 0.05
                g.pair_weight[(slice(None), joints) if s == "l" else (slice(None), slice(None), joints)] *= 0.05
        if fix.get("thumb"):
            g.fix_pinch[s][:, FINGERS.index(fix["thumb"]) - 1] = on


def prepare(gloss, rig, face_points):
    from sign_bridge.instructor.phonology import coding
    code = coding(gloss)
    hands = None if code is None or not any(p.sign_type for p in code.parts) else 2 if code.two_handed else 1
    if code and any(p.major == "Arm" for p in code.parts):
        hands = 2
    g = Goals(Reference(gloss), rig, face_points, hands)
    t = lambda m: torch.tensor(m, dtype=torch.float32)
    g.trunk_all = rig.trunk(t(g.spine), t(g.neck))
    g.touch = touching(code)
    correct(g, corrections().get(gloss))
    places = regions(rig, face_points)
    g.sites = {p.minor for p in (code.parts if code else ()) if p.contact and p.major in ("Head", "Body") and p.minor in places}
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--frames", type=int, default=900, help="frames solved together")
    ap.add_argument("--firm", type=float, default=1.0, help="weight of overlap, touch and speed, for a second try")
    ap.add_argument("--fast", type=float, default=0.70, help="speed limit in radians a frame")
    ap.add_argument("--out", default="motion", help="folder for the solved clips")
    a = ap.parse_args()
    Batch.firm, Batch.fast = a.firm, a.fast
    rig = Rig(ROOT.parent / "src/sign_bridge/ui/static/skeleton.json", ROOT / "avatar" / "surface.npz")
    face = np.load(ROOT / "avatar" / "face_points.npy")
    out = ROOT / a.out
    out.mkdir(exist_ok=True)
    arms, body = Arms(rig, a.device), Body(rig, a.device, regions(rig, face))
    index = json.loads((ROOT / "ref" / "index.json").read_text())
    todo = [g for g in index if (not a.only or g in a.only) and (a.force or not (out / f"{g}.npz").exists())
            and all((ROOT / "ref" / d / f"{g}.npz").exists() for d in ("mp", "hands", "body"))]
    began, done, pack = time.time(), 0, []
    for k, name in enumerate(todo):
        try:
            pack.append(prepare(name, rig, face))
        except ValueError as e:
            print("SKIPPED", e, flush=True)
        if pack and (sum(g.count for g in pack) >= a.frames or k == len(todo) - 1):
            b = Batch(pack, rig, arms, body, a.device, [g.touch for g in pack])
            x = b.run()
            with torch.no_grad():
                w = arms.world(x, b.R, b.P)
            gap_body, gap_site, gap_hands, deep = b.clearance(w["balls"])
            for c, g in enumerate(pack):
                m = (b.clip == c).cpu()
                np.savez_compressed(out / f"{g.ref.gloss}.npz", x=x[m].cpu().numpy(), points=w["points"][m].cpu().numpy(),
                                    elbow=w["elbow"][m].cpu().numpy(), local=w["local"][m].cpu().numpy(),
                                    gap_body=gap_body[m].cpu().numpy(), gap_site=gap_site[m].cpu().numpy(),
                                    gap_hands=gap_hands[m].cpu().numpy(), deep=float(deep[m].max()),
                                    contact=(b.contact[m].cpu().numpy() if b.contact is not None else np.zeros((g.count, 3))))
            done += len(pack)
            print(" ".join(g.ref.gloss for g in pack), f"| {done} of {len(todo)}, {time.time() - began:.0f} s", flush=True)
            pack = []


if __name__ == "__main__":
    main()
