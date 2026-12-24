"""Turns one clip's measurements into goals for the instructor's body.

Three separate measurements go in: the 3D hands (every frame), the 3D body (every second frame)
and the face tracker. What comes out is in the instructor's own space:

* how each hand is turned and which way every finger bone points, taken over as measured;
* where each hand is, relative to the place on the body it is next to. The signer's forehead,
  chin, nose and shoulders are matched to the instructor's, so a hand on the signer's chin lands
  on the instructor's chin although the two bodies differ;
* how the two hands sit against each other, and which fingertips meet the thumb;
* the lean of the body, the turn of the head and the face.

Frames without a trustworthy measurement carry no goal; the solver bridges them.
"""
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3] / ".build"
FLIP = np.diag([1.0, -1.0, -1.0])                      # camera axes to the instructor's axes
PALM = (6, 11, 16, 21)                                 # knuckles, index to little finger
# Finger joints in the 25-point hand: knuckle, middle joint, outer joint, tip (thumb: base first).
CHAIN = np.array([[1, 2, 3, 4], [6, 7, 8, 9], [11, 12, 13, 14], [16, 17, 18, 19], [21, 22, 23, 24]])
USED = np.concatenate([[0], CHAIN.ravel()])             # the 21 points the instructor has too

_side = lambda s: [f"{s}Hand{f}{k}" for f, ks in (("Thumb", "123E"), ("Index", "1234E"), ("Middle", "1234E"),
                                                  ("Ring", "1234E"), ("Pinky", "1234E")) for k in ks]
BODY = ("Hips Spine1 Spine2 Chest Neck1 Neck2 Head HeadEnd Jaw LeftEye RightEye LeftShoulder LeftArm LeftForeArm "
        "LeftHand").split() + _side("Left") + "RightShoulder RightArm RightForeArm RightHand".split() + _side("Right")
AT = {n: i for i, n in enumerate(BODY)}


def unit(v, axis=-1):
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-9)


def fill(x, ok):
    """Values between good frames, held at the ends."""
    t = np.flatnonzero(ok)
    if not len(t):
        return np.zeros_like(x)
    flat = x.reshape(len(x), -1)
    out = np.stack([np.interp(np.arange(len(x)), t, flat[t, k]) for k in range(flat.shape[1])], 1)
    return out.reshape(x.shape)


def smooth(x, sigma):
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest")


def despike(x, width=5, limit=3.0):
    """Replaces single wild values by the median around them."""
    n, r = len(x), width // 2
    pad = np.concatenate([x[:1].repeat(r, 0), x, x[-1:].repeat(r, 0)])
    win = np.stack([pad[i:i + n] for i in range(width)])
    med = np.median(win, 0)
    off = np.abs(x - med)
    scale = np.median(off, 0, keepdims=True) * 1.48 + 1e-6
    return np.where(off > limit * scale + 0.004, med, x)


def frame(y, x):
    """Rotation matrices whose second axis is ``y`` and first axis is near ``x``."""
    y = unit(y)
    x = unit(x - y * (x * y).sum(-1, keepdims=True))
    return np.stack([x, y, np.cross(x, y)], -1)


def ramp(d, near, far):
    t = np.clip((far - d) / (far - near), 0, 1)
    return t * t * (3 - 2 * t)


def similarity(a, b, w):
    """Rotation, scale and shift that carry points ``a`` onto ``b`` (weighted least squares)."""
    w = w / w.sum()
    ca, cb = w @ a, w @ b
    h = (a - ca).T @ ((b - cb) * w[:, None])
    u, s, vt = np.linalg.svd(h)
    d = np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))])
    r = vt.T @ d @ u.T
    k = (s * np.diag(d)).sum() / (w @ ((a - ca) ** 2).sum(1))
    return k, r, cb - k * r @ ca


def forearm_turn(upper, fore, palm, s):
    """How far the forearm is turned from its middle position (thumb up), in degrees; + is palm up."""
    fore = unit(fore)
    hinge = unit(np.cross(upper, fore)) * (1 if s == "l" else -1)
    q = unit(palm - fore * (palm * fore).sum(-1, keepdims=True))
    axis = fore * (-1 if s == "l" else 1)
    return np.degrees(np.arctan2((np.cross(hinge, q) * axis).sum(-1), (hinge * q).sum(-1)))


def palm_frame(h, s):
    """Rotation of a measured hand: columns across to the thumb side, ahead, and out of the palm."""
    ahead = unit(h[:, PALM].mean(1) - h[:, 0])
    palm = unit(np.cross(ahead, h[:, PALM[0]] - h[:, PALM[3]])) * (1 if s == "l" else -1)
    return np.stack([np.cross(palm, ahead), ahead, palm], -1)


def refit(q, kp, sigma, K, long, starts=(0, -40, 40), steps=160, soft=0.025, hold=0.1, thumb=0.15, finger=1.5):
    """Turns each measured 3D hand (camera axes) until it covers the points seen in the picture.

    The 3D hand model tends to show a hand flatter to the camera than it is; the same network's
    2D points do not. Each frame gets a turn of the whole hand, a small turn of every finger at
    its knuckle (a larger one for the thumb) and a small shift, all held close to the measurement
    and steady over time. A narrow hand can be reached by turning it either way, so the fit is
    started from the measurement and from both sides of it.
    Returns, per start, the points, the remaining distance to the picture and the turn in degrees.
    """
    import torch
    t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)
    m, n = len(starts), len(q)
    P, U, Kt = t(q)[None], t(kp)[None], t(K)
    w0 = P[:, :, :1]
    w = 1 / (1 + (t(sigma).mean(2) / 0.5) ** 2)
    w = w * torch.zeros(25).index_fill(0, torch.tensor(USED), 1.0)
    w = w / w.sum(1, keepdim=True).clamp_min(1e-6)
    ahead = torch.nn.functional.normalize(P[:, :, list(PALM)].mean(2) - P[:, :, 0], dim=-1)
    turn = (ahead * torch.tensor(starts, dtype=torch.float32)[:, None, None] / 57.3).clone().requires_grad_()
    tilt, shift, size = (torch.zeros(k, requires_grad=True) for k in ((m, n, 5, 3), (m, n, 2), (m, n)))
    stiff = torch.tensor([thumb] + [finger] * 4)[:, None]
    opt = torch.optim.Adam([dict(params=[turn], lr=0.03), dict(params=[tilt], lr=0.03), dict(params=[shift, size], lr=0.004)])

    def spin(v, r):
        a = (r * r).sum(-1, keepdim=True).add(1e-12).sqrt()
        k = (r / a).expand_as(v)
        return v * a.cos() + torch.cross(k, v, dim=-1) * a.sin() + k * (k * v).sum(-1, keepdim=True) * (1 - a.cos())

    def place():
        rel = (P - w0).expand(m, -1, -1, -1)
        out = [rel[:, :, :1]]
        for f in range(5):
            a, b = (1, 5) if f == 0 else (5 * f, 5 * f + 5)
            r = a + (f > 0)                                   # thumb: its base; fingers: the knuckle
            part, root = rel[:, :, a:b], rel[:, :, r:r + 1]
            out.append(torch.where((torch.arange(a, b) > r)[:, None], spin(part - root, tilt[:, :, f:f + 1]) + root, part))
        return spin(torch.cat(out, 2), turn[:, :, None])

    def miss():
        x = place() * (1 + size)[..., None, None] + w0 + torch.nn.functional.pad(shift, (0, 1))[:, :, None]
        x = x @ Kt.T
        return ((x[..., :2] / x[..., 2:].clamp_min(0.05) - U) / long).norm(dim=3)

    for _ in range(steps):
        e = ((miss() / soft) ** 2 + 1).sqrt() - 1
        loss = (e * w).sum() + hold * (turn ** 2).sum() + (stiff * tilt ** 2).sum() + 30 * (size ** 2).sum() + 200 * (shift ** 2).sum()
        if n > 1:
            loss = loss + 4 * ((turn[:, 1:] - turn[:, :-1]) ** 2).sum() + 4 * ((tilt[:, 1:] - tilt[:, :-1]) ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        out = place() + w0 + torch.nn.functional.pad(shift, (0, 1))[:, :, None]
        far = (miss() * w).sum(2)
    return out.numpy().astype(float), far.numpy().astype(float), np.degrees(turn.detach().norm(dim=2).numpy())


class Reference:
    """One reference clip, measured, in upright axes (metres, x to the signer's left, y up, z forward)."""

    def __init__(self, gloss, root=ROOT / "ref"):
        mp, hands, body = (dict(np.load(root / d / f"{gloss}.npz")) for d in ("mp", "hands", "body"))
        self.gloss, self.fps = gloss, float(mp["fps"])
        n = min(len(mp["pose"]), len(hands["left_on"]), len(body["on"]))
        self.n, wh, k = n, hands["wh"].astype(float), hands["K"].astype(float)
        self.wh, self.K = wh, k
        # Body: every second frame, so fill in between and take out single jumps.
        ok = body["on"][:n] & np.isfinite(body["joints"][:n]).all((1, 2))
        self.body_ok = ok
        j = body["joints"][:n].astype(float)
        t = np.flatnonzero(ok)
        j[t] = despike(j[t])
        joints = fill(j, ok)
        # The camera's tilt: over the clip the signer sits upright, facing it.
        up = np.median((joints[t, AT["Neck1"]] - joints[t, AT["Hips"]]) @ FLIP, 0)
        left = np.median((joints[t, AT["LeftArm"]] - joints[t, AT["RightArm"]]) @ FLIP, 0)
        self.level = frame(up, left).T @ FLIP                 # camera axes to upright axes
        self.tilt = np.degrees(np.arccos(np.clip(unit(up)[1], -1, 1)))
        self.body = joints @ self.level.T
        self._hands(hands, joints, n)
        self._face(mp, joints, n)

    def _hands(self, h, joints, n):
        self.hand, self.sure, self.seen, self.size, self.reading = {}, {}, {}, {}, {}
        self.refit, self.miss = {s: np.zeros(n) for s in "lr"}, {s: np.full(n, np.nan) for s in "lr"}
        for s, S in (("l", "Left"), ("r", "Right")):
            side = S.lower()
            if f"{side}_joints" not in h:
                self.hand[s], self.sure[s] = np.zeros((n, 25, 3)), np.zeros(n)
                self.seen[s], self.size[s] = np.zeros(n, bool), np.nan
                continue
            p, kp = h[f"{side}_joints"][:n].astype(float), h[f"{side}_kp"][:n].astype(float)
            ok = np.isfinite(p).all((1, 2))
            inside = ((kp > 0) & (kp < self.wh)).all(2)[:, USED].mean(1)
            seen = ok & (inside > 0.6) & (kp[:, 0, 1] < self.wh[1] * 1.06)
            # Depth: the hand model alone sees shape well and distance badly, the body model the
            # other way round. Slide the hand along its rays until its wrist is at the body's.
            z = np.where(ok, joints[:, AT[S + "Hand"], 2] / np.where(ok, p[:, 0, 2], 1), np.nan)
            if seen.sum() < 3:
                self.hand[s], self.sure[s] = np.zeros((n, 25, 3)), np.zeros(n)
                self.seen[s], self.size[s] = seen & False, np.nan
                continue
            k = fill(np.where(seen, z, 0), seen)
            size = np.median(k[seen])                         # metric size of this signer's hand
            k = smooth(despike(k[:, None]), 2.0)[:, 0]
            wrist = p[:, 0] * k[:, None]
            q = wrist[:, None] + (p - p[:, :1]) * size
            # Trust: how sharply the model placed the points, and whether its 3D hand covers them.
            long = np.linalg.norm(kp[:, 11] - kp[:, 0], axis=1) + np.linalg.norm(kp[:, 14] - kp[:, 11], axis=1)
            long = np.nanpercentile(long[seen], 80)
            sigma = h[f"{side}_kp_sigma"][:n][:, USED].mean((1, 2))
            t = np.flatnonzero(seen)
            keep = ROOT / "ref" / "fit" / f"{self.gloss}_{s}.npz"         # delete the folder after changing refit()
            if keep.exists():
                fits, far, turned = (np.load(keep)[k].astype(float) for k in ("fits", "far", "turned"))
            else:
                fits, far, turned = refit(q[t], kp[t], h[f"{side}_kp_sigma"][t], self.K, long)
                keep.parent.mkdir(exist_ok=True)
                np.savez_compressed(keep, fits=fits.astype(np.float32), far=far, turned=turned)
            trust = np.where(seen, np.clip(1.25 - sigma / 0.8, 0.15, 1) * np.clip(inside * 1.6 - 0.6, 0, 1), 0)
            self.sure[s], self.seen[s] = np.nan_to_num(trust), seen
            self.size[s] = size
            self.hand[s] = np.where(ok[:, None, None], q, 0) @ self.level.T
            self._choose(s, S, t, fits @ self.level.T, far, turned)

    def _choose(self, s, S, t, fits, far, turned):
        """Picks one reading of the hand per frame.

        A hand seen edge-on looks the same whether its palm faces left or right, and the hand
        model sometimes picks the wrong one. The forearm decides: it turns about 85 degrees each
        way and no further. Every fit is therefore read twice, as it is and turned over in depth,
        and the cheapest path through all readings (or "not usable") is kept.
        """
        view = unit(self.level @ np.array([0, 0, 1.0]))
        mirror = np.eye(3) - 2 * np.outer(view, view)
        pts, axes, cost = [], [], []
        upper = self.body[t, AT[S + "ForeArm"]] - self.body[t, AT[S + "Arm"]]
        fore = self.body[t, AT[S + "Hand"]] - self.body[t, AT[S + "ForeArm"]]
        bend = np.degrees(np.arccos(np.clip((unit(upper) * unit(fore)).sum(1), -1, 1)))
        sure_arm = np.clip((bend - 15) / 30, 0, 1)             # a straight arm says nothing
        long = np.linalg.norm(fits[0][:, 11] - fits[0][:, 0], axis=1) + np.linalg.norm(fits[0][:, 14] - fits[0][:, 11], axis=1)
        for h, e, a in zip(fits, far, turned):
            r = palm_frame(h, s)
            other = mirror @ r @ np.diag([1, 1, -1.0])
            over = np.einsum("nij,nkj->nki", other @ np.swapaxes(r, 1, 2), h - h[:, :1]) + h[:, :1]
            for c, (x, f) in enumerate(((h, r), (over, other))):
                turn = forearm_turn(upper, fore, f[:, :, 2], s)
                wrist = np.degrees(np.arccos(np.clip((f[:, :, 1] * unit(fore)).sum(1), -1, 1)))
                q, o = x @ self.level @ self.K.T, h @ self.level @ self.K.T
                moved = np.linalg.norm(q[..., :2] / q[..., 2:] - o[..., :2] / o[..., 2:], axis=2)[:, USED].mean(1)
                moved = moved * np.abs((h[:, 0] @ self.level)[:, 2]) / self.K[0, 0] / long
                pts.append(x)
                axes.append(f)
                cost.append(sure_arm * np.minimum((np.maximum(np.abs(turn) - 88, 0) / 14) ** 2, 9)
                            + np.minimum((np.maximum(wrist - 55, 0) / 18) ** 2, 6)
                            + (np.hypot(e, moved * 0.4) / 0.035) ** 2 + (a / 45) ** 2 * 0.6 + c * 0.8)
        m = len(pts)
        cost = np.stack(cost + [np.full(len(t), 6.0)], 1)
        best, back = cost[0].copy(), []
        for i in range(1, len(t)):
            step = np.full((m + 1, m + 1), 0.7)
            gap = t[i] - t[i - 1]
            A, B = np.stack([f[i - 1] for f in axes]), np.stack([f[i] for f in axes])
            c = (np.einsum("aij,bij->ab", A, B) - 1) / 2
            step[:m, :m] = np.minimum((np.degrees(np.arccos(np.clip(c, -1, 1))) / 38) ** 2, 6) / gap
            total = best[:, None] + step
            back.append(total.argmin(0))
            best = total.min(0) + cost[i]
        path = [int(best.argmin())]
        for b in reversed(back):
            path.append(int(b[path[-1]]))
        path = np.array(path[::-1])
        self.reading[s] = np.full(self.n, -1)
        self.reading[s][t] = path
        for i, c in zip(t, path):
            k = np.flatnonzero(t == i)[0]
            if c == m:
                self.sure[s][i] = 0
                continue
            self.hand[s][i] = pts[c][k]
            self.refit[s][i], self.miss[s][i] = turned[c // 2][k], far[c // 2][k]
            self.sure[s][i] *= np.exp(-(far[c // 2][k] / 0.09) ** 2) * (0.7 if c % 2 else 1)

    def _face(self, mp, joints, n):
        f = mp["face"][:n].astype(float)
        ok = np.isfinite(f).all((1, 2))
        self.face_ok = ok
        f = fill(np.where(ok[:, None, None], f, 0), ok)
        eyes = (joints[:, AT["LeftEye"]] + joints[:, AT["RightEye"]]) / 2
        z = smooth(eyes[:, 2:], 3.0)                          # the face hardly moves in depth
        depth = z + (f[..., 2] - f[:, [33, 263], 2].mean(1, keepdims=True)) * self.wh[0] * z / self.K[0, 0]
        ray = (f[..., :2] * self.wh - self.K[:2, 2]) / self.K[0, 0]
        self.face = np.concatenate([ray * depth[..., None], depth[..., None]], 2) @ self.level.T
        m = mp["mat"][:n, :3, :3].astype(float)
        good = ok & np.isfinite(m).all((1, 2))
        turn = np.tile(np.eye(3), (n, 1, 1))
        turn[good] = FLIP.T @ FLIP @ m[good]                 # already x to the signer's left, y up
        self.turn, self.turn_ok = turn, good
        self.blend = fill(np.nan_to_num(mp["bs"][:n].astype(float)), ok & np.isfinite(mp["bs"][:n]).all(1))


class Goals:
    """The clip on the instructor's body, frames ``a`` to ``b`` of the recording plus run-in and run-out."""

    PAD = 14                                                 # frames to lift and lower the arms
    PAUSE = 20                                               # frames with both hands down that end a sign

    def __init__(self, ref, rig, face_points, hands=None, base=None):
        self.ref, self.rig = ref, rig
        n = ref.n
        used = {s: ref.seen[s].copy() for s in "lr"}
        for s in "lr":
            used[s] = self._signing(s, used[s], hands)
        # A hand the coders do not know of, and that hardly any frame shows clearly, is a false find.
        clear = {s: float(np.mean(ref.sure[s][used[s]] > 0.2)) if used[s].any() else 0.0 for s in "lr"}
        self.dropped = [s for s, o in ("lr", "rl") if hands != 2 and used[s].any() and used[o].any()
                        and clear[s] < 0.15 and clear[o] > clear[s]]
        for s in self.dropped:
            used[s][:] = False
        any_ = used["l"] | used["r"]
        t = np.flatnonzero(any_)
        if not len(t):
            raise ValueError(f"{ref.gloss}: no hand in signing space")
        # The signer raised a hand, put it down and only then signed: the longest stretch is the sign.
        runs = np.split(t, np.flatnonzero(np.diff(t) > self.PAUSE) + 1)
        t = max(runs, key=len)
        self.first, self.last = int(t[0]), int(t[-1])
        self.start = self.first - self.PAD                    # may lie before the recording
        self.count = self.last - self.first + 1 + 2 * self.PAD
        self.index = np.clip(np.arange(self.count) + self.start, 0, n - 1)
        inside = (np.arange(self.count) + self.start >= self.first) & (np.arange(self.count) + self.start <= self.last)
        take = lambda x: x[self.index]
        self.used = {s: take(used[s]) & inside for s in "lr"}
        self._trunk(take)
        self._place(take, face_points)
        self._shape(take)
        self._between()
        self._face(take, base)

    def _signing(self, s, seen, hands):
        """Leaves out a hand that only rests in view."""
        ref = self.ref
        if not seen.any():
            return seen
        # Short dropouts inside a raised stretch stay part of it.
        t = np.flatnonzero(seen)
        for a, b in zip(t[:-1], t[1:]):
            if 1 < b - a <= 8:
                seen[a:b] = True
        shoulder = ref.body[:, [AT["LeftArm"], AT["RightArm"]]].mean(1)
        wide = np.linalg.norm(ref.body[:, AT["LeftArm"]] - ref.body[:, AT["RightArm"]], axis=1).mean()
        high = (ref.hand[s][:, 11, 1] - shoulder[:, 1]) / wide          # knuckles, in shoulder widths
        runs, out = np.flatnonzero(np.diff(np.concatenate([[0], seen, [0]]))), np.zeros_like(seen)
        for a, b in zip(runs[::2], runs[1::2]):
            peak = np.percentile(high[a:b], 90)
            path = np.linalg.norm(np.diff(smooth(ref.hand[s][a:b, 11], 1), axis=0), axis=1).sum() if b - a > 3 else 0
            # Two hands are expected: accept a low one. One hand: the other must clearly take part.
            low = {2: -1.45, 1: -0.55}.get(hands, -0.95)
            out[a:b] = b - a >= 5 and (peak > low or (peak > -1.3 and path > (0.12 if hands != 1 else 0.3)))
        return out

    def _trunk(self, take):
        ref = self.ref
        up = ref.body[:, AT["Neck1"]] - ref.body[:, AT["Hips"]]
        left = ref.body[:, AT["LeftArm"]] - ref.body[:, AT["RightArm"]]
        r = Rotation.from_matrix(frame(up, left))
        v = smooth(r.as_rotvec(), 3.0)
        v = np.clip(v - np.median(v[ref.body_ok], 0), -0.16, 0.16)
        self.spine = Rotation.from_rotvec(self._settle(take(v))).as_matrix()
        # Head: against its own usual direction at the start of the recording.
        t = np.flatnonzero(ref.turn_ok)
        home = Rotation.from_matrix(ref.turn[t[:12]]).mean() if len(t) else Rotation.identity()
        v = np.zeros((ref.n, 3))
        if len(t):
            v[t] = (Rotation.from_matrix(ref.turn[t]) * home.inv()).as_rotvec()
            v = smooth(despike(fill(v, ref.turn_ok)), 1.2)
        self.head_turn = v
        v = np.clip(v, -0.6, 0.6)
        trunk = Rotation.from_matrix(self.spine)
        self.neck = (trunk.inv() * Rotation.from_rotvec(self._settle(take(v)))).as_matrix()

    def _settle(self, v):
        """Eases to neutral over the run-in and run-out."""
        k = np.arange(self.count)
        w = np.minimum(np.clip(k / self.PAD, 0, 1), np.clip((self.count - 1 - k) / self.PAD, 0, 1))
        w = w * w * (3 - 2 * w)
        return v * w.reshape(-1, *[1] * (v.ndim - 1))

    def _place(self, take, face_points):
        """Where each hand point goes, by what it is next to on the signer."""
        import torch
        ref, rig = self.ref, self.rig
        t32 = lambda m: torch.tensor(m, dtype=torch.float32)
        R, P, self.trunk = rig.trunk(t32(self.spine), t32(self.neck))
        self.base = (R["spine_03"], P["spine_03"])
        self.head = (R["head"], P["head"])
        Rs, Ps = R["spine_03"].numpy().astype(float), P["spine_03"].numpy().astype(float)
        Rh, Ph = R["head"].numpy().astype(float), P["head"].numpy().astype(float)
        arm = [rig.rest[f"{b}_l"] for b in ("upperarm", "lowerarm", "hand")]
        mine = sum(np.linalg.norm(b - a) for a, b in zip(arm, arm[1:]))
        ok = ref.body_ok
        his = np.mean([np.median(np.linalg.norm(ref.body[ok, AT[S + "ForeArm"]] - ref.body[ok, AT[S + "Arm"]], axis=1)
                                 + np.linalg.norm(ref.body[ok, AT[S + "Hand"]] - ref.body[ok, AT[S + "ForeArm"]], axis=1))
                       for S in ("Left", "Right")])
        self.scale = mine / his
        mid = (rig.rest["upperarm_l"] + rig.rest["upperarm_r"]) / 2 - rig.rest["spine_03"]
        origin = Ps + np.einsum("nij,j->ni", Rs, mid)
        body = take(ref.body)
        centre = smooth((body[:, AT["LeftArm"]] + body[:, AT["RightArm"]]) / 2, 2.0)
        turn = self.spine                                     # the signer's own lean, taken over
        head_bone = rig.rest["head"]
        face_there = np.einsum("nij,kj->nki", Rh, face_points - head_bone) + Ph[:, None]
        face_here = take(ref.face)
        # One similarity per frame between the two faces, with one size for the clip.
        w = np.ones(len(face_points))
        fits = [similarity(a, b, w) for a, b in zip(face_here, face_there)]
        k = np.median([f[0] for f in fits])
        self.face_scale = k
        # The necks differ in length: squeeze the height between shoulders and chin to fit.
        chin = np.median(np.einsum("nji,nj->ni", turn, face_here[:, 152] - centre)[:, 1])
        there = face_points[152, 1] - (rig.rest["upperarm_l"][1] + rig.rest["upperarm_r"][1]) / 2
        drop = self.scale * chin - there
        self.goal, self.weight, self.near_face, self.sure = {}, {}, {}, {}
        for s in "lr":
            h = take(ref.hand[s])[:, USED]
            local = np.einsum("nji,nkj->nki", turn, h - centre[:, None])
            local = local * self.scale
            local[..., 1] -= drop * (1 - ramp(local[..., 1], 0.0, there + 0.02))
            torso = origin[:, None] + np.einsum("nij,nkj->nki", Rs, local)
            d = np.linalg.norm(h[:, :, None] - face_here[:, None], axis=3)      # to every face point
            close = d.min(2)
            g = np.exp(-(d / 0.022) ** 2 / 2) + 1e-9
            g /= g.sum(2, keepdims=True)
            head = np.empty_like(torso)
            for t, (_, r, _) in enumerate(fits):
                shift = face_there[t].mean(0) - k * r @ face_here[t].mean(0)
                off = face_there[t] - (k * face_here[t] @ r.T + shift)
                head[t] = k * h[t] @ r.T + shift + g[t] @ off
            mix = ramp(close, 0.05, 0.17)
            goal = torso + (head - torso) * mix[..., None]
            near = np.exp(-(close - close.min(1, keepdims=True)) / 0.02)
            near /= near.sum(1, keepdims=True)
            m = mix.max(1, keepdims=True)
            self.weight[s] = (1 - m) / 21 + m * near
            self.near_face[s] = close.min(1)
            # Unusable readings hardly count when the rest of the clip carries the movement across them.
            clear = np.mean(take(ref.sure[s])[self.used[s]] > 0.2) if self.used[s].any() else 0
            self.sure[s] = np.where(self.used[s], np.clip(take(ref.sure[s]), 0.03 if clear < 0.25 else 0.003, 1), 0)
            self.goal[s] = goal
        self.elbow = {}
        for s, S in (("l", "Left"), ("r", "Right")):
            u = unit(body[:, AT[S + "ForeArm"]] - body[:, AT[S + "Arm"]])
            self.elbow[s] = np.einsum("nij,nkj,nk->ni", Rs, turn, u)
            # How much the shoulder joint itself moved (shrugs, reaching).
        self.shoulder = {}
        for s, S in (("l", "Left"), ("r", "Right")):
            v = np.einsum("nji,nj->ni", turn, body[:, AT[S + "Arm"]] - body[:, AT["Neck1"]])
            self.shoulder[s] = np.clip(smooth(v - np.median(v, 0), 2.0) * self.scale, -0.035, 0.035)

    def _shape(self, take):
        """Directions of the palm and of every finger bone, and gaps between thumb and fingertips."""
        ref = self.ref
        self.ahead, self.palm, self.bones, self.pinch = {}, {}, {}, {}
        Rs, back = self.base[0].numpy().astype(float), np.swapaxes(self.spine, 1, 2)
        turn = np.einsum("nij,njk->nik", Rs, back)            # the instructor leans like the signer
        rows = []
        for s in "lr":
            h = take(ref.hand[s])
            h = np.einsum("nij,nkj->nki", turn, h)
            wrist, knuckle = h[:, 0], h[:, PALM].mean(1)
            across = h[:, PALM[0]] - h[:, PALM[3]]
            self.ahead[s] = unit(h[:, 11] - wrist)
            self.palm[s] = unit(np.cross(unit(knuckle - wrist), across)) * (1 if s == "l" else -1)
            c = h[:, CHAIN]
            self.bones[s] = unit(c[:, :, 1:] - c[:, :, :-1])
            self.pinch[s] = np.linalg.norm(c[:, 0:1, 3] - c[:, 1:, 3], axis=2)
            if self.used[s].any():
                m = self.used[s]
                rows.append(np.median((np.linalg.norm(h[m, 11] - wrist[m], axis=1) + np.linalg.norm(np.diff(c[m, 2], axis=1), axis=2).sum(1))))
        r = self.rig.rest
        q = [r["hand_l"], r["middle_01_l"], r["middle_02_l"], r["middle_03_l"], r["middle_tip_l"]]
        self.hand_scale = sum(np.linalg.norm(b - a) for a, b in zip(q, q[1:])) / np.mean(rows)

    def _between(self):
        """Offsets between the two hands' points, for when they work together."""
        a, b = (self.ref.hand[s][self.index][:, USED] for s in "lr")
        turn = np.einsum("nij,njk->nik", self.base[0].numpy().astype(float), np.swapaxes(self.spine, 1, 2))
        off = np.einsum("nij,nklj->nkli", turn, b[:, None] - a[:, :, None])
        both = self.used["l"] & self.used["r"]
        d = np.linalg.norm(off, axis=3)
        self.apart = np.where(both, d.min((1, 2)), np.inf)
        self.pair = off * self.hand_scale
        w = np.exp(-(d - d.min((1, 2), keepdims=True)) / 0.02)
        self.pair_weight = w / w.sum((1, 2), keepdims=True) * (ramp(d.min((1, 2)), 0.04, 0.12) * both)[:, None, None]

    def _face(self, take, base):
        b = self.ref.blend
        base = np.percentile(b, 15, axis=0) if base is None else base
        w = np.clip((b - base) / np.maximum(1 - base, 0.2), 0, 1)
        self.face = np.clip(self._settle(take(smooth(w, 0.8))), 0, 1)
