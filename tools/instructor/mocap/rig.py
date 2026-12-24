"""The instructor's skeleton as a differentiable model: joint angles in, joint positions out.

Every joint has the movements a real one has. Elbows and the outer finger joints are hinges, the
forearm turns about its own axis, the wrist bends two ways, the shoulder and the base of the thumb
are free within limits. All rest rotations are the identity, in the character's axes (x to its
left, y up, z forward, metres), so a pose is one rotation per bone.
"""
import json
from pathlib import Path

import numpy as np
import torch

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
RAD = np.pi / 180
# name, how many numbers, and their limits in degrees (positive bends towards the palm)
ANGLES = [("clavicle", [(-6, 28), (-12, 25)]), ("shoulder", [(-170, 170)] * 3), ("elbow", [(-12, 132)]),
          ("pronation", [(-50, 128)]), ("wrist", [(-68, 78), (-36, 24)]), ("cmc", [(-38, 38)] * 3),
          ("thumb", [(-14, 58), (-14, 82)])]
for f_ in FINGERS[1:]:
    ANGLES.append((f_, [(-28, 92), (-20, 20), (-6, 112), (-6, 82)]))
SLOT, k_ = {}, 0
for name_, lim_ in ANGLES:
    SLOT[name_] = slice(k_, k_ + len(lim_))
    k_ += len(lim_)
SIZE = k_
LOW = torch.tensor([a * RAD for _, l in ANGLES for a, _ in l], dtype=torch.float32)
HIGH = torch.tensor([b * RAD for _, l in ANGLES for _, b in l], dtype=torch.float32)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rotvec(v):
    """Rotation matrices from rotation vectors, smooth at zero."""
    a2 = (v * v).sum(-1, keepdim=True)
    a = torch.sqrt(a2 + 1e-12)
    s, c = (torch.sin(a) / a)[..., None], ((1 - torch.cos(a)) / (a2 + 1e-12))[..., None]
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    k = torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*v.shape[:-1], 3, 3)
    return torch.eye(3, device=v.device) + s * k + c * (k @ k)


class Rig:
    def __init__(self, skeleton, surface):
        d = json.loads(Path(skeleton).read_text())
        self.names, self.parent = d["names"], d["parent"]
        self.rest = {k: np.array(v) for k, v in d["rest"].items()}
        self.index = {n: i for i, n in enumerate(self.names)}
        s = np.load(surface)
        self.skin, self.skin_n, self.skin_w = s["skin"], s["skin_n"], s["skin_w"]
        self.shirt, self.shirt_n, self.shirt_w = s["shirt"], s["shirt_n"], s["shirt_w"]
        self.axes = {side: self._axes(side) for side in "lr"}
        self.balls = {side: self._balls(side) for side in "lr"}

    # -- anatomy, read off the mesh -------------------------------------------------------------
    def _axes(self, s):
        r, left = self.rest, s == "l"
        hand, out = r[f"hand_{s}"], {}
        ahead = unit(r[f"middle_01_{s}"] - hand)
        across = unit(r[f"index_01_{s}"] - r[f"pinky_01_{s}"])
        palm = unit(np.cross(ahead, across)) * (1 if left else -1)
        up, fore = r[f"lowerarm_{s}"] - r[f"upperarm_{s}"], r[f"hand_{s}"] - r[f"lowerarm_{s}"]
        out["upper"], out["fore"], out["palm"], out["ahead"] = unit(up), unit(fore), palm, ahead
        out["elbow"] = unit(np.cross(up, fore))
        fore = unit(fore)
        # Towards the palm, and towards the thumb.
        out["flex"] = unit(np.cross(fore, palm))
        out["tilt"] = unit(np.cross(fore, unit(across - fore * (across @ fore))))
        side = 1.0 if left else -1.0
        out["lift"], out["reach"] = np.array([0, 0, side]), np.array([0, -side, 0])
        out["pron"] = fore * -side                                    # positive: palm turns to the back
        for f in FINGERS:
            q = [r[f"{f}_0{k}_{s}"] for k in (1, 2, 3)] + [r[f"{f}_tip_{s}"]]
            for k in (1, 2, 3):
                along = unit(q[k] - q[k - 1])
                w = self.skin_w[:, self.index[f"{f}_0{k if f != 'thumb' else 3}_{s}"]]
                p = self.skin[w > 0.6]
                c = p - p.mean(0)
                c = c - np.outer(c @ along, along)
                wide = np.linalg.eigh(c.T @ c)[1][:, 2]               # a finger is wider than it is deep
                if f != "thumb":
                    ref = unit(np.cross(along, palm))
                    wide = wide * np.sign(wide @ ref)
                    wide = unit(0.5 * wide + 0.5 * ref) if k > 1 else ref
                else:
                    # The thumb's tip is deeper than it is wide: this axis is the way the nail faces,
                    # and the thumb bends away from its nail.
                    nail = wide * np.sign(wide @ across)
                    wide = np.cross(nail, along)
                out[f"{f}{k}"] = unit(wide - along * (wide @ along))
            if f != "thumb":
                a = unit(q[1] - q[0])
                out[f"{f}s"] = unit(np.cross(a, unit(across - a * (across @ a))))   # sideways, to the thumb
        return {k: torch.tensor(np.asarray(v), dtype=torch.float32) for k, v in out.items()}

    def _balls(self, s):
        """Spheres that fill the hand and forearm, for touch and collision."""
        r, rows = self.rest, []

        def fill(bone, a, b, steps, wide=0.011, only=None):
            along = unit(b - a)
            w = self.skin_w[:, self.index[only or bone]]
            p = self.skin[w > 0.35]
            t = (p - a) @ along
            size = np.linalg.norm(b - a)
            for k, u in enumerate(steps):
                near = np.abs(t - u * size) < max(0.004, size / len(steps) * 0.55)
                q = p[near] - a
                q = q - np.outer(q @ along, along)
                if bone.startswith("hand"):
                    q = q[np.linalg.norm(q - np.outer(q @ palm, palm), axis=1) < wide]
                if len(q) < 4:
                    continue
                if bone.startswith("hand"):
                    h = q @ palm
                    mid, rad = palm * (h.max() + h.min()) / 2, (h.max() - h.min()) / 2
                else:
                    mid = (q.max(0) + q.min(0)) / 2
                    rad = np.linalg.norm(q - mid, axis=1).mean()
                rows.append((bone, a + along * u * size + mid, rad))

        palm = self.axes[s]["palm"].numpy().astype(float)
        for f in FINGERS:
            q = [r[f"{f}_0{k}_{s}"] for k in (1, 2, 3)] + [r[f"{f}_tip_{s}"]]
            for k in (1, 2, 3):
                fill(f"{f}_0{k}_{s}", q[k - 1], q[k], (0.2, 0.55, 0.9) if k < 3 else (0.15, 0.5, 0.76))
            if f != "thumb":
                fill(f"hand_{s}", r[f"hand_{s}"], q[0], (0.12, 0.34, 0.56, 0.78, 0.98))
        a, b = r[f"lowerarm_{s}"], r[f"hand_{s}"]
        fill(f"lowerarm_twist_01_{s}", a, b, (0.2, 0.35, 0.5))
        fill(f"lowerarm_twist_02_{s}", a, b, (0.65, 0.8, 0.95))
        bones = [x[0].replace("_twist_01", "").replace("_twist_02", "") for x in rows]
        at = np.array([x[1] for x in rows])
        root = np.array([r[n] for n in bones])
        return dict(bones=bones, kind=[n[:-2] for n in bones],
                    offset=torch.tensor(at - root, dtype=torch.float32),
                    radius=torch.tensor([x[2] for x in rows], dtype=torch.float32))

    # -- forward kinematics ---------------------------------------------------------------------
    def bend(self, axis, angle):
        return rotvec(angle[..., None] * axis.to(angle.device))

    def local(self, s, x):
        """Local rotations of one arm's bones from its angles ``(n, SIZE)``."""
        a, g = self.axes[s], lambda n: x[:, SLOT[n]]
        turn = torch.stack([g("pronation")[:, 0]], 1)
        out = {
            f"clavicle_{s}": self.bend(a["lift"], g("clavicle")[:, 0]) @ self.bend(a["reach"], g("clavicle")[:, 1]),
            f"upperarm_{s}": rotvec(g("shoulder")),
            f"lowerarm_{s}": self.bend(a["elbow"], g("elbow")[:, 0]),
            f"hand_{s}": self.bend(a["pron"], turn[:, 0]) @ self.bend(a["flex"], g("wrist")[:, 0]) @ self.bend(a["tilt"], g("wrist")[:, 1]),
            f"thumb_01_{s}": rotvec(g("cmc")),
            f"thumb_02_{s}": self.bend(a["thumb2"], g("thumb")[:, 0]),
            f"thumb_03_{s}": self.bend(a["thumb3"], g("thumb")[:, 1]),
        }
        for f in FINGERS[1:]:
            y = g(f)
            out[f"{f}_01_{s}"] = self.bend(a[f"{f}1"], y[:, 0]) @ self.bend(a[f"{f}s"], y[:, 1])
            out[f"{f}_02_{s}"] = self.bend(a[f"{f}2"], y[:, 2])
            out[f"{f}_03_{s}"] = self.bend(a[f"{f}3"], y[:, 3])
        return out

    def arm(self, s, x, base_r, base_p):
        """World rotations and positions of one arm hanging on ``spine_03`` at ``base``."""
        loc = self.local(s, x)
        R, P = {"spine_03": base_r}, {"spine_03": base_p}
        rest = lambda n: torch.tensor(self.rest[n], dtype=torch.float32, device=x.device)
        for n, q in loc.items():
            up = self.names[self.parent[self.index[n]]]
            P[n] = P[up] + (R[up] @ (rest(n) - rest(up)))
            R[n] = R[up] @ q
        for f in FINGERS:
            up = f"{f}_03_{s}"
            P[f"{f}_tip_{s}"] = P[up] + R[up] @ (rest(f"{f}_tip_{s}") - rest(up))
        return R, P, loc

    def spheres(self, s, R, P):
        b = self.balls[s]
        c = torch.stack([P[n] + R[n] @ o.to(P[n].device) for n, o in zip(b["bones"], b["offset"])], 1)
        return c, b["radius"].to(c.device)

    def trunk(self, spine, neck):
        """World rotations and positions of the spine and head from two sets of matrices ``(n, 3, 3)``."""
        third = lambda m, k: rotvec(torch.tensor(log(m.numpy()) * k, dtype=torch.float32))
        loc = {"pelvis": torch.eye(3).expand(len(spine), 3, 3)}
        for n, k in (("spine_01", 0.25), ("spine_02", 0.35), ("spine_03", 0.40)):
            loc[n] = third(spine, k)
        for n, k in (("neck_01", 0.3), ("neck_02", 0.3), ("head", 0.4)):
            loc[n] = third(neck, k)
        R, P = {}, {}
        rest = lambda n: torch.tensor(self.rest[n], dtype=torch.float32)
        for n in loc:
            i = self.parent[self.index[n]]
            if i < 0:
                R[n], P[n] = loc[n], rest(n).expand(len(spine), 3)
            else:
                up = self.names[i]
                P[n], R[n] = P[up] + R[up] @ (rest(n) - rest(up)), R[up] @ loc[n]
        return R, P, loc


def log(m):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(m).as_rotvec()


def rest_pose(rig):
    """Angles with the arms hanging and the fingers relaxed, for both sides."""
    out = {}
    for s in "lr":
        x = torch.zeros(SIZE)
        up = rig.axes[s]["upper"].numpy()
        want = unit(np.array([0.17 * (1 if s == "l" else -1), -0.985, 0.03]))
        axis = np.cross(up, want)
        x[SLOT["shoulder"]] = torch.tensor(unit(axis) * np.arccos(up @ want), dtype=torch.float32)
        x[SLOT["elbow"]] = 12 * RAD
        x[SLOT["thumb"]] = torch.tensor([10, 14]) * RAD
        for k, f in enumerate(FINGERS[1:]):
            x[SLOT[f]] = torch.tensor([16 + 3 * k, 0, 24 + 3 * k, 12]) * RAD
        out[s] = x
    return out
