"""The handshapes of the page: 26 letters of the ASL alphabet and a few plain hands.

Each letter is written down the way a teacher would say it: how far every finger is bent, and
what the thumb touches. A small solver then finds the joint angles, keeping every joint within
what a real hand can do and keeping the fingers from passing through each other.

The shapes follow the published chart of the American manual alphabet. They contain no
recorded sign data. No fluent signer has reviewed them.

    python tools/landing/letters.py <folder with hand.json and hand.npz>
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
D = np.pi / 180


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def turn(axis, angle):
    x, y, z = axis
    s, c = np.sin(angle), np.cos(angle)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + s * k + (1 - c) * (k @ k)


class Hand:
    def __init__(self, folder):
        d = json.loads((folder / "hand.json").read_text())
        m = np.load(folder / "hand.npz")
        self.names, self.parent = d["bones"], d["parent"]
        self.rest, self.tips = np.array(d["rest"]), {k: np.array(v) for k, v in d["tips"].items()}
        self.axes = {k: [unit(np.array(a)) for a in v] for k, v in d["axes"].items()}
        self.bent = d["bent"]
        self.at = {n: i for i, n in enumerate(self.names)}
        self.pos, self.joints, self.weights = m["pos"], m["joints"], m["weights"]
        W = np.zeros((len(self.pos), len(self.names)))
        np.put_along_axis(W, self.joints, self.weights, 1)
        self.W = W
        t = unit(self.rest[self.at["thumb_02"]] - self.rest[self.at["thumb_01"]])
        palm = np.array([0, 0, 1.0])
        # sweep: across the palm; lift: away from the palm, towards the viewer; roll: about itself
        self.thumb = [palm, unit(np.cross(t, palm)), t]
        self._balls()

    # The hand as spheres, for touch and collision.
    def _balls(self):
        rows = []
        for f in FINGERS:
            q = [self.rest[self.at[f"{f}_0{k}"]] for k in (1, 2, 3)] + [self.tips[f]]
            for k in range(3):
                bone, a, b = self.at[f"{f}_0{k + 1}"], q[k], q[k + 1]
                along, size = unit(b - a), np.linalg.norm(b - a)
                p = self.pos[self.W[:, bone] > 0.35]
                t = (p - a) @ along / size
                for u in ((0.12, 0.35, 0.6, 0.85) if k < 2 else (0.1, 0.35, 0.6, 0.8)):
                    wide = 0.14
                    while (np.abs(t - u) < wide).sum() < 8:
                        wide += 0.05
                    c = p[np.abs(t - u) < wide] - a
                    c = c - np.outer(c @ along, along)
                    mid = (c.max(0) + c.min(0)) / 2
                    mid -= along * (mid @ along)
                    rad = np.linalg.norm(c - mid, axis=1).mean()
                    rows.append((FINGERS.index(f), k, u, bone, a + along * u * size + mid - self.rest[bone], rad))
        for i, f in enumerate(FINGERS[1:]):
            a, b = np.zeros(3), self.rest[self.at[f"{f}_01"]]
            along, size = unit(b), np.linalg.norm(b)
            p = self.pos[self.W[:, 1] > 0.35]
            t = p @ along / size
            for u in (0.3, 0.5, 0.7, 0.88):
                c = p[np.abs(t - u) < 0.09]
                c = c - np.outer(c @ along, along)
                c = c[np.abs(c @ np.cross(along, [0, 0, 1.0])) < 0.011]
                mid = np.array([0, 0, (c[:, 2].max() + c[:, 2].min()) / 2])
                rows.append((9, i, u, 1, along * u * size + mid, (c[:, 2].max() - c[:, 2].min()) / 2))
        self.finger = np.array([r[0] for r in rows])
        self.seg = np.array([r[1] for r in rows])
        self.u = np.array([r[2] for r in rows])
        self.bone = np.array([r[3] for r in rows])
        self.off = np.array([r[4] for r in rows])
        self.rad = np.array([r[5] for r in rows])
        i, j = np.triu_indices(len(rows), 1)
        fi, fj, si, sj = self.finger[i], self.finger[j], self.seg[i], self.seg[j]
        ok = fi != fj
        ok &= ~((fj == 9) & (si == 0) & (fi != 0))                     # a finger's root sits in the palm
        ok &= ~((fj == 9) & (fi == 0) & (si == 0))
        ok &= ~((fi > 0) & (fj < 9) & (si == 0) & (sj == 0))           # and beside its neighbour's root
        self.pairs = i[ok], j[ok]

    def local(self, pose):
        """Rotation of every bone from the angles of a pose (degrees)."""
        R = [np.eye(3) for _ in self.names]
        for f in FINGERS[1:]:
            mcp, side, pip, dip = pose[f]
            h, b = self.axes[f], self.bent[f]
            R[self.at[f"{f}_01"]] = turn(h[0], (mcp - b[0]) * D) @ turn(self.axes[f + "_side"][0], side * D)
            R[self.at[f"{f}_02"]] = turn(h[1], (pip - b[1]) * D)
            R[self.at[f"{f}_03"]] = turn(h[2], (dip - b[2]) * D)
        sweep, lift, roll, mcp, ip = pose["thumb"]
        R[self.at["thumb_01"]] = turn(self.thumb[0], sweep * D) @ turn(self.thumb[1], lift * D) @ turn(self.thumb[2], roll * D)
        R[self.at["thumb_02"]] = turn(self.axes["thumb"][1], mcp * D)
        R[self.at["thumb_03"]] = turn(self.axes["thumb"][2], ip * D)
        return R

    def world(self, local):
        P, R = [np.zeros(3)] * len(self.names), [np.eye(3)] * len(self.names)
        P[0] = self.rest[0]
        for i in range(1, len(self.names)):
            p = self.parent[i]
            P[i] = P[p] + R[p] @ (self.rest[i] - self.rest[p])
            R[i] = R[p] @ local[i]
        return np.array(P), np.array(R)

    def spheres(self, P, R):
        return P[self.bone] + np.einsum("nij,nj->ni", R[self.bone], self.off)

    def spot(self, name, P, R):
        """A place on the skin: ``index.2.0.5.thumb`` = second bone of the index finger, half way
        along it, on the side that faces the thumb. Returns the point and the way it faces."""
        f, k, u, face = name.split("/")
        k, u = int(k), float(u)
        if f == "palm":                                                # beside metacarpal k (1 = index)
            m = np.flatnonzero((self.finger == 9) & (self.seg == k - 1))
            off = np.array([np.interp(u, self.u[m], self.off[m][:, c]) for c in range(3)])
            way = np.array([0, 0, 1.0])
            return P[1] + R[1] @ (off + way * np.interp(u, self.u[m], self.rad[m])), R[1] @ way
        bone = self.at[f"{f}_0{k}"]
        a = self.rest[bone]
        b = self.tips[f] if k == 3 else self.rest[self.at[f"{f}_0{k + 1}"]]
        along, hinge = unit(b - a), self.axes[f][k - 1]
        pad = np.cross(hinge, along)                                    # the way this bone bends
        way = {"pad": pad, "nail": -pad, "thumb": np.cross(along, pad), "little": -np.cross(along, pad),
               "tip": along}[face]
        if f == "thumb" and face in ("thumb", "little"):
            way = -way
        m = np.flatnonzero((self.finger == FINGERS.index(f)) & (self.seg == k - 1))
        off = np.array([np.interp(u, self.u[m], self.off[m][:, c]) for c in range(3)])
        rad = np.interp(u, self.u[m], self.rad[m])
        return P[bone] + R[bone] @ (off + way * rad), R[bone] @ way


LOW = dict(finger=[-25, -22, -4, -8], thumb=[-32, -20, -12, -5, -8])
HIGH = dict(finger=[95, 22, 112, 85], thumb=[62, 62, 60, 58, 82])


def solve(hand, spec):
    """Joint angles for one letter. ``touch``: pairs of places that meet; ``free``: fingers the
    solver may adjust a little (the thumb is always free)."""
    start = {f: list(map(float, spec[f])) for f in FINGERS}
    free = spec.get("free", "").split()
    x0, low, high, soft = [], [], [], []
    for f in ["thumb"] + free:
        kind = "thumb" if f == "thumb" else "finger"
        x0 += start[f]; low += LOW[kind]; high += HIGH[kind]
        soft += ([0.012] * 5 if spec.get("touch") or spec.get("near") else [0.2] * 5) if f == "thumb" else [0.08, 0.4, 0.08, 0.08]
    x0, soft = np.array(x0), np.array(soft)
    x1 = np.clip(x0, np.array(low) + 0.01, np.array(high) - 0.01)

    def pose(x):
        p, k = {f: list(start[f]) for f in FINGERS}, 0
        for f in ["thumb"] + free:
            p[f] = list(x[k:k + len(p[f])]); k += len(p[f])
        return p

    def cost(x):
        P, R = hand.world(hand.local(pose(x)))
        out = [(x - x0) * soft * spec.get("hold", 1)]
        for a, b, *gap in spec.get("touch", []):
            (pa, na), (pb, nb) = hand.spot(a, P, R), hand.spot(b, P, R)
            g = gap[0] if gap else 0.0
            out.append((pa - pb - nb * g) * 1000 * 2)
            out.append((na + nb) * (gap[1] if len(gap) > 1 else 0.7))
        if "round" in spec:                                            # an even curve, like holding a ball
            q = pose(x)
            for f in spec["round"].split():
                out.append([(q[f][3] - 0.6 * q[f][2]) * 0.5, (q[f][0] - start[f][0]) * 0.4, (q[f][2] - start[f][2]) * 0.4])
            out.append([(q["thumb"][4] - 22) * 0.2, (q["thumb"][3] - 12) * 0.2, (q["thumb"][2] - 18) * 0.12])
        for a, want in spec.get("aim", []):
            f, k = a.split("/")
            bone = hand.at[f"{f}_0{k}"]
            b = hand.tips[f] if k == "3" else hand.rest[hand.at[f"{f}_0{int(k) + 1}"]]
            out.append((R[bone] @ unit(b - hand.rest[bone]) - unit(np.array(want, float))) * 6)
        for a, want in spec.get("near", []):
            out.append((hand.spot(a, P, R)[0] - np.array(want)) * 1000)
        c = hand.spheres(P, R)
        i, j = hand.pairs
        d = np.linalg.norm(c[i] - c[j], axis=1)
        out.append(np.maximum(0, hand.rad[i] + hand.rad[j] - spec.get("slack", 1.2) / 1000 - d) * 1000 * 3)
        return np.concatenate(out)

    tries = [x1]
    if spec.get("touch") or spec.get("near"):
        for sweep, lift, roll in ((10, 10, 10), (30, 30, 20), (45, 15, 0), (15, 40, 20)):
            tries.append(np.r_[[sweep, lift, roll, 12, 20], x1[5:]])
    r = min((least_squares(cost, t, bounds=(low, high), x_scale=10, max_nfev=80) for t in tries), key=lambda r: r.cost)
    P, R = hand.world(hand.local(pose(r.x)))
    c, (i, j) = hand.spheres(P, R), hand.pairs
    deep = (hand.rad[i] + hand.rad[j] - np.linalg.norm(c[i] - c[j], axis=1)).max() * 1000
    miss = max([np.linalg.norm(hand.spot(a, P, R)[0] - hand.spot(b, P, R)[0]) * 1000 for a, b, *_ in spec.get("touch", [])] or [0])
    return pose(r.x), deep, miss


UP, FIST, HALF = [4, 0, 4, 3], [82, 0, 100, 55], [55, 0, 70, 35]


def letters(curl=None):
    """Every shape. Fingers: bend at the knuckle, lean to the thumb's side, middle joint, end
    joint. Thumb: sweep across the palm, lift off the palm, roll, middle joint, end joint.
    ``arm``: turn about the forearm, lean to the side, and the wrist (bend, tilt)."""
    curl = curl or dict(index=[82, 0, 98, 26], middle=[84, 0, 98, 26], ring=[84, 0, 98, 26], pinky=[82, 0, 94, 24])

    def fist(**k):
        return {**curl, **k}

    over = dict(thumb=[38, 20, 0, 20, 30], touch=[["thumb/3/0.6/pad", "middle/2/0.95/nail", 0.0, 1.2]])
    hold = dict(thumb=[45, 30, 10, 30, 40], touch=[["thumb/3/0.55/pad", "ring/3/0.2/nail", 0.0, 1.2]])
    tips = "index middle ring pinky"
    return {
        "FIST": fist(thumb=[-20, 0, 0, 0, 0], free=tips, slack=4.5, arm=[0, 0, 0, 0]),
        "A": fist(thumb=[12, -4, 0, 5, 5], touch=[["thumb/3/0.5/pad", "index/2/0.55/thumb", 0.0, 1.0]], aim=[["thumb/3", [0.05, 1, 0.05]]], arm=[-6, 0, 0, 0]),
        "B": dict(index=[2, -8, 3, 2], middle=[1, 0, 3, 2], ring=[2, 7, 3, 2], pinky=[3, 14, 4, 2], thumb=[45, 20, 0, 30, 30],
                  touch=[["thumb/3/0.6/pad", "palm/2/0.82/pad", 0.0, 0.8]], arm=[0, 0, 0, 0]),
        "C": dict(index=[30, -4, 46, 30], middle=[32, 0, 48, 30], ring=[34, 4, 48, 30], pinky=[38, 8, 46, 28], thumb=[6, 40, 24, 10, 20], arm=[46, 0, 0, 0]),
        "D": dict(index=[4, -2, 3, 2], middle=[64, 0, 66, 40], ring=[68, 0, 68, 40], pinky=[70, 0, 66, 38], thumb=[24, 30, 14, 14, 24],
                  touch=[["thumb/3/0.75/pad", "middle/3/0.75/pad", 0.0, 0.5]], free="middle", round="middle", arm=[22, 0, 0, 0]),
        "E": dict(index=[36, -2, 104, 46], middle=[36, 0, 106, 46], ring=[36, 2, 106, 46], pinky=[36, 6, 100, 44], thumb=[46, 14, 0, 24, 40],
                  touch=[["thumb/3/0.75/thumb", "middle/3/0.95/tip", 0.0, 0.2], ["thumb/3/0.2/thumb", "index/3/0.95/tip", 0.0, 0.2]],
                  aim=[["thumb/3", [-0.9, 0.4, 0.05]]], free=tips, arm=[0, 0, 0, 0]),
        "F": dict(index=[62, 0, 66, 40], middle=[8, -2, 6, 4], ring=[4, -8, 5, 3], pinky=[2, -15, 4, 3], thumb=[14, 26, 14, 14, 24],
                  touch=[["thumb/3/0.75/pad", "index/3/0.75/pad", 0.0, 0.5]], free="index", round="index", arm=[0, 0, 0, 0]),
        "G": fist(index=[6, 0, 4, 3], thumb=[0, 16, 20, 0, 0], aim=[["thumb/3", [0.05, 1, 0.12]]], near=[["thumb/3/0.6/pad", [0.036, 0.09, 0.024]]], arm=[180, 34, 0, -34]),
        "H": fist(index=[4, -9, 3, 2], middle=[4, 0, 3, 2], **hold, arm=[180, 34, 0, -34]),
        "I": fist(pinky=[2, -4, 4, 3], **over, arm=[0, 0, 0, 0]),
        "J": fist(pinky=[2, -4, 4, 3], **over, arm=[0, 0, 0, 0]),
        "K": fist(index=[2, 4, 3, 2], middle=[46, -4, 6, 4], thumb=[20, 14, 0, 0, 0], touch=[["thumb/3/0.8/pad", "middle/1/0.4/thumb", 0.0, 0.6]], arm=[30, 0, 0, 0]),
        "L": fist(index=[2, 4, 3, 2], thumb=[-24, 0, 0, -4, -8], arm=[0, 0, 0, 0]),
        "M": dict(index=[86, -4, 72, 28], middle=[88, 0, 74, 28], ring=[86, 6, 72, 28], pinky=[92, -8, 88, 24], thumb=[52, 18, 0, 10, 0],
                  near=[["thumb/3/0.95/tip", [-0.0225, 0.071, 0.034]]], slack=6, arm=[0, 0, 0, 0]),
        "N": dict(index=[86, -3, 76, 28], middle=[88, 4, 78, 28], ring=[92, -8, 95, 25], pinky=[92, 0, 86, 24], thumb=[42, 18, 0, 6, 0],
                  near=[["thumb/3/0.95/tip", [-0.0045, 0.082, 0.040]]], slack=6, arm=[0, 0, 0, 0]),
        "O": dict(index=[60, -4, 62, 37], middle=[60, 0, 64, 38], ring=[59, 5, 63, 38], pinky=[54, 10, 58, 35], thumb=[14, 28, 14, 14, 24],
                  touch=[["thumb/3/0.75/pad", "index/3/0.75/pad", 0.0, 0.5]], free="index", round="index", arm=[66, 0, 0, 0]),
        "P": fist(index=[8, 4, 4, 3], middle=[56, -4, 8, 5], thumb=[20, 14, 0, 0, 0], touch=[["thumb/3/0.8/pad", "middle/1/0.4/thumb", 0.0, 0.6]], arm=[84, 14, 74, 0]),
        "Q": fist(index=[42, 2, 8, 5], thumb=[4, 34, 10, 0, 0], near=[["thumb/3/0.9/pad", [0.036, 0.082, 0.062]]], arm=[80, 30, 80, 0]),
        "R": fist(index=[14, -17, 5, 3], middle=[-4, 12, 5, 3], **hold, arm=[0, 0, 0, 0]),
        "S": fist(**over, arm=[-6, 0, 0, 0]),
        "T": dict(index=[78, 20, 92, 24], middle=[82, -8, 96, 25], ring=[82, -7, 95, 25], pinky=curl["pinky"], thumb=[20, 14, 0, 2, 0],
                  near=[["thumb/3/0.95/tip", [0.018, 0.092, 0.040]]], slack=6, arm=[0, 0, 0, 0]),
        "U": fist(index=[2, -9, 3, 2], middle=[2, 0, 3, 2], **hold, arm=[0, 0, 0, 0]),
        "V": fist(index=[2, 9, 3, 2], middle=[2, -9, 3, 2], **hold, arm=[0, 0, 0, 0]),
        "W": fist(index=[2, 9, 3, 2], middle=[0, 0, 3, 2], ring=[4, -10, 4, 3], thumb=[52, 32, 10, 34, 40], touch=[["thumb/3/0.6/pad", "pinky/3/0.3/nail", 0.0, 1.0]], free="pinky", arm=[0, 0, 0, 0]),
        "X": fist(index=[14, 0, 88, 46], thumb=[26, 10, 0, 10, 10], touch=[["thumb/3/0.5/pad", "middle/2/0.7/thumb", 0.0, 0.8]], arm=[58, 0, 0, 0]),
        "Y": fist(pinky=[4, -16, 5, 3], thumb=[-26, 2, 0, -6, -10], arm=[0, 0, 0, 0]),
        "Z": fist(index=[4, 0, 3, 2], **over, arm=[0, 0, 0, 0]),
        "ILY": fist(index=[2, 6, 3, 2], pinky=[3, -13, 4, 3], thumb=[-24, 0, 0, -4, -8], arm=[0, 0, 0, 0]),
        "OPEN": dict(index=[0, 6, 2, 2], middle=[0, 0, 2, 2], ring=[0, -6, 2, 2], pinky=[2, -13, 3, 2], thumb=[-14, 2, 0, -4, -6], arm=[0, 0, 0, 0]),
        "REST": dict(index=[22, -2, 26, 14], middle=[26, 0, 30, 15], ring=[30, 2, 32, 16], pinky=[32, 4, 30, 15], thumb=[4, 14, 10, 8, 12], arm=[10, 0, 0, 0]),
    }


def main(folder):
    folder = Path(folder)
    hand, out = Hand(folder), {}
    curl = {f: [round(a, 1) for a in x] for f, x in solve(hand, letters()["FIST"])[0].items() if f != "thumb"}
    print("fist", curl)
    for name, spec in letters(curl).items():
        p, deep, miss = solve(hand, spec)
        out[name] = {**{f: [round(float(a), 1) for a in p[f]] for f in FINGERS}, "arm": spec["arm"]}
        print(f"{name:6} overlap {deep:5.1f} mm  miss {miss:5.1f} mm  thumb {out[name]['thumb']}  index {out[name]['index']}")
    (folder / "letters.json").write_text(json.dumps(out))
    (folder / "balls.json").write_text(json.dumps(dict(bone=hand.bone.tolist(), off=hand.off.tolist(), rad=hand.rad.tolist())))


if __name__ == "__main__":
    main(sys.argv[1])
