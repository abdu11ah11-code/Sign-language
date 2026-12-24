"""Compares every solved animation with its reference recording and with the linguists' coding.

Three kinds of evidence, kept apart on purpose:

* **against the recording, by a second tracker.** The animation was fitted to one 3D hand model
  and one 3D body model. Here it is photographed by a virtual copy of the signer's webcam and
  compared with MediaPipe's points, which the fit never saw;
* **against the coding.** Trained coders described each sign (ASL-LEX 2.0): one or two hands,
  handshape, place, touch. The animation has to show the same;
* **against anatomy.** No joint past its range, no hand inside the body, no jumps.

Passing means "matches its reference". It never means "good signing"; only a person can say that.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from rig import HIGH, LOW
from places import regions
from targets import AT, CHAIN, unit

DEG = 180 / np.pi
O, C, H, X = (0, 85), (150, 400), (28, 215), (-100, 400)     # open, closed, bent, anything (summed bend)
# Expected bend of thumb, index, middle, ring and little finger for each coded handshape.
SHAPES = {
    "5": (X, O, O, O, O), "4": (X, O, O, O, O), "open_b": (X, O, O, O, O), "closed_b": (X, O, O, O, O), "b": (X, O, O, O, O),
    "1": (X, O, C, C, C), "d": (X, O, H, H, H), "l": (X, O, C, C, C), "g": (X, (-20, 130), C, C, C), "t": (X, H, C, C, C),
    "flat_1": (X, H, C, C, C), "curved_1": (X, H, C, C, C), "bent_1": (X, (28, 240), C, C, C), "curved_l": (X, H, C, C, C),
    "f": (X, H, O, O, O), "baby_o": (X, (28, 240), C, C, C), "8": (X, O, H, O, O), "open_8": (X, O, H, O, O),
    "y": (X, C, C, C, O), "i": (X, C, C, C, O), "ily": (X, O, C, C, O), "v": (X, O, O, C, C), "h": (X, O, O, C, C),
    "3": (X, O, O, C, C), "open_h": (X, O, O, C, C), "p": (X, O, H, C, C), "flat_h": (X, H, H, C, C), "flat_v": (X, H, H, C, C),
    "bent_v": (X, H, H, C, C), "curved_v": (X, H, H, C, C), "w": (X, O, O, O, C), "a": (X, C, C, C, C), "s": (X, C, C, C, C),
    "c": (X, H, H, H, H), "o": (X, H, H, H, H), "e": (X, H, H, H, H), "flat_o": (X, H, H, H, H), "flat_b": (X, H, H, H, H),
    "curved_5": (X, H, H, H, H), "flatspread_5": (X, H, H, H, H), "flat_4": (X, H, H, H, H), "spread_open_e": (X, H, H, H, H),
}


def bend_of(chain, wrist):
    """Summed bend of each finger in degrees ``(..., 5)`` from joints ``(..., 5, 4, 3)``."""
    first = chain[..., 0, :] - wrist[..., None, :]
    seg = np.concatenate([first[..., None, :], np.diff(chain, axis=-2)], -2)
    seg = unit(seg)
    a = np.degrees(np.arccos(np.clip((seg[..., 1:, :] * seg[..., :-1, :]).sum(-1), -1, 1)))
    out = a.sum(-1)
    out[..., 0] = a[..., 0, 1:].sum(-1)                         # the thumb's base does not count
    return out


class Checker:
    def __init__(self, rig, face, mp_dir):
        self.rig, self.mp, self.places = rig, mp_dir, regions(rig, face)

    def camera(self, g, p):
        """The instructor's points as the signer's webcam would have seen them, in pixels."""
        ref = g.ref
        base, spine = g.base[1].numpy().astype(float), g.base[0].numpy().astype(float)
        mid = (self.rig.rest["upperarm_l"] + self.rig.rest["upperarm_r"]) / 2 - self.rig.rest["spine_03"]
        origin = base + np.einsum("nij,j->ni", spine, mid)
        body = ref.body[g.index]
        centre = (body[:, AT["LeftArm"]] + body[:, AT["RightArm"]]) / 2
        shape = (len(p),) + (1,) * (p.ndim - 2) + (3,)
        q = (p - origin.reshape(shape)) / g.scale + centre.reshape(shape)
        q = q @ ref.level @ ref.K.T
        return q[..., :2] / q[..., 2:]

    def run(self, g, m, code, on, off, dominant):
        """All measurements of one clip: ``{name: value}``, and the list of checks (see records.Check)."""
        ref, rig, out, checks = g.ref, self.rig, {}, []
        add = lambda name, ok, got, want, soft=False: checks.append(dict(name=name, passed=bool(ok), measured=str(got), expected=want, advisory=bool(soft)))
        n, pts = g.count, m["points"].astype(float)
        inside = (np.arange(n) >= on) & (np.arange(n) <= off)
        frame = np.arange(n) + g.start
        live = {k: g.used[s] & inside for k, s in enumerate("lr")}
        chain = pts[:, :, 1:].reshape(n, 2, 5, 4, 3)
        # 1. fit to the 3D measurements
        e_shape, e_palm, e_place, sure_all = [], [], [], []
        for k, s in enumerate("lr"):
            t = live[k] & (g.sure[s] > 0.3)
            sure_all.append(g.sure[s][live[k]])
            if not t.any():
                continue
            seg = unit(np.diff(chain[t, k], axis=-2))
            a = np.degrees(np.arccos(np.clip((seg * g.bones[s][t]).sum(-1), -1, 1)))
            keep = np.repeat(g.closed_by_hand[s][t][..., None] == 0, 3, 2)    # corrected by hand: nothing to compare with
            if keep.any(axis=(1, 2)).all():
                e_shape.append((a[:, 1:] * keep).sum((1, 2)) / keep.sum((1, 2)))
            across = pts[t, k][:, 5] - pts[t, k][:, 17]
            mid = pts[t, k][:, [5, 9, 13, 17]].mean(1)
            nrm = unit(np.cross(unit(mid - pts[t, k][:, 0]), across)) * (1 if s == "l" else -1)
            e_palm.append(np.degrees(np.arccos(np.clip((nrm * g.palm[s][t]).sum(-1), -1, 1))))
            off_ = pts[t, k] - g.goal[s][t]
            # A hand on the body lies on the instructor's own surface, however deep the camera put it.
            on_body = m["gap_body"][t] < 0.01
            off_[on_body, :, 2] = np.minimum(off_[on_body, :, 2], 0)
            d = np.linalg.norm(off_, axis=2)
            e_place.append((d * g.weight[s][t]).sum(1) * 100)
        cat = lambda v: np.concatenate(v) if v else np.array([np.nan])
        es, ep, el = cat(e_shape), cat(e_palm), cat(e_place)
        by_hand = bool(e_palm) and not e_shape
        out.update(shape=np.median(es), palm=np.median(ep), place=np.median(el), seen=float(np.mean(cat(sure_all) > 0.2)))
        add("Finger directions", np.median(es) <= 16, "all four fingers were set by hand" if by_hand else
            f"{np.median(es):.0f}° off the measured 3D hand (median)" + (", set by hand from the coding" if any(g.fix_on[s].any() for s in "lr") else ""),
            "at most 16°", any(g.fix_on[s].any() for s in "lr"))
        add("Palm direction", np.median(ep) <= 20, f"{np.median(ep):.0f}° off the measured 3D hand (median)", "at most 20°")
        add("Hand position", np.median(el) <= 3 and np.percentile(el, 90) <= 6,
            f"{np.median(el):.1f} cm off (median), {np.percentile(el, 90):.1f} cm at the worst tenth", "at most 3 cm and 6 cm")
        # 2. an independent tracker, through a copy of the webcam
        mp = np.load(self.mp / f"{ref.gloss}.npz")
        inside_rec = (frame >= 0) & (frame < ref.n)
        flat, errs, wrist, count, total = self.camera(g, pts), [], [], 0, 0
        backed = {k: g.sure[s] > 0.2 for k, s in enumerate("lr")}
        sh = np.nanmedian(np.linalg.norm((mp["pose"][:, 11, :2] - mp["pose"][:, 12, :2]) * ref.wh, axis=1))
        for k, key in enumerate(("lh", "rh")):
            t = live[k] & inside_rec
            total += t.sum()
            idx = np.flatnonzero(t)
            if not len(idx):
                continue
            q = mp[key][frame[idx], :, :2] * ref.wh
            ok = np.isfinite(q).all((1, 2))
            count += ok.sum()
            if not ok.any():
                continue
            a, b = flat[idx[ok], k], q[ok]
            points = np.r_[0:21] if not g.closed_by_hand["lr"[k]].any() else np.r_[0:6, [
                6 + 4 * f + j for f in range(4) for j in range(3) if not g.closed_by_hand["lr"[k]][:, f].any()], [9, 13, 17]]
            size = np.linalg.norm(b[:, 9] - b[:, 0], axis=1) + np.linalg.norm(b[:, 12] - b[:, 9], axis=1)
            size = np.percentile(size, 80)
            ca, cb = a[:, [0, 5, 9, 13, 17]].mean(1, keepdims=True), b[:, [0, 5, 9, 13, 17]].mean(1, keepdims=True)
            la, lb = np.linalg.norm(a - ca, axis=2).mean(1), np.linalg.norm(b - cb, axis=2).mean(1)
            scale = np.median(lb / la)
            if g.fix_pinch["lr"[k]].any():                       # the thumb was set by hand as well
                points = np.setdiff1d(points, [2, 3, 4])
            errs.append(np.linalg.norm((a - ca) * scale - (b - cb), axis=2)[:, points.astype(int)].mean(1) / size)
            wrist.append(np.linalg.norm(ca - cb, axis=2)[:, 0] / sh)
            backed[k][idx[ok]] |= (errs[-1] <= 0.17) & (wrist[-1] <= 0.22)
        er, ew = cat(errs), cat(wrist)
        out.update(second_shape=np.median(er) * 100, second_place=np.median(ew) * 100, second_seen=count / max(total, 1))
        if count >= 4:
            # Each hand is judged on its own, so that a good hand cannot hide a bad one.
            worst = max(np.median(e) for e in errs if len(e) >= 4 or len(errs) == 1)
            add("Second tracker: hand outline", worst <= 0.17, f"{worst * 100:.0f}% of a hand's length off"
                f"{' for the worse hand' if len(errs) > 1 else ''}, on {count} frames", "at most 17%")
            add("Second tracker: hand position", np.median(ew) <= 0.22, f"{np.median(ew) * 100:.0f}% of the shoulder width off", "at most 22%")
        else:
            add("Second tracker: hand outline", False, f"it saw the hand on {count} frames only", "at least 4 frames", True)
        # How much of the movement rests on evidence: measured clearly, or found alike by the second tracker.
        share = cat([backed[k][live[k]] for k in (0, 1)])
        out["backed"] = float(np.mean(share))
        add("Backed by the recording", out["backed"] >= 0.6,
            f"{out['backed'] * 100:.0f}% of the hand frames seen clearly or confirmed by the second tracker, the rest filled in", "at least 60%")
        # 3. timing against the second tracker's wrists
        lag, corr = self._lag(g, flat, mp, frame, live, inside_rec, ref)
        out.update(lag=lag, corr=corr)
        if corr is not None:
            add("Timing", abs(lag) <= 1 and corr >= 0.6, f"movement lines up within {abs(lag)} frame{'s' if abs(lag) != 1 else ''} (correlation {corr:.2f})", "within 1 frame, 0.60 or more")
        # 4. both hands together
        both = live[0] & live[1] & (g.sure["l"] > 0.3) & (g.sure["r"] > 0.3)
        if both.sum() >= 3:
            off_ = pts[both, 1][:, None] - pts[both, 0][:, :, None]
            w = g.pair_weight[both]
            near = w.sum((1, 2)) > 0.3
            if near.sum() >= 3:
                d = (np.linalg.norm(off_ - g.pair[both], axis=3) * w).sum((1, 2)) / np.maximum(w.sum((1, 2)), 1e-9)
                e = float(np.median(d[near]) * 100)
                out["pair"] = e
                add("Hands to each other", e <= 3, f"{e:.1f} cm off (median) while close together", "at most 3 cm")
        # 5. the coding
        self._coding(g, m, code, live, chain, pts, on, off, add, out)
        # 6. anatomy
        x = m["x"].astype(float)
        over = np.maximum(np.maximum(x - HIGH.numpy(), LOW.numpy() - x), 0).max() * DEG
        add("Joint limits", over <= 5, f"{over:.0f}° past the limit at most", "at most 5°")
        deep = float(m["deep"]) * 100
        add("No hand inside the body or the other hand", deep <= 0.7, f"{deep:.1f} cm at the deepest", "at most 0.7 cm")
        q = Rotation.from_matrix(m["local"][:, :, :4].reshape(-1, 3, 3).astype(float)).as_quat().reshape(n, 2, 4, 4)
        dot = np.abs((q[1:] * q[:-1]).sum(-1)).clip(0, 1)
        jump = np.degrees(2 * np.arccos(dot)).max() * ref.fps
        out["jump"] = jump
        add("No jumps", jump <= 1500, f"fastest joint turns {jump:.0f}° a second", "at most 1500°")
        return out, checks

    def _lag(self, g, flat, mp, frame, live, rec, ref):
        best = None
        for k, j in ((1, 16), (0, 15)):
            t = np.flatnonzero(g.used["lr"[k]] & rec)
            if len(t) < 12:
                continue
            a = flat[t, k, 0]
            b = mp["pose"][frame[t], j, :2] * ref.wh
            if not np.isfinite(b).all():
                continue
            va, vb = np.gradient(a, axis=0), np.gradient(b, axis=0)
            if np.linalg.norm(a - a.mean(0), axis=1).max() < 12:
                continue
            row = []
            for s in range(-4, 5):
                i = np.arange(max(0, s), len(t) + min(0, s))
                p, q = va[i], vb[i - s]
                row.append((p * q).sum() / np.sqrt((p * p).sum() * (q * q).sum() + 1e-9))
            s = int(np.argmax(row)) - 4
            near = int(np.argmax(row[3:6])) - 1
            if row[near + 4] > row[s + 4] - 0.04:              # a flat top says nothing about the shift
                s = near
            if best is None or row[s + 4] > best[1]:
                best = (s, float(row[s + 4]))
        return best if best else (0, None)

    def _coding(self, g, m, code, live, chain, pts, on, off, add, out):
        parts = [p for p in code.parts if p.sign_type] if code else []
        if not parts:
            add("Coded description", False, "ASL-LEX leaves this sign's description open", "a description to compare with", True)
            return
        hands = [k for k in (0, 1) if live[k].sum() >= 4]
        two = any(p.two_handed for p in parts)
        arm = any(p.major == "Arm" for p in parts)
        # A second hand that the recording shows plainly is the signer's own, whatever the coding counts.
        plain = len(hands) == 2 and min(np.mean(g.sure["lr"[k]][live[k]] > 0.2) for k in hands) >= 0.15
        add("Hands used", (len(hands) == 2) == two or arm, f"{len(hands)}" + (", as in the recording" if plain and not two else ""),
            "2" if two else "1", plain and not two)
        bend = bend_of(chain, pts[:, :, 0])
        seen = {k: bend_of(g.ref.hand["lr"[k]][g.index][:, CHAIN], g.ref.hand["lr"[k]][g.index][:, 0]) for k in (0, 1)}
        for n, p in enumerate(parts):
            shape = SHAPES.get((p.handshape or "").lower())
            label = "Handshape" if len(parts) == 1 else f"Handshape, part {n + 1}"
            if shape:
                hit = lambda b, k: np.array([(lo - 12 <= b[:, f]) & (b[:, f] <= hi + 12) for f, (lo, hi) in enumerate(shape)]).sum(0) * live[k]
                run = lambda v: max(min(v[i:i + 3]) for i in range(len(v) - 2)) if len(v) > 2 else 0
                hits = {k: hit(bend[:, k], k) for k in hands}
                best = max(map(run, hits.values())) if hands else 0
                if hands:                                       # when the learner sees this handshape best
                    k = max(hits, key=lambda k: run(hits[k]))
                    good = np.flatnonzero(hits[k] >= best)
                    good = good[np.argmin(np.abs(good - np.median(good)))] if n == 0 or len(good) < 3 else good[len(good) * n // len(parts)]
                    out.setdefault("still", {})[n] = int(good)
                ref_best = max(run(hit(seen[k], k)) for k in hands) if hands else 0
                note = "" if best == 5 or ref_best > best else " (the reference signer's own hand is the same)"
                add(label, best >= 5, f"{best} of 5 fingers as in the coded {p.handshape}{note}", "5 of 5", best >= 4 and ref_best <= best)
                out.setdefault("shape_hits", []).append((int(best), int(ref_best)))
            where, touch = p.minor, p.contact
            if where in self.places:
                bone, spots = self.places[where]
                R, P = g.trunk_all[0][bone].numpy().astype(float), g.trunk_all[1][bone].numpy().astype(float)
                w = np.einsum("nij,kj->nki", R, spots - self.rig.rest[bone]) + P[:, None]
                near = {k: np.linalg.norm(pts[live[k], k][:, :, None] - w[live[k]][:, None], axis=3).min((1, 2)) for k in hands}
                d = min(v.min() for v in near.values()) * 100 if hands else 99
                if hands:
                    k = min(near, key=lambda k: near[k].min())
                    out.setdefault("place_at", {})[n] = int(np.flatnonzero(live[k])[near[k].argmin()])
                limit = 4.5 if touch else 9
                out.setdefault("location", []).append((where, d))
                own = [np.linalg.norm(g.goal["lr"[k]][live[k]][:, :, None] - w[live[k]][:, None], axis=3).min() for k in hands]
                same = bool(own) and min(own) * 100 > limit and out["backed"] >= 0.6
                add("Place" if len(parts) == 1 else f"Place, part {n + 1}", d <= limit,
                    f"{d:.1f} cm from the {where} at the closest" + (" (the reference signer's own hand stays away as well)" if same and d > limit else ""),
                    f"at most {limit} cm", same)
            elif where in ("HeadAway", "BodyAway"):
                head = g.head[1].numpy() + [0, 0.06, 0.04]
                y = 0.32 if where == "HeadAway" else 0.55
                base = head if where == "HeadAway" else g.base[1].numpy()
                d = min(np.linalg.norm(pts[live[k], k] - base[live[k]][:, None], axis=2).min() for k in hands) if hands else 9
                add("Place" if len(parts) == 1 else f"Place, part {n + 1}", d <= y, f"{d * 100:.0f} cm from it at the closest", f"within {y * 100:.0f} cm")
            if touch:
                body, hands_ = p.major in ("Head", "Body"), p.major in ("Hand", "Arm") or (p.major == "Neutral" and p.two_handed)
                if body or hands_:
                    gap = float(np.min(m["gap_site"][on:off + 1])) if body else float(np.min(m["gap_hands"][on:off + 1]))
                    out.setdefault("touch", []).append(gap * 100)
                    add("Touch" if len(parts) == 1 else f"Touch, part {n + 1}", gap <= 0.006, f"{max(gap, 0) * 100:.1f} cm apart at the closest", "touching (0.6 cm or less)")
