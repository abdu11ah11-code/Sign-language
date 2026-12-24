"""Where each hand is in every frame of a reference video: the square that is cut out for the 3D model.

MediaPipe's hand landmarks give the square wherever they were found. In the frames they miss
(motion blur, one hand behind the other) the body tracker's wrist and knuckles carry it on, with
the offset between the two trackers taken from the nearest frames that have both.
Sides are always the signer's own left and right.

A general hand detector (RT-DETR) was tried first and dropped: in these videos it often took the
face for a hand, which put the 3D model's crop in the wrong place.
"""
import numpy as np

SIDES = ("left", "right")
# MediaPipe Pose: wrist, little finger, index finger.
POSE_HAND = {"left": (15, 17, 19), "right": (16, 18, 20)}
#: Side of the square, in hand sizes: seen by the hand tracker, or carried on from the body.
MARGIN, WIDE = 1.5, 1.8


def _fill(x, ok):
    """Linear fill of missing rows; the ends hold their nearest value."""
    t = np.arange(len(x))
    return np.stack([np.interp(t, t[ok], x[ok, k]) for k in range(x.shape[1])], 1)


def _smooth(x, w):
    k = np.hanning(w + 2)[1:-1]
    p = np.pad(x, ((w // 2, w // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(p[:, i], k / k.sum(), mode="valid") for i in range(x.shape[1])], 1)


def seen(track, side):
    """The frames in which the hand tracker found this hand, without obvious left/right mix-ups."""
    hand = {s: track[k][..., :2] for s, k in (("left", "lh"), ("right", "rh"))}
    ok = {s: np.isfinite(h).all((1, 2)) for s, h in hand.items()}
    # Both landmark sets on the same pixels: the tracker gave one hand twice. The body decides whose it is.
    other = "right" if side == "left" else "left"
    twice = ok[side] & ok[other] & (np.linalg.norm(hand[side] - hand[other], axis=2).mean(1) < 0.02)
    wrist = {s: track["pose"][:, POSE_HAND[s][0], :2] for s in SIDES}
    near = {s: np.linalg.norm(hand[side][:, 0] - wrist[s], axis=1) for s in SIDES}
    return ok[side] & ~(twice & (near[side] > near[other]))


def squares(track, side, wh):
    """``(n, 3)`` centre x, centre y and side in pixels, and which frames the hand tracker saw."""
    ok = seen(track, side)
    hand = track["lh" if side == "left" else "rh"][..., :2] * wh
    p = track["pose"][:, list(POSE_HAND[side]), :2] * wh
    body = p[:, 0] + 1.25 * (p[:, 1:].mean(1) - p[:, 0])
    unit = np.nanmedian(np.linalg.norm((track["pose"][:, 11, :2] - track["pose"][:, 12, :2]) * wh, axis=1))
    size = np.full((len(p), 1), unit * 0.42)
    centre = body
    if ok.any():
        lo, hi = hand.min(1), hand.max(1)
        mid = (lo + hi) / 2
        # The palm keeps its length when the fist closes, so it sets a floor for the size.
        palm = np.linalg.norm(hand[:, 9] - hand[:, 0], axis=1)
        full = np.maximum((hi - lo).max(1), 1.5 * palm)[:, None]
        size = _smooth(_fill(full, ok), 5)
        centre = np.where(ok[:, None], mid, body + _fill(mid - body, ok))
    box = np.concatenate([centre, np.clip(size, unit * 0.2, unit * 0.9) * np.where(ok, MARGIN, WIDE)[:, None]], 1)
    return box.astype(np.float32), ok


def recentre(box, kp, present, wh):
    """The square moved onto the joints the 3D model found, and which frames moved enough to redo."""
    out = np.array(box)
    good = (present > 0.5) & (kp > 0).all(-1) & (kp < wh).all(-1)
    enough = good.sum(1) >= 12
    q = np.where(good[..., None], kp, np.nan)
    lo = np.nanmin(np.where(enough[:, None, None], q, 0), 1)
    hi = np.nanmax(np.where(enough[:, None, None], q, 0), 1)
    size = (hi - lo).max(1) * MARGIN
    off = np.linalg.norm((lo + hi) / 2 - box[:, :2], axis=1) / box[:, 2]
    redo = enough & ((off > 0.14) | (size > box[:, 2] * 1.25) | (size < box[:, 2] * 0.62))
    out[redo, :2] = ((lo + hi) / 2)[redo]
    out[redo, 2] = np.clip(size, box[:, 2] * 0.5, box[:, 2] * 1.6)[redo]
    return out, redo
