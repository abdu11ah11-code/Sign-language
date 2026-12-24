"""Splits a solved clip into raising the hands, the sign itself with its holds, and lowering them."""
import numpy as np
from scipy.ndimage import gaussian_filter1d


def speed(points, fps):
    """Speed of a hand (metres a second) from its solved points ``(n, k, 3)``."""
    c = gaussian_filter1d(points, 1.0, axis=0, mode="nearest")
    return np.linalg.norm(np.gradient(c, axis=0), axis=2).mean(1) * fps


def edge(v, height, used, forward=True):
    """The first frame in which a hand has arrived: where the raising movement has slowed down."""
    t = np.flatnonzero(used)
    if len(t) < 6:
        return int(t[0]) if forward else int(t[-1])
    order = t if forward else t[::-1]
    v, h = v[order], height[order]
    top = h.max() - 0.25 * max(h.max() - h[0], 0.02)         # most of the way up
    peak = 0.0
    for i in range(len(order)):
        peak = max(peak, v[i])
        slow = v[i] < max(0.45 * peak, 0.12)
        turn = 0 < i < len(order) - 1 and v[i] <= v[i - 1] and v[i] < v[i + 1] and v[i] < 0.75 * peak
        if h[i] >= top and (slow or turn):
            return int(order[i])
        if i > 0.45 * len(order):
            break
    return int(order[min(int(0.2 * len(order)), len(order) - 1)])


def split(points, used, fps, dominant, touch=None):
    """``on``, ``off`` and the phases, from both hands' points ``(n, 2, k, 3)`` and use ``(n, 2)``.

    ``touch`` marks the frames in which the sign's coded contact is made: they belong to the sign.
    """
    n = len(points)
    v = np.stack([speed(points[:, k], fps) for k in (0, 1)], 1)
    y = points[:, :, :, 1].mean(2)
    who = [k for k in (0, 1) if used[:, k].any()]
    k = dominant if used[:, dominant].any() else who[0]
    on, off = edge(v[:, k], y[:, k], used[:, k]), edge(v[:, k], y[:, k], used[:, k], False)
    if off - on < 3:
        t = np.flatnonzero(used[:, k])
        on, off = int(t[0] + 0.2 * len(t)), int(t[-1] - 0.2 * len(t))
    if touch is not None and touch.any():
        t = np.flatnonzero(touch)
        on, off = min(on, int(t[0])), max(off, int(t[-1]))
    fast = np.where(used, v, 0).max(1)
    still = fast < max(0.10, 0.18 * np.percentile(fast[on:off + 1], 95))
    out, a = [dict(kind="raise", a=0, b=on)], on
    runs = np.flatnonzero(np.diff(np.concatenate([[0], still[on:off + 1], [0]])))
    for p, q in zip(runs[::2] + on, runs[1::2] + on - 1):
        if q - p < 3:
            continue
        if p > a:
            out.append(dict(kind="move", a=int(a), b=int(p)))
        out.append(dict(kind="hold", a=int(p), b=int(q)))
        a = q
    if a < off:
        out.append(dict(kind="move", a=int(a), b=int(off)))
    out.append(dict(kind="lower", a=int(off), b=n - 1))
    return on, off, out
