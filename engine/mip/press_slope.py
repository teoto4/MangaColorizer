"""Limit new RGB and luma edges according to the original drawing.

A change may erase a false edge in an earlier print. It may add only a
small further step in either direction on a smooth surface. Distinct checks
preserve the sign and contrast of the original lines.
"""

import numpy as np
import cv2
from . import press_pigment as pg


def budget(g):
    # The result is a pair of planes indexed by the left/top endpoint.
    h, w = g.shape
    limits = []
    for axis in (1, 0):
        a, b = (np.s_[:, :-1], np.s_[:, 1:]) if axis == 1 else (np.s_[:-1], np.s_[1:])
        if not g[a].size:
            limits.append(np.full(h * w, 515, dtype="i2"))
            continue
        scan = cv2.absdiff(g[a], g[b])
        # A contrast in one *printed* channel is not evidence that there
        # was a boundary in the original drawing.
        span = np.maximum(0, scan.astype("i") - 4)
        d = np.minimum(515, 5 + span + span * span // 40)
        pad = np.full((h, w), 515, "i2")
        pad[a] = d
        limits.append(pad.ravel())
    return limits


def _values(rgb):
    return np.column_stack((rgb, cv2.cvtColor(rgb[None], cv2.COLOR_RGB2GRAY)[0])).astype("i2")


def _guard(previous, trial, t, limit, ids):
    # A *reduction* of an existing edge in the same channel is safe.
    # This still limits a contrast reversal or an edge in a new channel.
    if not len(ids):
        return ids
    start = _values(previous[ids]) - _values(previous[ids + t])
    finish = _values(trial[ids]) - _values(trial[ids + t])
    excess = np.maximum(finish, 0) - np.maximum(start, 0)
    deficit = np.maximum(-finish, 0) - np.maximum(-start, 0)
    return ids[np.maximum(excess, deficit).max(1) > limit[ids]]


def glitches(old, new, limits):
    w = old.shape[1]
    before = old.reshape(-1, 3)
    current = new.reshape(-1, 3)
    delta = cv2.subtract(current, before, dtype=cv2.CV_16S)
    luma = cv2.subtract(
        cv2.cvtColor(new, cv2.COLOR_RGB2GRAY),
        cv2.cvtColor(old, cv2.COLOR_RGB2GRAY),
        dtype=cv2.CV_16S,
    ).ravel()
    bad = []
    for j, t in enumerate((1, w)):
        if len(before) <= t:
            bad.append(np.array([], dtype="i"))
            continue
        jumps = cv2.absdiff(delta[:-t], delta[t:]).max(1)
        high = np.maximum(jumps, np.abs(luma[:-t] - luma[t:]))
        ids = np.flatnonzero(high > limits[j][:-t]).astype("i")
        if len(ids) > 950000:
            raise ValueError("Слишком много скачков тени")
        bad.append(_guard(before, current, t, limits[j], ids))
    return bad


def _near(touched, step):
    return np.unique(np.concatenate([touched, touched[touched >= step] - step]))


def soften(old, target, trial, strength, limits, stop, touched=None, *, reference=None):
    """Only decrease the current mix of target and old, in place.

    On the first visit check the whole page. After each reduction the only
    pairs which can violate a satisfied constraint touch one of the updated
    pixels. Iterate *synchronously* so reflection cannot change visit order.
    Row ends are padded above the maximum possible residual difference.

    If two valid alternatives replace each other on a common print, limit
    gradients against that common reference. Always retract toward old, the
    already verified alternative. Its unselected pixels must never move.
    """
    if touched is not None and not touched.size:
        return (0, 0)
    w = old.shape[1]
    guide = old if reference is None else reference
    baseline = guide.reshape(-1, 3)
    before = old.reshape(-1, 3)
    dest = target.reshape(-1, 3)
    current = trial.reshape(-1, 3)
    allpix = np.ones(len(before), "f")
    total = 0
    for wave in range(80):
        pg._poll(stop)
        if touched is None or touched.size > 85000:
            bad = glitches(guide, trial, limits)
        else:
            bad = []
            for j, stride in enumerate((1, w)):
                ids = _near(touched, stride)
                ids = ids[limits[j][ids] < 515]
                bad.append(_guard(baseline, current, stride, limits[j], ids))
        count = sum(len(q) for q in bad)
        if not count:
            return total, wave
        if count > 800000:
            raise ValueError("Слишком много скачков тени")
        total += count
        allpix.fill(1)
        for j, stride in enumerate((1, w)):
            for offset in range(0, len(bad[j]), 32768):
                i = bad[j][offset : offset + 32768]
                t = i + stride
                before_a = _values(before[i])
                before_b = _values(before[t])
                a = np.float32(_values(current[i]) - before_a)
                b = np.float32(_values(current[t]) - before_b)
                gap = a - b
                direction = np.sign(gap)
                if reference is None:
                    cancel = np.maximum(0, (before_b - before_a) * direction)
                else:
                    # Signed headroom after the preceding proposal. Any step
                    # it has already used comes out of this same budget.
                    origin = _values(baseline[i]) - _values(baseline[t])
                    cancel = np.maximum(0, origin * direction) - (before_a - before_b) * direction
                force = np.abs(gap) - cancel - limits[j][i, None]
                left = a * direction
                right = -b * direction
                size = np.maximum(left, 0) + np.maximum(right, 0)
                cut = np.where(
                    force > 0, np.maximum(0.0, 1.0 - (force + 1.6) / np.maximum(1.0, size)), 1.0
                )
                np.minimum.at(allpix, i, np.where(left > 0, cut, 1.0).min(1))
                np.minimum.at(allpix, t, np.where(right > 0, cut, 1.0).min(1))
        touched = np.flatnonzero(allpix < 1).astype("i")
        if not touched.size:
            raise ValueError("Остановка при сглаживании")
        raw = dest[touched].astype("f") - before[touched]
        strength[touched] *= allpix[touched]
        current[touched] = np.uint8(
            np.rint(before[touched] + raw * strength[touched, None]).clip(0, 255)
        )
    raise ValueError("Не удалось согласовать границы тени")


def check(gray, previous, trial):
    """Check the composed residual, including where two optional layers meet."""
    if any(len(part) for part in glitches(previous, trial, budget(gray))):
        raise ValueError("При объединении слоёв появился скачок света")
