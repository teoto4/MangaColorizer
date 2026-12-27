"""Remove unsupported lettering transferred as light onto blank paper.

Only allow the pixel's own pre-print luminance, with the current RGB
channel differences. Do not copy any colour or shape out of the donor.
"""

import cv2
import numpy as np
from . import press_pigment as pg, press_edges, skin_conflicts as sc, moss_light as ml
from .press_finish import text_mask

VERSION = 'press-paper-1'


def _gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _paper(rgb, floor, chroma):
    r, g, b = cv2.split(rgb)
    low = np.minimum(np.minimum(r, g), b)
    high = np.maximum(np.maximum(r, g), b)
    return (low >= floor) & (high - low <= chroma)


def _imprints(opened, precise, shift, old, donor, radius, stop):
    """Require a white plateau, a darker exterior and printed internal marks.

    Reject a smooth light source or a plain highlight even on a white scan.
    White here merely locates the plateau on the suspect pass. The evidence
    for marks must also appear in the actual change of exposure.
    """
    s = _gray(precise)
    peaks = opened & (s >= 254) & _paper(precise, 252, 3)
    minimum = max(300, round(0.02 * int(opened.sum())))
    if peaks.sum() < minimum:
        return []
    count, labels, stats, _ = cv2.connectedComponentsWithStats(peaks.astype('u1'), connectivity=4)
    if count > 32768:
        return []
    kernel = np.ones((radius | 1,) * 2, 'u1')
    imprints = []
    for i in np.flatnonzero(stats[1:, 4] >= minimum) + 1:
        pg._poll(stop)
        x, y, w, h, area = map(int, stats[i])
        if min(w, h) < 3 * radius or area < 0.38 * w * h:
            continue
        roi = np.s_[max(0, y - radius) : y + h + radius, max(0, x - radius) : x + w + radius]
        spot = labels[roi] == i
        if np.mean(shift[roi][spot] >= 3) < 0.72:
            continue
        filled = cv2.morphologyEx(spot.astype('u1'), cv2.MORPH_CLOSE, kernel)
        ring = opened[roi] & (filled == 0) & (cv2.dilate(filled, kernel) != 0)
        if ring.sum() < max(12, 0.025 * area):
            continue
        if np.mean((s[roi][ring] <= 248) & (shift[roi][ring] <= 1)) < 0.14:
            continue
        inner = opened[roi] & (cv2.erode(filled, kernel) != 0)
        holes = inner & (s[roi] <= 250) & (shift[roi] <= 1)
        if not max(12, 0.0025 * area) <= holes.sum() <= 0.12 * area:
            continue
        # Flatness of a whole panel can hide a faint real detail. Reject
        # even a small local confirmation of this shape in the donor.
        if any(
            abs(float(field[roi][spot].mean() - field[roi][sample].mean())) > 1.0
            for field in (old, donor)
            for sample in (holes, ring)
        ):
            continue
        # Flat sources may contain dither, but indistinct speckle has
        # neither clustered strokes nor a sizeable undisturbed plateau.
        ink = holes.astype('u1')
        if np.sum(inner & (cv2.dilate(ink, kernel) == 0)) < 0.25 * int(inner.sum()):
            continue
        _, _, marks, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        if np.count_nonzero(marks[1:, 4] >= 2) >= 4:
            imprints.append(dict(local_box=[x, y, x + w, y + h], marks=int(holes.sum())))
    return imprints


def _bound(y, delta, stop):
    """Stop at a source contour instead of leaving a fixed white rim.

    Allow at most one extra luminance code on any shared edge, including
    protected neighbours. Retract toward the old exposure only. The largest
    original displacement is eight and the propagation cost is at least one.
    """
    base = y.astype('i2')
    limits = [np.abs(np.diff(base, axis=axis)) + 1 for axis in (0, 1)]
    for _ in range(9):
        pg._poll(stop)
        light = base + delta
        amount = np.zeros_like(delta)
        for axis, limit in enumerate(limits):
            step = np.diff(light, axis=axis)
            extra = np.abs(step) - limit
            if not (extra > 0).any():
                continue
            d = np.swapaxes(delta, 0, axis)
            trim = np.swapaxes(amount, 0, axis)
            change = np.swapaxes(extra, 0, axis)
            slope = np.swapaxes(step, 0, axis)
            np.maximum(trim[1:], change, out=trim[1:], where=d[1:] * slope > 0)
            np.maximum(trim[:-1], change, out=trim[:-1], where=d[:-1] * slope < 0)
        if not amount.any():
            return delta
        delta -= np.sign(delta) * np.minimum(np.abs(delta), amount)
    return np.zeros_like(delta)


def _proposal(p, image, draft, region, clear, radius, stop):
    distance = cv2.distanceTransform(clear.astype('u1'), cv2.DIST_L2, 3)
    core = distance >= radius
    if int(core.sum()) < max(900, 0.10 * core.size):
        return None
    candidate = p.candidate[region]
    guard = _paper(draft, 246, 6) & _paper(candidate, 240, 6) & _paper(image, 232, 7)
    if p.unaltered is not None:
        guard &= _paper(p.unaltered[region], 240, 6)
    opened = core & guard
    if opened.sum() < 0.96 * core.sum():
        return None
    pg._poll(stop)
    old = _gray(candidate)
    donor = _gray(draft)
    y = _gray(image)
    spread = old[opened].std()
    # A model's white point can be below 255. Require agreement about
    # flatness, not a particular target value for the restored paper.
    if donor[opened].std() > 1.4 or spread > 1.4 or y[opened].std() < spread + 1.0:
        return None
    precise = p.precise[region]
    shift = y.astype('i2') - old
    influence = _gray(precise).astype('i2') - old
    if np.mean((shift[opened] * influence[opened]) < 0) > 0.02:
        return None
    marks = _imprints(opened, precise, shift, old, donor, radius, stop)
    if not marks:
        return None
    # Only reverse small light changes supported by the suspect rendering.
    # A stroke, claim, tinted patch or previous decision breaks the field.
    level = int(np.median(old[opened]))
    safe = (
        clear
        & guard
        & (np.abs(shift) <= 8)
        & (np.abs(old.astype('i2') - level) <= 4)
        & (shift * influence > 0)
        & (np.abs(shift) <= np.abs(influence) + 1)
    )
    delta = np.where(safe, -shift, 0).astype('i2')
    np.minimum(delta, 255 - image.max(2), out=delta)
    return _bound(y, delta, stop), dict(
        imprints=len(marks), sites=marks, level=level, open=int(opened.sum())
    )


def restore(p, image, draft, reserved, stop=lambda: False):
    """Apply before optional caption reclassification. Caller validates the union."""
    pg._poll(stop)
    report = dict(version=VERSION, status='no_evidence', changed=0, regions=[])
    panels = p.layout.get('panels', [])
    g = p.g
    if draft is None or min(g.shape) < 64 or not panels:
        report['status'] = 'unavailable'
        return image, report
    if (
        image.shape != (*g.shape, 3)
        or image.dtype != np.uint8
        or reserved.shape != g.shape
        or reserved.dtype != np.bool_
        or draft.ndim != 3
        or draft.shape[2] != 3
        or draft.dtype != np.uint8
        or min(draft.shape[:2]) < 32
        or abs(draft.shape[1] / draft.shape[0] - g.shape[1] / g.shape[0]) > 0.035
    ):
        raise ValueError('Несовместимые данные проверки пустого фона')
    if draft.shape != image.shape:
        draft = cv2.resize(draft, g.shape[::-1], interpolation=cv2.INTER_CUBIC)
    support = sc._panels(g.shape, panels, g.shape[::-1])
    eligible = (
        (g >= 253)
        & ~p.lock
        & ~reserved
        & ~text_mask(p)
        & (p.prior == 0)
        & (p.mat == 0)
        & (p.owners == 0)
        & (p.claims == 0)
        & ~sc._boundaries(support)
    )
    out = image
    rects = (item['rect'] for item in panels)
    for i, rect in enumerate(sorted(rects, key=lambda a: -(a[2] - a[0]) * (a[3] - a[1])), 1):
        pg._poll(stop)
        l, t, r, b = map(int, rect)
        roi = np.s_[t:b, l:r]
        w, h = r - l, b - t
        radius = max(4, round(min(w, h) * 0.018))
        mask = eligible[roi] & (support[roi] == i)
        if min(w, h) < 64 or mask.sum() < 0.15 * mask.size:
            continue
        # Even a one-code mark on an otherwise saturated scan is evidence
        # against changing its pixels or closing a path through it.
        mask &= g[roi] == np.bincount(g[roi][mask]).argmax()
        mask[[0, -1]] = False
        mask[:, [0, -1]] = False
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('u1'), connectivity=4)
        if n > 32768:
            continue
        for j in np.flatnonzero(stats[1:, 4] >= 0.15 * mask.size) + 1:
            pg._poll(stop)
            x, y, width, height, _ = map(int, stats[j])
            # Interior windows, balloons, white clothes and other closed
            # objects are not a panel's open ground.
            if sum(v <= 2 * radius for v in (x, y, w - x - width, h - y - height)) < 3:
                continue
            result = _proposal(p, image[roi], draft[roi], roi, labels == j, radius, stop)
            if result is None:
                continue
            delta, evidence = result
            active = delta != 0
            if not active.any():
                continue
            if out is image:
                out = image.copy()
            out[roi][active] = (image[roi][active] + delta[active, None]).astype('u1')
            changed = int(active.sum())
            report['changed'] += changed
            report['regions'].append(dict(box=[l, t, r, b], changed=changed, **evidence))
    if out is image:
        return image, report
    pg._poll(stop)
    y = ml.luma(out)
    if pg._seams(g, image, out).any():
        reason = 'seams'
    elif pg._weak(g, ml.luma(image), y).any():
        reason = 'fine_lines'
    elif press_edges.blocked(press_edges.geometry(g, p.context, image), y).any():
        reason = 'strokes'
    else:
        pg._poll(stop)
        return out, dict(report, status='hypothesis')
    return image, dict(
        report, status='declined', reason=reason, proposed=report['changed'], changed=0
    )
