"""Respect a continuous plane when restoring exposure on a registered scan.

This module supplies constraints only. It never writes palette or identity
history, fills gaps across contours or asks a generator for another image.
"""

import cv2
import numpy as np
from . import moss_light as ml, press_edges
from .press_light import ramp
from .press_pigment import _poll, _range, _same, _smooth, _seams, _weak

VERSION = 'press-surface-1'


def _held_outline(p, over, support, held, stop):
    """Allow existing tone inside an ink-bounded accessory beyond the panel.

    Contours are measured on the entire scan. A panel cut, crop, bounding
    box or caption must never close an otherwise open surface. This only
    supplies permission to retain local donor tone. It assigns no class or
    person and provides no colour to another patch or a later page.
    """
    accept = np.zeros_like(p.g, bool)
    report = []
    g = p.g
    if not over.any() or min(g.shape) < 64 or p.unaltered is None:
        return accept, report
    if p.unaltered.dtype != np.uint8 or p.unaltered.shape != p.candidate.shape:
        return accept, report
    unit = max(1, round(min(g.shape) * 0.0019))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * unit + 1,) * 2)
    h, w = g.shape
    actors = []
    for body in p.layout.get('bodies', []):
        if not body.get('overlay') or not 0.72 <= body.get('score', 0) <= 1:
            continue
        x, y, r, b = body['rect']
        if not (0 <= x < r <= w and 0 <= y < b <= h):
            continue
        ids = [
            i
            for i, face in enumerate(p.portraits, 1)
            if face.get('id')
            and body.get('id')
            and face.get('overlay')
            and face.get('body') == body.get('id')
            and face.get('id') in body.get('faces', ())
        ]
        if len(ids) != 1:
            continue
        roi = np.s_[y:b, x:r]
        if not np.any(over[roi] & (p.owners[roi] == ids[0])):
            continue
        actors.append((ids[0], x, y, r, b))
    if not actors:
        return accept, report
    _poll(stop)

    # The cut must survive a stricter threshold without merging on crop.
    def pieces(t):
        field = cv2.morphologyEx(np.uint8(g >= t), cv2.MORPH_OPEN, kernel)
        return cv2.connectedComponentsWithStats(field, connectivity=4)

    count, labels, stats, _ = pieces(143)
    if count > 75000:
        return accept, report
    outside = (support == 0) & ~over
    size = np.bincount(labels[outside], minlength=count)
    limit = max(96, g.size // 2100)
    indices = np.flatnonzero((size >= limit) & (stats[:, 4] <= g.size * 0.12))
    if not indices.size or len(indices) > 120:
        return accept, report
    _poll(stop)
    _, strict, _, _ = pieces(174)
    for i in indices:
        if i == 0:
            continue
        _poll(stop)
        x, y, dx, dy, n = map(int, stats[i])
        if (
            min(x, y, w - x - dx, h - y - dy) < 3
            or min(dx, dy) < 8
            or not 0.15 < n / (dx * dy) < 0.88
            or size[i] < 0.63 * n
        ):
            continue
        options = [
            (ix, l, t, r, b)
            for ix, l, t, r, b in actors
            if l <= x and t <= y and r >= x + dx and b >= y + dy
        ]
        if len(options) != 1:
            continue
        actor = options[0][0]
        area = np.s_[y - 2 : y + dy + 2, x - 2 : x + dx + 2]
        same = labels[area] == i
        if np.any(held[area] & same):
            continue
        anchor = over[area][same]
        if not max(20, round(0.003 * n)) <= int(anchor.sum()) < 0.12 * n:
            continue
        if np.any((p.mat[area][same] != 0) & ~anchor) and np.mean(p.mat[area][same] != 0) > 0.09:
            continue
        if np.mean(p.prior[area][same] != 0) > 0.10:
            continue
        if any(
            np.any((v > 0) & (v != actor)) for v in (p.owners[area][same], p.claims[area][same])
        ):
            continue
        cut = strict[area][same]
        valid_hits = cut[cut > 0]
        if not valid_hits.size or np.bincount(valid_hits).max() < 0.72 * n:
            continue
        rim = cv2.dilate(np.uint8(same), np.ones((5, 5), 'u1')).astype(bool) & ~same
        if (g[area][rim] < 133).mean() < 0.4:
            continue
        # Both registered layers must already carry this tint. In particular
        # never paint a white gutter from its neighbour's colour.
        agree = _same(
            p.candidate[area],
            p.unaltered[area],
            ml.luma(p.candidate[area]),
            ml.luma(p.unaltered[area]),
        )
        tinted = (
            (_range(p.candidate[area]) > 16) & (_range(p.unaltered[area]) > 16) & (agree > 0.94)
        )
        if tinted[same].mean() < 0.68:
            continue
        neutral = (p.prior[area] == 0) & (p.mat[area] == 0)
        add = same & neutral & ~over[area]
        accept[area] |= add
        report.append(
            dict(box=[x, y, x + dx, y + dy], eligible=int(add.sum()), support=int(anchor.sum()))
        )
    return accept, report


def _ratio(g, image, before, weight, delta, stop):
    """Project the fraction of light instead of the direction of a quantized RGB vector.

    On an edge i,j with wi>=wj, the adjusted difference is the convex
    mixture at wj plus (wi-wj) times the donor displacement at i. Bound
    those two independent terms. Very small quantization rotations are
    irrelevant if both actual colour fields were already continuous.
    """
    cap = weight.astype('f', copy=True)
    costs = []
    inv = 1.0 / np.maximum(delta, 1.0)
    for axis in (0, 1):

        def step(x):
            z = np.swapaxes(x, 0, axis)
            return cv2.absdiff(z[1:], z[:-1])

        edge = np.maximum(step(g), step(image).max(2)).astype('f')
        other = step(before).max(2).astype('f')
        # 7.25+3.25=10.5, at most eleven code values after rounding.
        # At a genuine edge follow the contrast already in the image.
        mixed = np.maximum(7.25, edge * 1.10 + 1.25)
        allowance = np.maximum(3.25, edge * 0.15 + 1.2)
        limit = (mixed - edge) / np.maximum(0.001, other - edge)
        z = np.swapaxes(cap, 0, axis)
        bind = (limit < np.minimum(z[1:], z[:-1])) & (other > mixed)
        if bind.any():
            np.minimum(z[1:], limit, out=z[1:], where=bind)
            np.minimum(z[:-1], limit, out=z[:-1], where=bind)
        d = np.swapaxes(inv, 0, axis)
        costs.append((allowance * d[1:], allowance * d[:-1]))
        del other, limit, bind, mixed, edge, allowance
    # Propagate the cap from each reservation. Every update is monotone.
    for i in range(32):
        if i % 6 == 0:
            _poll(stop)
        changed = False
        for axis, (positive, negative) in enumerate(costs):
            z = np.swapaxes(cap, 0, axis)
            hi = cv2.add(z[:-1], positive)
            if (z[1:] > hi).any():
                np.minimum(z[1:], hi, out=z[1:])
                changed = True
            lo = cv2.add(z[1:], negative)
            if (z[:-1] > lo).any():
                np.minimum(z[:-1], lo, out=z[:-1])
                changed = True
        if not changed:
            break
    return cap


def evidence(p, old, y, gray, sunk, c, agree, valid, radius, w, cast, open_background, report):
    """Distinguish a shaded cloth fold from a nearly neutral open field."""
    # Preserve a modelled fold where the two fabric estimates agree on a
    # surface. A white sleeve in shadow may carry only a few code values
    # of chroma. Its brightness still differs from a sheet of blank paper.
    fabric = (p.mat == 10) & (p.prior == 10)
    if fabric.any():
        body = _smooth(fabric.astype('f'), max(2, radius // 2))
        shade = 1.0 - ramp(old, 165.0, 236.0)
        shade *= ramp(old, 51.0, 98.0) * ramp(gray, 86.0, 145.0)
        shade *= ramp(sunk, 1.0, 9.0) * ramp(body, 0.48, 0.95)
        shade *= ramp(c, 2.0, 10.0) * agree
        # A cold white/lit fabric can lose its folds even when it did
        # not hit the RGB white point. A dark fabric which is already
        # modelled has no reason to absorb this extra pass.
        light = ramp(y, 194.0, 238.0) * ramp(gray, 190.0, 240.0)
        field = _smooth(light * fabric, radius * 2)
        visible = ramp(field, 0.07, 0.38)
        strong = 0.74 * shade * visible
        report['fold_candidates'] = int((valid & fabric & (strong > w + 0.05)).sum())
        w = np.where(fabric, np.maximum(w, strong), w)
        del shade, strong, body
    del fabric
    if open_background.any():
        # A near-white blank plane with very low colour contrast in the input
        # and a light draft has no reliable evidence for a new blue-grey pool.
        pale = open_background & (p.g >= 246) & (y >= 245) & (ml.luma(p.context) >= 242)
        plain = ramp(_smooth(pale.astype('f'), radius), 0.38, 0.88)
        plain *= ramp(_smooth(old, radius), 213.0, 239.0) * (
            1.0 - ramp(_smooth(c, radius), 16.0, 32.0)
        )
        plain *= ramp(old, 222.0, 238.0) * (1.0 - ramp(c, 23.0, 39.0))
        scale = 1.0 - 0.91 * plain
        report['near_white'] = int((valid & (plain > 0.35)).sum())
        w *= scale
        cast *= scale
        del pale, plain, scale
    return w, cast


def _retract(page, previous, colour, held, sites, stop, *, limit=16):
    """Withdraw a small part of exposure at isolated final rounding conflicts.

    The weak-stroke test uses a three-pixel radius. Trial windows extend
    beyond both that stencil and the affected neighbours. Only moves towards
    each pixel's own earlier values are eligible. Full checks still follow.
    """
    g = page.g
    if not (0 < np.count_nonzero(sites) <= limit):
        return colour, 0
    out = colour.copy()
    touched = 0
    h, w = g.shape
    for y, x in zip(*np.where(sites)):
        _poll(stop)
        y, x = int(y), int(x)
        top, left = max(0, y - 10), max(0, x - 10)
        roi = np.s_[top : min(h, y + 11), left : min(w, x + 11)]
        cy, cx = y - top, x - left
        scan = g[roi]
        prior = previous[roi]
        y0 = ml.luma(prior)
        now = out[roi]
        occupied = held[roi]
        local = _weak(scan, y0, ml.luma(now))
        if not local[cy, cx]:
            continue
        prior_fault = _seams(scan, prior, now)
        # Try withdrawing one to four shades on a small side of the
        # stroke. Never change pixels already equal to their original.
        dy, dx = np.ogrid[: scan.shape[0], : scan.shape[1]]
        dy, dx = dy - cy, dx - cx
        neighbourhood = (dy * dy + dx * dx <= 9) & ~occupied
        difference = prior.astype('i2') - now
        budget = 4 - cv2.absdiff(now, colour[roi]).astype('i2')
        eligible = neighbourhood & np.any(difference != 0, axis=2)
        if not eligible.any():
            continue
        sides = [
            eligible & z
            for z in (
                dy > 0,
                dy < 0,
                dx < 0,
                dx > 0,
                dy + dx > 0,
                dy + dx < 0,
                dy - dx > 0,
                dy - dx < 0,
            )
        ]
        best = None
        for distance in (1, 2, 3, 4):
            step = np.minimum(budget, distance)
            correction = np.clip(difference, -step, step)
            for pick in sides:
                if not pick.any():
                    continue
                dst = now.copy()
                dst[pick] = (now[pick] + correction[pick]).astype('u1')
                fault = _weak(scan, y0, ml.luma(dst))
                if fault[cy, cx] or (fault & ~local).any():
                    continue
                if (_seams(scan, prior, dst) & ~prior_fault).any():
                    continue
                if press_edges.blocked(
                    press_edges.geometry(scan, page.context[roi], prior), ml.luma(dst)
                )[neighbourhood].any():
                    continue
                cost = int(np.abs(correction[pick]).sum())
                if best is None or cost < best[0]:
                    best = (cost, dst)
            if best is not None:
                break
        if best is not None:
            touched += int(np.any(now != best[1], axis=2).sum())
            out[roi] = best[1]
    if not touched:
        return colour, 0
    _poll(stop)
    if press_edges.blocked(press_edges.geometry(g, page.context, previous), ml.luma(out)).any():
        return colour, 0
    return out, int(np.count_nonzero(np.any(colour != out, axis=2)))


def reflection(p, valid, emitted, c, d, radius, report):
    """Distinguish reflected light on one ink-bounded face from a light source."""
    h, w = p.g.shape
    witness = (emitted > 0.5) & valid & (c >= 19) & (d >= 6)
    if not witness.any() or min(h, w) < 160 or not p.layout.get('panels'):
        return emitted
    unit = max(1, round(min(h, w) * 0.00165))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * unit + 1,) * 2)
    mask = cv2.morphologyEx(np.uint8(p.g >= 201), cv2.MORPH_OPEN, kernel)
    n, labels, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    size = st[:, 4]
    hits = np.bincount(labels[witness], minlength=n)
    ok = (hits > 0.48 * size) & (size >= max(264, radius * radius * 4)) & (size <= h * w * 0.085)
    ok[0] = False
    if not ok.any():
        return emitted
    # Decide once for the whole bright region. A pixelwise tint check
    # would carve the outline of the glow itself into the output.
    strong = (p.prior == 0) & (p.mat == 0) & (p.owners == 0) & (p.claims == 0)
    seen = np.minimum(_range(p.precise), _range(p.context))
    support = np.bincount(labels[strong], minlength=n)
    neutral = np.bincount(labels[strong & (seen <= 3)], minlength=n)
    tint = np.bincount(labels[strong & (seen >= 6) & witness], minlength=n)
    ok &= (support >= 0.75 * size) & (tint >= 0.51 * support) & (neutral <= 0.071 * support)
    marked = np.zeros(n, bool)
    for i in np.flatnonzero(ok):
        x, y, a, b, _ = st[i]
        if x < unit or y < unit or x + a > w - unit or y + b > h - unit:
            continue
        for item in p.layout['panels']:
            l, t, r, u = item['rect']
            if l <= x and t <= y and r >= x + a and u >= y + b:
                marked[i] = True
                break
    if not marked.any():
        return emitted
    region = marked[labels]
    report['reflected'] = int((witness & region).sum())
    report['planes'] = int(marked.sum())
    # A narrow feather inside pencil edges, continued with the usual
    # derivative bounds, leaves specular detail on this surface.
    distance = cv2.distanceTransform(np.uint8(region), cv2.DIST_L2, 3)
    return emitted * (1.0 - 0.84 * ramp(distance, 0.0, max(2, unit * 1.5)))
