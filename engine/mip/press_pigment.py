"""Preserve broad colour and modelling when the paper estimate bleaches a surface.

Inputs are existing, registered RGB layers on the original scan. No image
generation, new registration, colour labels or global saturation controls.
"""

import cv2
import numpy as np
import registration
from . import moss_light as ml, press_light as pl, skin_conflicts as sc, press_edges

VERSION = 'press-pigment-12'


def _poll(stop):
    if stop():
        raise InterruptedError('Сохранение пигмента приостановлено')


def _range(c):
    r, g, b = cv2.split(c)
    return (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)).astype('f')


def _smooth(a, r):
    return cv2.boxFilter(a, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REPLICATE)


def _same(src, dst, s, t):
    # A stable hue can survive a loss of saturation, including at the white point.
    x = src.astype('f') - s[..., None]
    y = dst.astype('f') - t[..., None]
    return np.clip(pl.dots(x, y) / np.maximum(0.001, pl.nm(x) * pl.nm(y)), -1.0, 1.0)


def _overlay(p):
    """High-confidence actors drawn across the panel grid or in the gutter.

    A frame detector may describe a full-height figure as an overlay rather
    than a panel. Only the assigned pixels belong to the overlay.
    """
    take = np.zeros_like(p.g, bool)
    if p.strength is None:
        return take
    for i, person in enumerate(p.portraits, 1):
        if not person.get('overlay') or not person.get('body'):
            continue
        for body in p.layout.get('bodies', []):
            if (
                not body.get('overlay')
                or not 0.55 <= body.get('score', 0) <= 1
                or not person.get('id')
                or person['id'] not in body.get('faces', ())
                or person.get('body') != body.get('id')
            ):
                continue
            x, y, r, b = body['rect']
            cut = np.s_[max(0, y) : max(0, b), max(0, x) : max(0, r)]
            take[cut] |= (
                (p.owners[cut] == i)
                & (p.strength[cut] >= 128)
                & ((p.claims[cut] == 0) | (p.claims[cut] == i))
            )
    return take


def _cap(g, image, magnitude, direction, stop):
    """Bound a change along each *shared* edge, including next to margins.

    A corner touching a strong line is not a reason to ignore a smooth edge
    in the other direction. Use the response of the original on that edge.
    """
    cap = magnitude.copy()
    cost = []
    for axis in (0, 1):
        m = np.swapaxes(g, 0, axis)
        z = np.swapaxes(image, 0, axis)
        stroke = cv2.absdiff(m[1:], m[:-1])
        edge = np.maximum(stroke, cv2.absdiff(z[1:], z[:-1]).max(2))
        # A scalar cap alone permits large jumps when two directions rotate
        # on the same flat paper. Budget amplitude and rotation separately.
        step = np.maximum(3.25, edge.astype('f') * 0.15 + 1.2)
        d = np.swapaxes(direction, 0, axis)
        # On open paper a tile-dependent lift may have created a step.
        # Allow ONLY the brighter side to use up a gap common to all channels.
        # This constraint survives later reductions in a neighbour's weight.
        white = (stroke < 5) & (np.minimum(m[1:], m[:-1]) > 210) & (edge > 5)
        upward = step.copy()
        downward = step
        if white.any():
            u, v = np.where(white)
            diff = z[u + 1, v].astype('i2') - z[u, v]

            def extra(a, offset):
                return np.where((d[u + offset, v] <= 0.0).all(1), a.min(1), 0)

            upward[u, v] = np.maximum(3.25, extra(diff, 1))
            downward[u, v] = np.maximum(3.25, extra(-diff, 0))
        rotate = cv2.absdiff(d[1:], d[:-1]).max(2)
        allowance = np.maximum(2.45, edge.astype('f') * 0.10 + 1.4)
        limit = allowance / np.maximum(rotate, 0.001)
        a = np.swapaxes(cap, 0, axis)
        original = np.swapaxes(magnitude, 0, axis)
        at = np.minimum(original[1:], original[:-1]) > limit
        if at.any():
            np.minimum(a[1:], limit, out=a[1:], where=at)
            np.minimum(a[:-1], limit, out=a[:-1], where=at)
        cost.append((upward, downward))
        del rotate, limit, at
    for i in range(min(25, int(magnitude.max() // 3.25) + 1)):
        if i % 6 == 0:
            _poll(stop)
        changed = False
        for axis in (0, 1):
            z = np.swapaxes(cap, 0, axis)
            upward, downward = cost[axis]
            high = cv2.add(z[:-1], upward)
            low = cv2.add(z[1:], downward)
            if (z[1:] > high).any():
                np.minimum(z[1:], high, out=z[1:])
                changed = True
            if (z[:-1] > low).any():
                np.minimum(z[:-1], low, out=z[:-1])
                changed = True
        if not changed:
            break
    return cap


def restore(p, image, locked, stop=lambda: False, *, surface=None):
    _poll(stop)
    g = p.g
    before = p.candidate
    ramp = pl.ramp
    report = dict(version=VERSION, status='no_evidence', changed=0)
    if (
        image.shape != (*g.shape, 3)
        or image.dtype != np.uint8
        or before.shape != image.shape
        or before.dtype != np.uint8
        or locked.shape != g.shape
        or locked.dtype != np.bool_
        or p.lock.shape != g.shape
        or p.lock.dtype != np.bool_
    ):
        raise ValueError('Несовместимые данные сохранения цвета')
    if min(g.shape) < 3 or not p.layout.get('panels'):
        report['status'] = 'unavailable'
        return image, report
    support = sc._panels(g.shape, p.layout['panels'], g.shape[::-1])
    over = _overlay(p)
    excluded = sc._boundaries(support) & ~over
    if surface is not None:
        carried, objects = surface._held_outline(p, over, support, locked | p.lock, stop)
        excluded &= ~carried
        report.update(surface=surface.VERSION, outlines=objects)
        del objects
    protected = locked | p.lock | (g <= 32) | excluded
    del excluded
    del support
    old = ml.luma(before)
    y = ml.luma(image)
    # A larger white lift pushes dominant channels against 255. This destroys
    # shape and chroma even when the light pass never intentionally desaturates.
    sunk = y - old
    c = _range(before)
    d = _range(image)
    lost = c - d
    relevant = (sunk > 0) & ~protected & (g > 60) & (c > 2) & (old >= 50)
    if not relevant.any():
        return image, report
    radius = max(3, round(min(g.shape) * 0.007))
    _poll(stop)
    diff = _same(before, image, old, y)
    agree = np.maximum(ramp(diff, 0.76, 0.98), 1.0 - ramp(d, 1.0, 7.0))
    # A true change to a confirmed palette beats the initial direction.
    valid = relevant & (agree > 0.001)
    if not valid.any():
        return image, report
    del diff
    gray = g.astype('f')
    confidence = ramp(c, 6.0, 23.0) * ramp(old, 57.0, 143.0) * ramp(253.0 - old, 0.0, 18.0)
    colour_loss = ramp(lost, 2, 16) * ramp(lost / np.maximum(1, c), 0.025, 0.28)
    value_loss = ramp(sunk, 4.0, 34.0) * ramp(y, 158.0, 244.0)
    # Preserve modelling on the entire same-coloured surface, not only
    # individual clipped pixels. Neutral reflections remain highlights.
    signal = np.maximum(colour_loss, 0.86 * value_loss)
    cue = np.maximum(signal, _smooth(signal * relevant, radius * 2) * 0.82)
    w = confidence * cue * ramp(sunk, 0.1, 3.0) * ramp(gray, 77.0, 157.0) * agree
    area = _smooth(confidence * valid, radius)
    w *= 0.62 + 0.38 * ramp(area, 0.05, 0.67)
    # A weak, isolated secondary class is not a new light source. On open
    # paper match the amount of exposure to the two continuous light fields
    # rather than to the single, sometimes fragmented segmentation label.
    target = ml.luma(p.context)
    free_cast = (p.prior == 0) & (p.owners == 0) & (p.claims == 0)
    cast = free_cast.astype('f') * ramp(gray, 173.0, 235.0) * ramp(target - old, 31.0, 66.0)
    cast *= ramp(_smooth(c, radius), 5, 14) * ramp(old, 88.0, 137.0) * agree
    cast *= ramp(y, 145.0, 183.0) * ramp(sunk, 3.0, 17.0)
    # Retain soft highlights really present on the other rendering. A plain
    # achromatic area has no licence to inherit the hue of nearby objects.
    ceiling = (0.24 + 0.32 * (1.0 - ramp(_smooth(c, radius), 2.0, 18.0))) * (target - old)
    restored = ramp(c, 3.0, 11.0) * np.clip(1.0 - ceiling / np.maximum(sunk, 1.0), 0, 0.92)
    w += cast * (restored - w)
    del target, free_cast, ceiling
    # A likely emitter is a smooth bright field with a large local contrast
    # to the drawing model, not just a bright point in a painted garment.
    open_background = (p.prior == 0) & (p.mat == 0) & (p.owners == 0) & (p.claims == 0)
    if surface is not None:
        w, cast = surface.evidence(
            p, old, y, gray, sunk, c, agree, valid, radius, w, cast, open_background, report
        )
    shining = (open_background & (g > 232) & (y > 225) & (ml.luma(p.context) > 227)).astype('f')
    hot = shining * ramp(sunk, 38.0, 79.0)
    bright = _smooth(hot, radius)
    # A gradual falloff outside a bright centre avoids a boxy halo. A
    # source-defined dark edge still separates the neighbouring surfaces.
    near = cv2.distanceTransform((bright < 0.54).astype('uint8'), cv2.DIST_L2, 3)
    emitted = (1.0 - ramp(near, 0.6 * radius, 8.0 * radius)) * _smooth(
        open_background.astype('f'), 2
    )
    emitted *= ramp(_smooth(gray, radius), 164.0, 226.0)
    if surface is not None:
        emitted = surface.reflection(p, valid, emitted, c, d, radius, report)
    w *= 1.0 - emitted
    cast *= 1.0 - emitted
    report['emissive'] = int(((emitted > 0.5) & valid).sum())
    del open_background, hot, near, shining, bright, emitted
    del area, value_loss, colour_loss, sunk, signal, cue, gray
    # Do not let a large exposure decision create a rectangular crop mark.
    free = (~protected) & valid
    space = cv2.distanceTransform((~(protected & (g > 76))).astype('uint8'), cv2.DIST_L2, 3)
    support = _smooth(w, 3)
    w = np.minimum(w, _smooth(support, 2) * 1.21)
    # A small area of deep cast may be softer than the neighbouring shaded paper.
    weight = (0.35 * w + 0.65 * support) * 0.92
    weight += cast * (restored - weight)
    weight *= ramp(space, 0, max(10, round(radius * 1.4)))
    del cast, restored
    weight *= valid
    if surface is not None and carried.any():
        weight[carried] *= 0.40
        del carried
    delta = cv2.absdiff(image, before).max(2).astype('f')
    weight = np.minimum(weight, 74.0 / np.maximum(1.0, delta))
    use = free & (weight * delta >= 0.5)
    if not use.any():
        return image, report
    _poll(stop)
    out = image.copy()
    # Only borrow the amount of exposure. Never mix the colour itself
    # across a boundary, a fine ink stroke, or into transparent white.
    if surface is not None:
        fraction = surface._ratio(g, image, before, weight, delta, stop)
        correction = (before.astype('f') - image) * fraction[..., None]
    else:
        direction = (before.astype('f') - image) / np.maximum(1.0, delta[..., None])
        bound = _cap(g, image, weight * delta, direction, stop)
        correction = direction * bound[..., None]
    out[use] = np.rint(image[use] + correction[use]).clip(0, 255).astype('uint8')
    changed = np.any(out != image, axis=2)
    report.update(
        status='hypothesis',
        overlay=int((changed & over).sum()),
        changed=int(changed.sum()),
        restored=int((changed & (lost >= 9)).sum()),
    )
    return out, report


def _weak(original, above, below):
    """Catch weakened fine lines after scale-space filtering, including small hatching."""
    g = registration.gradients(original)
    norm = np.sqrt((g * g).sum(2))

    def score(y):
        return (g * registration.gradients(y.astype('uint8'))).sum(2)

    return (norm > 0.27) & (score(above) > 0.61 * norm) & (score(below) < 0.41 * norm)


def _seams(gray, previous, colour):
    """Check BOTH sides of every unexpectedly sharp transition after projection."""
    bad = np.zeros_like(gray, bool)
    for axis in (0, 1):

        def step(v):
            d = np.swapaxes(v, 0, axis)
            return cv2.absdiff(d[1:], d[:-1])

        edge = (step(gray) < 5) & (step(previous).max(2) < 6) & (step(colour).max(2) >= 12)
        a = np.swapaxes(bad, 0, axis)
        a[:-1] |= edge
        a[1:] |= edge
    return bad


def constrain(p, previous, colour, locked, stop=lambda: False, *, surface=None):
    """Keep earlier strong strokes as well as very fine ink details."""
    _poll(stop)
    reference = press_edges.geometry(p.g, p.context, previous)
    y0 = ml.luma(previous)
    y = ml.luma(colour)
    trouble = press_edges.blocked(reference, y)
    del reference
    faint = _weak(p.g, y0, y)
    diagnostics = {'at_risk': int(trouble.sum()), 'faint': int(faint.sum())}
    danger = trouble | faint
    if not danger.any() and not _seams(p.g, previous, colour).any():
        return colour, diagnostics
    # A full rollback around every weak dot is itself visible as a chain
    # of white pearls on a continuous fold. Keep a locally constant exposure
    # *difference* around weak edges. This preserves shading on both sides.
    out = colour
    reserve = locked | p.lock | (p.g <= 32) | ~np.any(colour != previous, axis=2)
    for attempt in range(3):
        _poll(stop)
        if faint.any():
            distance = cv2.distanceTransform((~faint).astype('uint8'), cv2.DIST_L2, 3)
            strength = 1.0 - pl.ramp(distance, 2.0, 11.0)
            weight = strength * (~reserve)
            offset = ml.luma(out) - y0
            smooth = cv2.GaussianBlur(offset, (17, 17), 3.0 + attempt)
            step = np.rint(np.clip((smooth - offset) * weight, -8, 8))
            pick = step != 0
            if pick.any():
                if out is colour:
                    out = out.copy()
                out[pick] = np.clip(out[pick].astype('f') + step[pick, None], 0, 255).astype(
                    'uint8'
                )
            del distance, strength, weight, offset, smooth, step, pick
        out, log = press_edges.recover(p.g, p.context, previous, reserve, out, stop)
        diagnostics['edges'] = log
        faint = _weak(p.g, y0, ml.luma(out))
        if not faint.any():
            break
    if surface is not None and 0 < np.count_nonzero(faint) <= 96:
        # A nearly recovered stroke can trigger a visibly wide halo if
        # immediately treated like a failed region. Try retracting only a
        # few code values at its sites first. The ordinary fallback remains.
        out, count = surface._retract(p, previous, out, reserve, faint, stop, limit=96)
        if count:
            diagnostics['fine_retraction'] = count
            faint = _weak(p.g, y0, ml.luma(out))
    # A strong stroke can force the projection to copy back a few pixels.
    # Limit only unresolved conflicts, never the entire outline of a fold.
    abrupt = _seams(p.g, previous, out)
    diagnostics['seams'] = int(abrupt.sum())
    danger = abrupt | faint
    for attempt in range(3):
        if not (abrupt.any() or faint.any()):
            break
        _poll(stop)
        distance = cv2.distanceTransform((~danger).astype('uint8'), cv2.DIST_L2, 3)
        taper = pl.ramp(distance, 4.0 + attempt, 22.0 + attempt * 10.0)
        select = (taper < 1) & (~reserve)
        pre = previous[select].astype('f')
        out[select] = np.rint(pre + (out[select] - pre) * taper[select, None]).astype('uint8')
        out, log = press_edges.recover(p.g, p.context, previous, reserve, out, stop)
        diagnostics['seam_check'] = log
        faint = _weak(p.g, y0, ml.luma(out))
        abrupt = _seams(p.g, previous, out)
        danger |= abrupt | faint
    if surface is not None and faint.any() and not abrupt.any():
        out, count = surface._retract(p, previous, out, reserve, faint, stop)
        diagnostics['retracted'] = count
        if count:
            faint = _weak(p.g, y0, ml.luma(out))
            abrupt = _seams(p.g, previous, out)
    diagnostics['remaining_faint'] = int(faint.sum())
    diagnostics['remaining_seams'] = int(abrupt.sum())
    if faint.any() or abrupt.any():
        diagnostics['declined'] = 'fine_lines' if faint.any() else 'seams'
        return previous, diagnostics
    return out, diagnostics


def _soft_pairs(gray, earlier, current, front):
    """Both directions on each affected 4-neighbour edge, without row wrap."""
    height, width = gray.shape
    u = np.concatenate((front, front - 1, front, front - width))
    v = np.concatenate((front + 1, front, front + width, front))
    ok = (u >= 0) & (v < gray.size) & ((v - u == width) | (u % width + 1 < width))
    u, v = u[ok], v[ok]
    mono = gray.ravel()

    def gap(arr):
        return np.abs(arr[u].astype('i2') - arr[v]).max(1)

    bad = (gap(current) >= 12) & (np.abs(mono[u].astype('i2') - mono[v]) < 5)
    u, v = u[bad], v[bad]
    prior = gap(earlier)
    return u[prior < 6], v[prior < 6], prior[prior < 6]


def _limit_changes(g, earlier, image, held, fault, stop):
    """Propagate only along a newly unsupported edge. Never borrow RGB.

    Shrink each proposal along its own colour vector. On a contested edge the
    two offsets may reinforce or oppose each other. Share the remaining
    budget in the opposing case. Apply the smallest bound from all incident
    edges in one batch so neither reading direction has priority.
    """
    base = earlier.reshape(-1, 3)
    target = image.reshape(-1, 3)
    movable = ~held.ravel()
    out = image.copy()
    rgb = out.reshape(-1, 3)
    front = np.flatnonzero(fault)
    scale = np.ones(g.size, 'f')
    retained = ml.luma(earlier).ravel()
    same = retained == ml.luma(image).ravel()
    # The longest possible 8-bit flat ramp is 255/3 pixels. Verify the
    # actual rounded RGB after each wave, including exact Y projection.
    for wave in range(90):
        _poll(stop)
        u, v, gap = _soft_pairs(g, base, rgb, front)
        if not len(u):
            return out, wave
        a = np.concatenate((u, v))
        b = np.concatenate((v, u))
        budget = np.minimum(5.0, 8.0 - np.tile(gap, 2).astype('f'))[:, None]
        first = target[a].astype('f') - base[a]
        other = (target[b].astype('f') - base[b]) * scale[b, None]
        headroom = np.where(
            first * other >= 0,
            budget + np.abs(other),
            np.maximum(budget * 0.5, budget - np.abs(other)),
        )
        cap = np.min(headroom / np.maximum(np.abs(first), 0.01), axis=1)
        can = (cap < scale[a]) & movable[a]
        if not can.any():
            break
        np.minimum.at(scale, a[can], cap[can])
        front = np.unique(a[can])
        proposed = (
            np.rint(base[front] + (target[front].astype('f') - base[front]) * scale[front, None])
            .clip(0, 255)
            .astype('uint8')
        )
        fixed = same[front]
        if fixed.any():
            proposed[fixed] = pl.exact(proposed[fixed, None], retained[front[fixed], None])[:, 0]
        rgb[front] = proposed
    return out, wave + 1


def blend_edges(page, earlier, image, locked, stop=lambda: False):
    """Limit new steps only on plain paper where scan and prior agree."""
    _poll(stop)
    g = page.g
    fault = _seams(g, earlier, image)
    audit = dict(sites=int(fault.sum()), changed=0)
    if not fault.any():
        return image, audit
    held = locked | page.lock | (g <= 32)
    if not np.array_equal(image[held], earlier[held]):
        raise ValueError('Защита нарушена до проверки переходов')
    out = image
    same = ml.luma(image) == ml.luma(earlier)
    keep = held | same
    for _ in range(2):
        out, waves = _limit_changes(g, earlier, out, held, fault, stop)
        audit['waves'] = audit.get('waves', 0) + waves
        _poll(stop)
        if not np.array_equal(ml.luma(out), ml.luma(image)):
            # Protect exact-chroma changes even next to an exposure edit.
            # The RGB reference can keep their accepted hue at the old Y.
            reference = earlier.copy()
            reference[same] = out[same]
            out, audit['edges'] = press_edges.recover(g, page.context, reference, keep, out, stop)
            del reference
        fault = _seams(g, earlier, out)
        if not fault.any():
            break
    if not np.array_equal(out[held], earlier[held]):
        raise ValueError('Изменились защищённые поля при проверке переходов')
    audit.update(changed=int(np.any(out != image, axis=2).sum()), remaining=int(fault.sum()))
    if fault.any():
        raise ValueError('Не удалось сохранить плавный переход')
    return out, audit
