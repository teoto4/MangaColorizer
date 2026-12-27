"""Local background repair outside verified hair outlines. No model or cache."""

import cv2
import numpy as np
from . import skin_conflicts as sc


def _ramp(x, a, b):
    v = np.clip((x - a) / (b - a), 0.0, 1.0)
    return v * v * (3.0 - 2.0 * v)


def _rows(a, sigma):
    return cv2.GaussianBlur(a, (1, 0), sigma, borderType=cv2.BORDER_CONSTANT)


def _rays(g, rgb, prior, mat, safe, clear, inside, linked, unit, trace):
    """Rows run along the outline. Each row moves from the open wall towards hair."""
    h, w = g.shape
    scale = lambda n: max(1, int(round(n * unit)))
    limit = scale(41)
    pad, span = scale(6), max(9, scale(13))
    steps = limit + pad + span + 2
    radius = max(4, scale(6))
    core = (prior == 3) & (mat == 3) & inside
    # Use the first consensual hair, with a matching strong printed silhouette.
    x = np.argmax(core, axis=1)
    y = np.arange(h)[:, None]
    edge = x[:, None] + np.arange(-radius, 3)
    ix = edge.clip(0, w - 1)
    dark = g[y, ix].astype('f')
    # A print line may be locked, but it cannot originate in an inset or on
    # someone else's head. Keep only the contiguous part around the seed.
    reach = linked[y, ix] & (edge >= 0) & (edge < w)
    reach[:, : radius + 1] = np.logical_and.accumulate(reach[:, radius::-1], axis=1)[:, ::-1]
    reach[:, radius:] = np.logical_and.accumulate(reach[:, radius:], axis=1)
    dark[~reach] = np.inf
    slot = np.argmin(dark + 3 * np.abs(edge - x[:, None]), axis=1)
    ink = edge[np.arange(h), slot]
    ok = (core.sum(axis=1) >= 4) & (ink > span + pad + 6) & (dark[np.arange(h), slot] < 94)
    if np.count_nonzero(ok) < 6:
        return
    # Never skip an interior object. The first plain scan pixel must be near ink.
    first = ink[:, None] - np.arange(1, radius + 4)
    q = first.clip(0, w - 1)
    empty = safe[y, q] & np.logical_and.accumulate(linked[y, q] & (first >= 0), axis=1)
    ok &= empty.any(axis=1)
    origin = ink - 1 - np.argmax(empty, axis=1)
    pos = np.arange(steps, dtype=np.int32)
    xx = origin[:, None] - pos
    xs = xx.clip(0, w - 1)
    good = (xx >= 0) & safe[y, xs]
    # The parser extends its hair label past an original contour. A narrow
    # disagreement is useful as a locator, never as positive background proof.
    shell = mat[y, xs] == 3
    width = np.argmax(~shell, axis=1)
    ok &= (width >= max(3, scale(4))) & (width <= limit)
    d = width.clip(0, limit) + pad
    free = np.logical_and.accumulate(good, axis=1)
    tail = (pos >= d[:, None]) & (pos < d[:, None] + span)
    ok &= ((free & clear[y, xs]) | ~tail).all(axis=1)
    if np.count_nonzero(ok) < 6:
        return
    # Verify a smooth scan all the way to the donor, with a bounded gradient.
    path = pos < d[:, None] + span
    gg = g[y, xs].astype('f')
    length = d + span
    slope = (gg[np.arange(h), length - 1] - gg[:, 0]) / np.maximum(1, length - 1)
    delta = gg - gg[:, 0, None] - slope[:, None] * pos
    ok &= (np.max(np.where(path, np.abs(delta), 0), axis=1) < 8) & (np.abs(slope) < 0.9)
    if np.count_nonzero(ok) < 6:
        return
    # Work in residual RGB relative to the scan, retaining its fine tonal ramp.
    resid = rgb[y, xs].astype('f') - gg[..., None]
    end = resid[y, d[:, None] + np.arange(span)]
    third = span // 3
    far = end.mean(axis=1)
    trend = (end[:, -third:].mean(axis=1) - end[:, :third].mean(axis=1)) / (span - third)
    variation = np.arange(span, dtype='f') - (span - 1) * 0.5
    noise = end - far[:, None] - trend[:, None] * variation[None, :, None]
    ok &= (np.max(np.abs(noise), axis=(1, 2)) <= 4.0) & (np.max(np.abs(trend), axis=1) <= 1.25)
    if np.count_nonzero(ok) < 6:
        return
    # Dampen short extrapolations and smooth adjacent predictions, not the ink.
    okf = ok.astype('f')[:, None]
    sigma = max(1.6, 3 * unit)
    mass = np.maximum(0.001, _rows(okf, sigma))
    trend = _rows(trend * okf, sigma) / mass
    trend = np.clip(0.68 * trend, -0.55, 0.55)
    center = d[:, None] + (span - 1) * 0.5
    c0 = _rows((far - trend * center).astype('f') * okf, sigma) / mass
    target = c0[:, None] + trend[:, None] * pos.astype('f')[None, :, None]
    diff = target - resid
    # A true grey ramp (even nonlinear) and a linear colour ramp are not halos.
    probe = pos < np.maximum(3, width[:, None] * 0.65)
    near = np.sum(probe[..., None] * diff, axis=1) / np.maximum(1, probe.sum(axis=1))[:, None]
    tint = np.ptp(near, axis=1)
    anchor = np.mean(resid[:, :3], axis=1)
    linear = anchor[:, None] + (far - anchor)[:, None] * (
        pos[None, :, None] / np.maximum(center[:, None], 1)
    )
    bent = np.ptp(resid - linear, axis=2)
    bend = np.max(np.where(pos < d[:, None], bent, 0), axis=1)
    # A monotone sunset can bend sharply without producing a fringe.
    # Require a local reversal after compensating for the scan's own ramp.
    smooth3 = (resid[:, :-2] + resid[:, 1:-1] + resid[:, 2:]) / 3.0
    high = np.maximum(anchor, far)[:, None]
    low = np.minimum(anchor, far)[:, None]
    turn = np.maximum(smooth3 - high, low - smooth3).max(axis=2)
    reversal = np.max(np.where(pos[1:-1] < d[:, None], turn, 0.0), axis=1)
    confidence = ok * _ramp(tint, 11, 26) * _ramp(bend, 4.0, 12.0) * _ramp(reversal, 1.8, 4.2)
    support = _rows(confidence.astype('f')[:, None], sigma)
    stable = _ramp(mass, 0.5, 0.98) * _ramp(support, 0.18, 0.78)
    weight = 0.88 * stable * (ok[:, None]) * _ramp(pos[None, :] + 1, 0.0, scale(5))
    weight *= 1 - _ramp(pos[None, :], width[:, None] * 0.68, d[:, None] + 3)
    keep = (weight > 0.005) & safe[y, xs] & free
    rows, dist = np.where(keep)
    if trace is not None:
        trace.append(
            dict(
                ok=int(ok.sum()),
                strong=int((confidence > 0.5).sum()),
                support=int((stable > 0.5).sum()),
                n=int(len(rows)),
            )
        )
    if rows.size < 12:
        return
    return rows, xs[rows, dist], weight[rows, dist].astype('f'), diff[rows, dist].astype('f')


def _orient(a, i):
    if i == 0:
        return a
    if i == 1:
        return a[:, ::-1]
    return a.swapaxes(0, 1)


def _extend(scan, im, safe, clear, core, bg, accum, total, unit, strict, caption):
    """Continue colour only inside the same source-defined flat component."""
    factor = lambda n: max(1, int(round(n * unit)))

    def smooth(a):
        for size in (factor(21), factor(15), factor(8)):
            a = cv2.boxFilter(a, -1, (2 * size + 1, 2 * size + 1), borderType=cv2.BORDER_CONSTANT)
        return a

    if not np.any(total):
        return None
    wall = im.astype('f') - scan[..., None].astype('f')
    total = total.astype('f')
    area = cv2.distanceTransform(np.uint8(~core), cv2.DIST_L2, 5)
    valid = safe & (area < factor(51))
    n, parts = cv2.connectedComponents(valid.astype('uint8'), connectivity=4)
    hits = np.bincount(parts[total > 0.04], minlength=n)
    evidence = np.bincount(parts[clear], minlength=n)
    passed = (hits > factor(68)) & (evidence > factor(38))
    passed[0] = False
    allowed = np.flatnonzero(passed)
    if not len(allowed):
        return np.zeros_like(wall)
    ease = cv2.distanceTransform(safe.astype('uint8'), cv2.DIST_L2, 5)
    # Smoothed signed distance trims tiny protrusions of source noise.
    # Hard exclusion remains authoritative even if smoothing overestimates room.
    signed = ease - cv2.distanceTransform((~safe).astype('uint8'), cv2.DIST_L2, 5)
    lower = cv2.GaussianBlur(signed, (0, 0), 4.5 * unit)
    ease = np.minimum(ease, np.maximum(0.0, lower - 0.55 * unit))
    away = cv2.distanceTransform((~caption).astype('uint8'), cv2.DIST_L2, 5)
    surround = cv2.distanceTransform(np.uint8(bg != 3), cv2.DIST_L2, 5)
    rim = (1 - _ramp(surround, 1, factor(12))) * (1 - _ramp(area, factor(30), factor(49)))
    if strict:
        rim *= _ramp(surround, 0, factor(6)) * clear
    taper = _ramp(ease, 0, factor(7)) * rim * _ramp(away, 0, factor(30))
    h, w = scan.shape
    yy, xx = np.ogrid[:h, :w]
    frame = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy))
    taper *= _ramp(frame, 0, factor(16))
    diff = np.zeros_like(wall)
    for k in allowed:
        if not k:
            continue
        box = parts == k
        exposed = total * box
        mass = smooth(exposed)
        denom = smooth((box & (rim > 0.04)).astype('f'))
        shade = (
            smooth((accum + total[..., None] * wall) * box[..., None])
            / np.maximum(mass, 0.0001)[..., None]
        )
        # Never stretch a handful of rays to a complete head.
        alpha = (
            _ramp(mass, 0.010, 0.082) * _ramp(mass / np.maximum(0.05, denom), 0.025, 0.19) * taper
        )
        alpha *= box
        delta = shade - wall
        strength = _ramp(np.ptp(delta, axis=2), 3.0, 13.0)
        diff += np.clip(delta, -70, 70) * (0.98 * alpha * strength)[..., None]
    # Smooth corrections rather than the underlying drawing or wall grain.
    # Average along the contour, not across the silhouette.
    level = cv2.GaussianBlur(area, (0, 0), 5.0 * unit)
    gx = cv2.Sobel(level, -1, 1, 0) / 8
    gy = cv2.Sobel(level, -1, 0, 1) / 8
    length = np.maximum(0.2, np.hypot(gx, gy))
    nx, ny = gy / length, -gx / length
    soft = cv2.GaussianBlur(diff, (0, 0), 2.6 * unit)
    gentle = 0.30 * soft
    gx0 = xx.astype('f')
    gy0 = yy.astype('f')
    for off, mass in ((4, 0.23), (8, 0.12)):
        for sign in (-1, 1):
            gentle += mass * cv2.remap(
                soft,
                (gx0 + sign * factor(off) * nx).astype('f'),
                (gy0 + sign * factor(off) * ny).astype('f'),
                cv2.INTER_LINEAR,
            )

    # Bound correction by remaining distance from every forbidden pixel.
    bound = np.maximum(ease - 0.35, 0)
    if strict:
        bound = np.minimum(bound, surround)
    residual = gentle * np.minimum(1.0, taper * 7.0)[..., None]
    chroma = residual - residual.mean(axis=2, keepdims=True)
    rise = np.maximum(1.0, np.sqrt((chroma * chroma).sum(axis=2)))
    gain = np.minimum(1.0, bound * 4.2 / rise)
    gain = np.minimum(gain, bound * 6.8 / np.maximum(1.0, np.max(np.abs(residual), axis=2)))
    return _limit(residual * (gain * passed[parts])[..., None])


def _limit(delta, colour=2.75, intensity=5.5):
    """Damp abrupt changes of amplitude without extending past the mask."""
    # The envelope grows by at most one unit per horizontal or vertical step.
    # A small blur alone leaves abrupt gaps next to ink and claims.
    amplitude = np.linalg.norm(delta, axis=2) / intensity
    chroma = delta - delta.mean(axis=2, keepdims=True)
    amplitude = np.maximum(amplitude, np.linalg.norm(chroma, axis=2) / colour)
    ceiling = amplitude.astype('f')
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for _ in range(min(18, int(ceiling.max()))):
        ceiling = np.minimum(ceiling, cv2.erode(ceiling, kernel) + 1.0)
    return delta * (ceiling / np.maximum(amplitude, 1e-5))[..., None]


def _new_steps(g, before, proposal, touched):
    """Reject new flat-paper colour edges in the affected Sobel stencils."""

    def grad(v):
        return cv2.magnitude(cv2.Sobel(v, cv2.CV_32F, 1, 0), cv2.Sobel(v, cv2.CV_32F, 0, 1))

    def chroma(img):
        field = cv2.cvtColor(img.astype('f') / 255, cv2.COLOR_RGB2LAB)
        return cv2.magnitude(grad(field[:, :, 1]), grad(field[:, :, 2])) / 8.0

    kernel = np.ones((3, 3), np.uint8)
    region = (cv2.dilate(np.uint8(touched), kernel) > 0) & (cv2.dilate(grad(g), kernel) < 36.0)
    if not region.any():
        return False
    old = chroma(before)[region]
    new = chroma(proposal)[region]
    return bool(np.any(((old <= 5.0) & (new > 5.0)) | ((old <= 15.0) & (new > 15.0))))


def inspect(page, image, text, stop=lambda: False, *, strict=True, trace=False):
    """Return a separate proposal for the caller's full edge and page validation."""
    g = page.g
    if (
        image.shape != g.shape + (3,)
        or image.dtype != np.uint8
        or text.shape != g.shape
        or text.dtype != np.bool_
    ):
        raise ValueError('Несовместимый размер карты фона')
    h, w = g.shape
    unit = np.clip(min(h, w) / 1280, 0.68, 1.8)
    pad = max(5, int(round(9 * unit)))
    denied = cv2.dilate(np.uint8(text), np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)) > 0
    panels = page.layout.get('panels', [])
    frames = {q['id']: q['rect'] for q in panels}
    if len(frames) != len(panels):
        raise ValueError('У панелей повторяются идентификаторы')

    def key(q):
        x, y, r, b = q['rect']
        return -(r - x) * (b - y)

    order = {q['id']: i + 1 for i, q in enumerate(sorted(panels, key=key))}
    labels = sc._panels(g.shape, panels, (w, h))
    labels[sc._boundaries(labels)] = 0
    out = image.copy()
    records = []
    if page.strength is None:
        return out, dict(changed=0, status='no-strength')
    if any(
        v.shape != g.shape
        for v in (page.prior, page.mat, page.owners, page.claims, page.lock, page.strength)
    ):
        raise ValueError('Размер масок портрета не совпадает с исходником')
    for index, actor in enumerate(page.portraits, 1):
        if stop():
            raise InterruptedError('Остановлена проверка фона у края волос')
        if (
            actor.get('overlay')
            or not 0.66 <= actor.get('head_score', 0) <= 1.0
            or actor.get('frame') not in frames
        ):
            continue
        x, y, r, b = map(int, actor['head'])
        dx, dy = r - x, b - y
        if min(dx, dy) < 76 * unit or max(dx, dy) > min(h, w) * 0.72:
            continue
        fx, fy, fr, fb = frames[actor['frame']]
        margin = int(round(77 * unit))
        x0, y0 = max(0, fx + 3, x - margin), max(0, fy + 3, y - margin)
        x1, y1 = min(w, fr - 3, r + margin), min(h, fb - 3, b - round(dy * 0.22))
        if min(x1 - x0, y1 - y0) < 54 * unit:
            continue
        roi = np.s_[y0:y1, x0:x1]
        scan = g[roi]
        yy, xx = np.ogrid[y0:y1, x0:x1]
        inside = (xx >= x - 0.08 * dx) & (xx < r + 0.08 * dx) & (yy >= y - 0.08 * dy)
        # A foreign silhouette and a smaller inset can neither nominate nor
        # receive a correction, even when enclosed by the head rectangle.
        inside_panel = labels[roi] == order[actor['frame']]
        linked = inside_panel & ((page.owners[roi] == 0) | (page.owners[roi] == index))
        a, bg = page.prior[roi], page.mat[roi]
        # A reserved lock of confirmed hair may serve as an anchor for its
        # own head. It is still excluded below from every possible edit.
        own = (page.owners[roi] == index) & (page.claims[roi] == index) & (a == 3) & (bg == 3)
        linked &= ~denied[roi] & ((page.claims[roi] == 0) | own)
        linked &= ((a == 0) | (a == 3)) & ((bg == 0) | (bg == 3))
        inside &= linked
        core = (a == 3) & (bg == 3) & inside
        if core.sum() < 0.035 * dx * dy:
            continue
        kernel = np.ones((3, 3), np.uint8)
        spread = cv2.dilate(scan, kernel) - cv2.erode(scan, kernel)
        # Exclude original ink, even thin low-contrast lines. No text-adjacent
        # tint, manually assigned material, candidate claim or confident hair.
        same = (page.owners[roi] == 0) | ((page.owners[roi] == index) & (bg == 3))
        safe = (
            same
            & inside_panel
            & (a == 0)
            & ((bg == 0) | (bg == 3))
            & (page.claims[roi] == 0)
            & (page.strength[roi] == 0)
            & ~page.lock[roi]
            & ~denied[roi]
            & (spread < 11)
            & (scan >= 92)
            & (scan < 250)
        )
        clear = safe & (bg == 0) & (page.owners[roi] == 0)
        accum = np.zeros(scan.shape + (3,), np.float32)
        total = np.zeros(scan.shape, np.float32)
        data = []
        for side in range(3):
            layers = [
                _orient(v, side) for v in (scan, image[roi], a, bg, safe, clear, inside, linked)
            ]
            z = _rays(*layers, unit, data if trace else None)
            if z is None:
                continue
            u, v, weight, delta = z
            _orient(accum, side)[u, v] += weight[:, None] * delta
            _orient(total, side)[u, v] += weight
        diff = _extend(
            scan, image[roi], safe, clear, core, bg, accum, total, unit, strict, denied[roi]
        )
        use = (np.max(np.abs(diff), axis=2) > 0.5) if diff is not None else (total > 0)
        if not use.any():
            if trace:
                records.append(dict(id=actor['id'], trace=data))
            continue
        shift = diff[use]
        target = image[roi][use] + shift
        proposed = out[roi].copy()
        proposed[use] = np.rint(target.clip(0.0, 255.0)).astype(np.uint8)
        if _new_steps(scan, out[roi], proposed, use):
            records.append(dict(id=actor['id'], status='new-step'))
            continue
        out[roi][use] = proposed[use]
        stats = dict(
            id=actor['id'],
            visited=int(use.sum()),
            uncertain=int((use & (bg == 3)).sum()),
            owned=int((use & (page.owners[roi] > 0)).sum()),
        )
        if trace:
            stats['trace'] = data
        records.append(stats)
    return out, dict(
        changed=int(np.count_nonzero(np.any(image != out, axis=2))),
        portraits=records,
        strict=strict,
    )
