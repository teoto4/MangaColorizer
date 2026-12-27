"""Paired, same-pixel chroma cross-check for the end of the print proof.

No files, learned state, templates, new colours or unverified coordinates.
Only the pixel's own earlier Context chroma can be partially restored.  The
aligned draft can veto a change, but its RGB never enters the output.
"""

from collections import defaultdict
from types import SimpleNamespace
import cv2
import numpy as np

from . import iris_regions, moss_light as ml, press_finish as pf, press_pigment
from . import surface_tint

VERSION = 'press-eye-guarded-1'


def _poll(stop):
    if stop():
        raise InterruptedError('Проверка цвета глаз остановлена')


def _lab(rgb):
    return cv2.cvtColor(rgb.astype('f') / 255, cv2.COLOR_RGB2LAB)[:, :, 1:]


def _length(a):
    return np.linalg.norm(a, axis=-1)


def _unit(a):
    return a / max(float(_length(a)), 0.001)


def _ramp(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0, 1)


def _grow(field, seeds, count):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(field))
    hist = np.bincount(labels[seeds], minlength=n)
    valid = (hist >= count) & (stats[:, 4] >= count)
    valid[0] = False
    return valid[labels]


def _overlap(a, b):
    return all(max(i.start, j.start) < min(i.stop, j.stop) for i, j in zip(a, b))


def _boxes(site, shape):
    """The detector supplies two 24x24 grids with different native footprints."""
    x, y = site['x'], site['y']
    l, t, r, b = site['rect']
    h, w = shape
    boxes = []
    for side in iris_regions.ip.ZOOM:
        i, j, u, v = iris_regions.ip.detail_box(x, y, side, r - l, b - t)
        boxes.append((i + l, j + t, u + l, v + t))
    left, top, right, bottom = boxes[-1]
    roi = (slice(max(0, top), min(h, bottom)), slice(max(0, left), min(w, right)))
    return roi, boxes


def _window(site, fields, shape):
    box, boxes = _boxes(site, shape)
    y, x = box
    height, width = y.stop - y.start, x.stop - x.start
    s = min(width, height)
    if s < 42 or s > 512 or max(width, height) > 1.08 * s:
        return
    if tuple(boxes[-1]) != (x.start, y.start, x.stop, y.stop):
        return
    if (
        np.shape(fields) != (3, iris_regions.ip.SIZE, iris_regions.ip.SIZE)
        or not np.isfinite(fields).all()
    ):
        return
    yy, xx = np.indices((height, width), dtype='f')
    maps = []
    for f, (l, t, r, b) in zip(fields, (boxes[0], boxes[1], boxes[1])):
        u = (xx + x.start + 0.5 - l) * (f.shape[1] / (r - l)) - 0.5
        v = (yy + y.start + 0.5 - t) * (f.shape[0] / (b - t)) - 0.5
        maps.append(cv2.remap(f.astype('f'), u, v, cv2.INTER_CUBIC))
    return box, yy, xx, maps


def _eye(page, image, site, maps, lock, axis, draft):
    """Locate a pupil on ink, then require a local skin sample and earlier white."""
    info = dict(peak=round(float(site['peak']), 3), mask=0)
    registration = _window(site, maps, page.g.shape)
    if registration is None:
        return None, dict(info, reason='window')
    box, yy, xx, (a, b, lid) = registration
    info['box'] = [box[1].start, box[0].start, box[1].stop, box[0].stop]
    g = page.g[box]
    size = min(g.shape)
    radial = np.hypot((xx + 0.5) / g.shape[1] - 0.5, (yy + 0.5) / g.shape[0] - 0.5)
    heat, common = (a + b) * 0.5, np.minimum(a, b)
    peak = float(np.max(heat[radial < 0.16]))
    middle = (radial < 0.17) & (lid > 0.4)
    if not middle.any() or float(common[middle].max()) < 0.40:
        return None, dict(info, reason='two_maps')
    field = (heat > max(0.18, 0.46 * peak)) & (common > 0.10) & (lid > 0.30) & (radial < 0.27)
    core = _grow(field, middle & (common > 0.30), max(4, 0.0009 * g.size))
    n = int(core.sum())
    info.update(core=n, ink=int((core & (g < 145)).sum()))
    if n < max(30, 0.008 * g.size) or n > 0.14 * g.size or info['ink'] < max(10, 0.18 * n):
        return None, dict(info, reason='scan_core')
    # The origin follows the measured pupil, not the centre of an assumed face.
    cx, cy = np.average(xx[core], weights=heat[core]), np.average(yy[core], weights=heat[core])
    dx, dy = axis
    u, v = (xx - cx) * dx + (yy - cy) * dy, (yy - cy) * dx - (xx - cx) * dy
    rgb, prev, early = image[box], page.context[box], page.precise[box]
    now, ref, first = map(_lab, (rgb, prev, early))
    tint, cref, cfirst = map(_length, (now, ref, first))
    y = ml.luma(rgb)
    white = (
        (lid > 0.14)
        & (g >= 240)
        & (np.maximum(cref, cfirst) < 6)
        & (ml.luma(prev) > 195)
        & (ml.luma(early) > 195)
    )
    info['paper'] = int(white.sum())
    if white.sum() < max(38, 0.016 * g.size):
        return None, dict(info, reason='no_white')
    observed = (
        (lid < 0.15)
        & (g > 220)
        & (y > 150)
        & (y < 244)
        & (cref > 8)
        & (page.mat[box] == 1)
        & (page.prior[box] == 1)
    )
    if observed.sum() < max(60, g.size * 0.06):
        return None, dict(info, reason='no_surround')
    skin = np.median(now[observed], axis=0)
    if _length(skin) < 10:
        return None, dict(info, reason='low_contrast')
    # Leave printed strokes, antialiasing and the highest bright points alone.
    ink = cv2.distanceTransform(np.uint8(g >= 188), cv2.DIST_L2, 5)
    # A thin missing stroke can connect a glint to the rest of the eye.
    # Reject small isolated paper islands after closing short ink gaps.
    paper = cv2.morphologyEx(
        np.uint8(g >= 230), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    _, labels, areas, _ = cv2.connectedComponentsWithStats(paper)
    broad = (labels != 0) & (areas[labels, 4] > 0.05 * g.size)
    safe = (g == 255) & broad & (ink > 1.3) & (y > 148) & (y < 246) & ~lock[box]
    # Require the local upper ink of the eye and fade before the window edge.
    w = max(1, round(0.026 * size))
    bars = cv2.dilate(np.uint8(g < 126), np.ones((1, 2 * w + 1), 'uint8')) > 0
    above = yy - np.maximum.accumulate(np.where(bars, yy, -size), axis=0)
    below = np.minimum.accumulate(np.where(bars, yy, 2 * size)[::-1], axis=0)[::-1] - yy
    safe &= above < 0.58 * size
    edge = np.minimum(np.minimum(xx, g.shape[1] - 1 - xx), np.minimum(yy, g.shape[0] - 1 - yy))
    taper = (
        _ramp(edge, 2, max(4, 0.06 * size))
        * _ramp(ink, 1.3, 2.2)
        * _ramp(y, 148, 181)
        * (1.0 - _ramp(y, 237, 246))
    )
    evidence = None
    if draft is not None:
        proposed = draft[box]
        d = _lab(proposed)
        yd = ml.luma(proposed)
        strong = (lid > 0.32) & (radial < 0.30) & (yd > 32) & (yd < 190) & (_length(d) > 6)
        if strong.sum() >= max(18, 0.008 * g.size):
            evidence = np.median(d[strong], axis=0)
    return SimpleNamespace(
        box=box,
        g=g,
        size=size,
        core=core,
        heat=heat,
        lid=lid,
        u=u,
        v=v,
        rgb=rgb,
        prev=prev,
        now=now,
        ref=ref,
        first=first,
        tint=tint,
        cref=cref,
        cfirst=cfirst,
        y=y,
        white=white,
        skin=skin,
        safe=safe,
        taper=taper,
        below=below,
        draft=evidence,
        paper=(ml.luma(prev) > 195) & (ml.luma(early) > 195),
    ), info


def _rim(e):
    """Find a printed lower iris lobe with independent colour in both early layers."""
    # The upper iris often contains a white cut-out. Never fill it.
    spot = (
        (e.v > 0)
        & (e.v < 0.39 * e.size)
        & (np.abs(e.u) < 0.24 * e.size)
        & (e.below < 0.27 * e.size)
        & (e.lid > 0.19)
        & (e.g >= 240)
        & (e.cref > 7)
        & (e.cfirst > 8)
    )
    # No hue list.  The earlier chroma must be distinct from nearby skin.
    spot &= (e.ref @ _unit(e.skin)) < 0.57 * e.cref
    same = np.sum(e.ref * e.first, axis=2) > 0.71 * e.cref * e.cfirst
    seeds = spot & same & (e.lid > 0.33)
    rim = _grow(spot & same, seeds, max(10, 0.0015 * e.g.size))
    if rim.sum() < max(35, 0.005 * e.g.size):
        return None, int(rim.sum())
    colour = np.median(e.ref[rim], axis=0)
    aligned = (e.ref @ _unit(colour)) > 0.83 * e.cref
    if _length(colour) < 11 or aligned[rim].mean() < 0.76:
        return None, int(rim.sum())
    return rim & aligned, int(rim.sum())


def _iris(eyes, info, page):
    """An asymmetric loss must already be present in raw MOSS, before any reviews."""
    lobes = [_rim(e) for e in eyes]
    info.update(iris=[n for _, n in lobes])
    if any(m is None for m, n in lobes):
        return 'no_paired_rim', None
    masks = [m for m, n in lobes]

    def measure(name):
        return np.stack([np.median(getattr(e, name)[m], axis=0) for e, m in zip(eyes, masks)])

    early, ref, now = map(measure, ('first', 'ref', 'now'))
    gap = float(_length(now[0] - now[1]))
    residual = _length(now - ref)
    info.update(
        iris_gap=round(gap, 3),
        before_gap=round(float(_length(ref[0] - ref[1])), 3),
        precise_gap=round(float(_length(early[0] - early[1])), 3),
    )
    if gap < 12 or min(residual) > 5 or max(residual) < 11:
        return 'no_one_sided_loss', None
    # A true split, a disagreement already present before MOSS, or a changing
    # light is not a request to match the eyes.  These checks can only veto.
    for signals in (early, ref):
        if (
            _length(signals[0] - signals[1]) > 7
            or np.dot(_unit(signals[0]), _unit(signals[1])) < 0.90
        ):
            return 'different_earlier_colours', None
    if page.unaltered is None or any(e.draft is None for e in eyes):
        return 'no_draft_agreement', None
    a, b = (e.draft for e in eyes)
    info['draft_gap'] = round(float(_length(a - b)), 3)
    if np.dot(_unit(a), _unit(b)) < 0.91 or _length(a - b) > 9:
        return 'different_draft_colours', None
    idx = int(np.argmax(residual))
    e = eyes[idx]
    # A second strong hue is never overridden even when the earlier pair agreed.
    if _length(now[idx]) > 0.64 * _length(ref[idx]) or (
        _length(now[idx]) > 6 and np.dot(_unit(now[idx]), _unit(e.skin)) < 0.80
    ):
        return 'another_pigment', None
    m = masks[idx]
    first = _lab(page.unaltered[e.box])
    raw = np.median(first[m], axis=0)
    other = np.median(_lab(page.unaltered[eyes[1 - idx].box])[masks[1 - idx]], axis=0)
    info['moss_gap'] = round(float(_length(raw - other)), 3)
    if _length(other - ref[1 - idx]) > 6 or _length(raw - other) < 10:
        return 'unconfirmed_loss', None
    if _length(raw - now[idx]) > 6 or _length(raw - ref[idx]) < 10:
        return 'later_change', None
    if (m & e.safe).sum() < max(24, 0.45 * m.sum()):
        return 'protected_rim', None
    delta = _length(e.ref - e.now)
    weight = (
        e.taper
        * _ramp(e.lid, 0.19, 0.37)
        * _ramp(e.cref, 7, 14)
        * _ramp(delta, 5, 13)
        * _ramp(_length(first - e.ref), 6, 12)
    )
    use = m & e.safe & (e.tint < 0.93 * e.cref) & (_length(e.now - first) < 8)
    return 'proposed', (idx, weight * use, masks, now)


def _flank(e):
    """Project the printed iris onto the measured eye axis, including open glints.

    The heat maps often cover only the pupil.  A detached lower arc can be
    much wider.  Include every ink component anchored on that core and any
    arc touching distinct pigment below it.  The entire intervening band
    stays protected, even if a white hole is open in the original scan.
    """
    s = e.size
    n, labels, stat, _ = cv2.connectedComponentsWithStats(np.uint8(e.g < 165))
    ink = np.bincount(labels[e.core], minlength=n)
    centre = ink >= max(6, 0.025 * e.core.sum())
    centre[0] = False
    if not centre.any():
        return np.full_like(e.u, -1.0)
    # This additional colour is only a veto. It can never seed a transfer.
    lower = (
        (e.v > 0)
        & (e.v < 0.35 * s)
        & (np.abs(e.u) < 0.31 * s)
        & (e.lid > 0.07)
        & (e.g > 210)
        & (e.cref > 5)
        & (e.ref @ _unit(e.skin) < 0.5 * e.cref)
    )
    radius = max(2, round(0.04 * s))
    nearby = (
        cv2.dilate(
            np.uint8(lower),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)),
        )
        > 0
    )
    anchors = np.bincount(labels[nearby], minlength=n)
    arc = (anchors >= np.maximum(5, 0.04 * stat[:, 4])) & (stat[:, 4] > 0.002 * e.g.size)
    arc[0] = False
    protected = (centre | arc)[labels] | lower
    half = max(0.11 * s, np.percentile(np.abs(e.u[e.core]), 95) + 0.039 * s)
    outside = np.maximum(e.u - np.max(e.u[protected]), np.min(e.u[protected]) - e.u)
    return np.minimum(np.abs(e.u) - half, outside - max(1.0, s * 0.016))


def _sclera(e):
    """Only exterior flanks with neutral paper on *both* earlier layers."""
    # Exclude a wide vertical band containing the pupil and upper catchlights.
    side = _flank(e)
    # A weaker neighbouring print sample cannot seed a correction. Give it
    # only a tapered vote when the central neutral patch is independently proven.
    neutral = np.maximum(e.cref, 0.8 * e.cfirst)
    field = (
        e.paper
        & e.safe
        & (side > 0)
        & (e.heat < 0.08)
        & (e.lid > 0.10)
        & (neutral < 8)
        & (e.v > -0.30 * e.size)
        & (e.v < 0.32 * e.size)
    )
    similarity = (e.now @ _unit(e.skin)) / np.maximum(e.tint, 1.0)
    cast = field & (similarity > 0.77) & (e.tint > 7)
    seeds = (
        cast
        & e.white
        & (e.lid > max(0.21, 0.35 * e.lid.max()))
        & (e.tint > 11)
        & (similarity > 0.86)
    )
    support = _grow(cast, seeds, max(11, 0.0018 * e.g.size))
    n = int(support.sum())
    if n < max(24, 0.004 * e.g.size):
        return None, n
    # Attenuate only the measured excess. Keep local light and tint.
    weight = (
        _ramp(side, 0, 0.034 * e.size)
        * _ramp(e.lid, 0.10, 0.235)
        * _ramp(similarity, 0.77, 0.92)
        * _ramp(e.tint - e.cref, 4, 12)
        * (1 - _ramp(neutral, 4, 8))
        * (1 - _ramp(e.heat, 0.025, 0.08))
    )
    smooth = cv2.GaussianBlur(np.float32(weight * support), (0, 0), 1.18)
    vertical = 1 - _ramp(np.abs(e.v) / e.size, 0.23, 0.30)
    strength = 0.86 * np.minimum(1.0, 0.45 * weight + 0.65 * smooth) * e.taper * vertical
    return strength * support, n


def _paint(e, value, base, stop):
    """Project to original integer Y. Fade only proposed pixels at unsupported seams."""
    use = value > 0.005
    if not use.any():
        return e.rgb
    source = e.prev.astype('f') - ml.luma(e.prev)[:, :, None]
    target = e.rgb.astype('f') - e.y[:, :, None]
    shift = (source - target) * value[:, :, None]
    weight = np.ones(e.y.shape, 'f')
    for loop in range(24):
        _poll(stop)
        result = e.rgb.copy()
        surface_tint.transport(result, e.y, use, shift[use] * weight[use, None])
        # Include the 1.5 print, to cover interactions with exposure edges.
        fault = press_pigment._seams(e.g, e.rgb, result) | press_pigment._seams(
            e.g, base[e.box], result
        )
        if not fault.any():
            if not np.array_equal(ml.luma(result), e.y) or not np.array_equal(
                result[~use], e.rgb[~use]
            ):
                raise ValueError('Нарушена защита цвета глаз')
            return result
        # Do not change adjacent pixels to make a new transition acceptable.
        movable = use & fault
        if not movable.any():
            break
        # Reduce the most displaced endpoint of each contested edge.
        delta = np.max(np.abs(result.astype('i2') - e.rgb), axis=2)
        maximum = cv2.dilate(
            np.float32(delta * movable), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        )
        shrink = movable & (delta >= maximum)
        weight[shrink] *= 0.77
    return e.rgb


def _check(page, image, rows, reserved, base, draft, stop, record):
    a, b = [v for v, m in rows]
    dx, dy = b['x'] - a['x'], b['y'] - a['y']
    if (
        a['rect'] != b['rect']
        or not 34 < dx < 92
        or abs(dy) > 0.50 * dx
        or a['x'] < 32
        or b['x'] > 168
        or not 38 < min(a['y'], b['y'])
        or max(a['y'], b['y']) > 134
    ):
        return 'geometry', []
    if min(a['peak'], b['peak']) < 0.30 or max(a['peak'], b['peak']) < 0.35:
        return 'uncertain_centres', []
    axis = _unit(np.float32([dx, dy]))
    observed = [_eye(page, image, s, m, reserved, axis, draft) for s, m in rows]
    record['sides'] = [q for _, q in observed]
    eyes = [e for e, q in observed]
    if any(e is None for e in eyes):
        return next(q['reason'] for e, q in observed if e is None), []
    left, right = eyes
    if not 0.40 < left.core.sum() / right.core.sum() < 2.50:
        return 'scale', []
    exposure = [float(np.median(e.y[e.white])) for e in eyes]
    if min(exposure) < 177 or abs(exposure[0] - exposure[1]) > 41:
        return 'unequal_exposure', []
    if np.dot(_unit(left.skin), _unit(right.skin)) < 0.87:
        return 'different_light', []
    iris, proposal = _iris(eyes, record, page)
    record['iris_check'] = iris
    if proposal is not None:
        idx, weight, masks, measured = proposal
        e = eyes[idx]
        record['sides'][idx]['mask'] = record['mask'] = int((weight > 0.005).sum())
        result = _paint(e, weight, base, stop)
        current = np.median(_lab(result)[masks[idx]], axis=0)
        gap = float(_length(current - measured[1 - idx]))
        count = int(np.any(result != e.rgb, axis=2).sum())
        if count < 24 or gap > 0.74 * record['iris_gap']:
            return 'insufficient_iris_gain', []
        record['after_gap'] = round(gap, 3)
        return 'iris_loss', [(e.box, result, count)]
    # A rejected iris remains isolated from a bilateral cast check.
    checks = [_sclera(e) for e in eyes]
    record['sclera'] = [n for w, n in checks]
    for i, (weight, n) in enumerate(checks):
        nm = int((weight > 0.005).sum()) if weight is not None else 0
        record['sides'][i]['mask'] = nm
        record['mask'] += nm
    if any(w is None for w, n in checks):
        return 'no_bilateral_cast', []
    patches = []
    effects = []
    for e, (weight, n) in zip(eyes, checks):
        result = _paint(e, weight, base, stop)
        change = np.any(result != e.rgb, axis=2)
        count = int(change.sum())
        if count < max(18, 0.4 * n):
            return 'insufficient_cast_area', []
        diff = _length(e.now - e.ref)[change]
        residual = _length(_lab(result) - e.ref)[change]
        if np.mean(residual) > 0.83 * np.mean(diff):
            return 'insufficient_cast_gain', []
        effects.append([round(float(np.mean(z)), 3) for z in (diff, residual)])
        patches.append((e.box, result, count))
    record['residuals'] = effects
    return 'paired_skin_cast', patches


def refine(page, image, pairs, reserved, base, draft, stop=lambda: False):
    """After proof exposure and seam resolution, before optional caption release.

    Pass the actual pre-exposure reservation union all earlier local repairs.
    Image and 1.5 base must share the source grid. Missing evidence abstains.
    """
    _poll(stop)
    g = page.g
    if (
        image.shape != (*g.shape, 3)
        or base.shape != image.shape
        or image.dtype != np.uint8
        or base.dtype != np.uint8
        or reserved.shape != g.shape
        or reserved.dtype != np.bool_
    ):
        raise ValueError('Несовместимые данные проверки глаз')
    log = dict(version=VERSION, status='unchanged', changed=0, mask=0, events=[])
    if not pairs:
        log['reason'] = 'no_sites'
        return image, log
    grouped = defaultdict(list)
    windows = []
    for site, fields in pairs:
        _poll(stop)
        grouped[site['id']].append((site, fields))
        windows.append((site['id'], _boxes(site, g.shape)[0]))
    lock = reserved | pf.text_mask(page) | page.lock | (g <= 32)
    faces = {f['id']: f for f in page.portraits}
    lighting = {v['panel']: v['light'] for v in page.reports.get('light', {}).get('rows', [])}
    if draft is not None and draft.shape != image.shape:
        draft = cv2.resize(draft, g.shape[::-1], interpolation=cv2.INTER_CUBIC)
    out = image
    for key in sorted(grouped):
        _poll(stop)
        rows = sorted(grouped[key], key=lambda v: v[0]['x'])
        face = faces.get(key)
        rec = dict(id=key, mask=0, changed=0)
        log['events'].append(rec)
        if face is None or any(
            s['rect'] != iris_regions.ip.face_box(face['face'], *g.shape[::-1]) for s, _ in rows
        ):
            rec['reason'] = 'unregistered'
            continue
        if len(rows) != 2:
            rec['reason'] = 'incomplete'
            continue
        rec['light'] = lighting.get(face.get('frame'), 'unknown')
        if rec['light'] == 'night':
            rec['reason'] = 'night'
            continue
        one, two = (_boxes(site, g.shape)[0] for site, fields in rows)
        # Native detail windows can overlap on a close perspective. No patch may
        # collide with another owner; the same owner's empty edges are harmless.
        if any(
            owner != key and (_overlap(one, box) or _overlap(two, box)) for owner, box in windows
        ):
            rec['reason'] = 'overlap'
            continue
        reason, patches = _check(page, image, rows, lock, base, draft, stop, rec)
        rec['reason'] = reason
        log['mask'] += rec['mask']
        if not patches:
            continue
        if len(patches) == 2 and _overlap(one, two):
            shared = tuple(
                slice(max(i.start, j.start), min(i.stop, j.stop)) for i, j in zip(one, two)
            )
            hits = []
            for box, patch, _ in patches:
                part = tuple(
                    slice(i.start - j.start, i.stop - j.start) for i, j in zip(shared, box)
                )
                hits.append(np.any(patch[part] != image[shared], axis=2))
            if np.any(hits[0] & hits[1]):
                rec['reason'] = 'intersecting_masks'
                continue
        if out is image:
            out = image.copy()
        for box, patch, count in patches:
            hit = np.any(patch != image[box], axis=2)
            if (
                np.any(hit & lock[box])
                or not np.array_equal(out[box][hit], image[box][hit])
                or not np.array_equal(ml.luma(patch), ml.luma(image[box]))
            ):
                raise ValueError('Пересечение масок или изменение яркости')
            out[box][hit] = patch[hit]
            rec['changed'] += count
        log['changed'] += rec['changed']
    if out is not image:
        _poll(stop)
        if press_pigment._seams(g, base, out).any() or press_pigment._seams(g, image, out).any():
            for row in log['events']:
                if row['changed']:
                    row.update(proposed=row['changed'], changed=0, reason='seams')
            return image, dict(log, status='declined', reason='seams', changed=0)
        log['status'] = 'hypothesis'
    return out, log
