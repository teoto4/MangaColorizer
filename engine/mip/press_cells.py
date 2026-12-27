"""Audit material votes inside contours of the original scan, in source coordinates."""

from dataclasses import dataclass
import cv2
import numpy as np
from . import moss_light as ml, skin_conflicts as sc, surface_tint

VERSION = 'press-cells-1'


def _poll(stop):
    if stop():
        raise InterruptedError('Сверка контуров остановлена')


def _bias(c):
    return c[..., 0].astype('i2') - c[..., 2]


def _ellipse(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _edge(g, scale):
    # A thin printed curve is coherent on two scales. Dots of a halftone
    # are prominent on a single scale, so they cannot cut a surface alone.
    blur = cv2.GaussianBlur(g, (0, 0), min(1.4, scale))
    r = max(2, round(4 * scale))
    valley = cv2.subtract(cv2.blur(blur, (2 * r + 1, 2 * r + 1)), blur)
    ink = cv2.subtract(cv2.blur(g, (7, 7)), g)
    stroke = np.uint8((g < 89) | ((g < 188) & (valley >= 13) & (ink > 12)))
    adjacent = cv2.boxFilter(stroke, -1, (3, 3), normalize=False)
    return stroke * np.uint8((adjacent > 1) | (g <= 32))


def _faces(p):
    block = np.zeros_like(p.g, bool)
    h, w = p.g.shape
    for face in p.portraits:
        x, y, r, b = map(int, face['face'])
        block[max(0, y) : min(h, b), max(0, x) : min(w, r)] = True
    return block


def _frame(p):
    frame = sc._panels(p.g.shape, p.layout['panels'], p.g.shape[::-1])
    keys = sorted(
        p.layout['panels'],
        key=lambda t: -(t['rect'][2] - t['rect'][0]) * (t['rect'][3] - t['rect'][1]),
    )
    light = p.reports.get('light') or {}
    sources = {
        x['panel']: x.get('light', '')
        for x in light.get('rows', [])
        if x.get('reason') != 'conflict'
        and x.get('parent') != 'night'
        and (x.get('raw') or {}).get('light') != 'night'
    }
    day = np.array(
        [False]
        + [
            sources.get(item['id']) in ('unknown', 'daylight', 'interior', 'indoor')
            for item in keys
        ]
    )
    return frame, ~day[frame] | sc._boundaries(frame)


@dataclass
class Region:
    box: tuple
    pixels: np.ndarray
    meta: dict


def _fraction(a):
    return round(float(np.mean(a)), 4)


def _witness(owners, mask):
    q = np.bincount(owners[mask].astype('i4'))
    if len(q) < 2 or np.count_nonzero(q[1:]) != 1:
        return 0, 0.0
    who = int(q[1:].argmax() + 1)
    return who, round(float(q[who] / q.sum()), 4)


def _candidates(p, img, field, frame, blocked, mode, scale, stop, edge):
    g = p.g
    skin = mode == 'cool'
    line = cv2.morphologyEx(
        edge, cv2.MORPH_CLOSE, _ellipse(max(2, round(scale * (6 if skin else 4))))
    )
    cells = (line == 0) & ~blocked
    n, ids, stats, _ = cv2.connectedComponentsWithStats(cells.astype('uint8'), connectivity=4)
    low = max(450, round(g.size * (0.00085 if skin else 0.00065)))
    high = g.size * (0.047 if skin else 0.037)
    area = stats[:, 4]
    area[0] = 0
    threshold = max(13, round(16 * scale))
    for i in np.flatnonzero((area >= low) & (area <= high)):
        _poll(stop)
        x, y, w, h, t = map(int, stats[i])
        if (
            min(w, h) < threshold
            or t < 0.1 * w * h
            or min(x, y, g.shape[1] - x - w, g.shape[0] - y - h) < 1
        ):
            continue
        roi = np.s_[y : y + h, x : x + w]
        m = ids[roi] == i
        own, portion = _witness(p.owners[roi], m)
        if not (0 < own <= len(p.portraits)) or portion < 0.08:
            continue
        region = frame[roi][m]
        if region.min() == 0 or region.min() != region.max():
            continue
        second = p.mat[roi][m]
        prior = p.prior[roi][m]
        if skin:
            if _fraction((second == 1) & (prior == 1)) < 0.77:
                continue
        else:
            if _fraction(second == 10) < 0.48:
                continue
        mono = g[roi][m]
        precise = _bias(p.precise[roi][m])
        context = _bias(p.context[roi][m])
        art = _bias(img[roi][m])
        score = field[roi][m]
        stale = (art < 0) & (precise >= 30) & (context >= 24)
        if skin and (_fraction(stale) < 0.20 or _fraction(mono >= 196) < 0.38):
            continue
        if not skin and (_fraction((precise <= -18) & (art >= 7)) < 0.44 or portion < 0.60):
            continue
        info = dict(
            at=[x, y, x + w, y + h],
            frame=int(region[0]),
            id=own,
            confidence=portion,
            count=t,
            shape=round(t / (w * h), 3),
            kind=mode,
            bright=_fraction(mono >= 196),
            skin=_fraction(prior == 1),
            unknown=_fraction(prior == 0),
            cloth=_fraction(second == 10),
            second=_fraction(second == 1),
            anchors=_fraction(p.strength[roi][m] >= 110),
            field=round(float(np.median(score)), 3),
            covered=_fraction(score >= -0.41),
            agree=_fraction((precise > 22) & (context > 12)),
            blue=_fraction((precise <= -18) & (context <= -12)),
            split=_fraction((precise <= -17) & (context >= 10) & (prior == 1)),
            cool=_fraction(stale),
            warm=_fraction(art >= 12),
            dark=_fraction(art <= -42),
            rgb=[round(float(np.median(f))) for f in (precise, context, art)],
        )
        yield Region((x, y, x + w, y + h), m.copy(), info)


def inspection(p, img, field, locked, stop=lambda: False):
    frame, boundary = _frame(p)
    forbidden = locked | p.lock | boundary | (p.claims != 0) | _faces(p) | (p.g <= 32)
    scale = float(np.clip(min(p.g.shape) / 1280, 0.65, 1.8))
    groups = []
    edge = _edge(p.g, scale)
    for mode in ('cool', 'cloth'):
        groups.extend(_candidates(p, img, field, frame, forbidden, mode, scale, stop, edge))
    return groups


def _smooth(v, lo, hi):
    x = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _scope(p, actor, panel, frames, mask):
    if not 0 < actor <= len(p.portraits) or p.strength is None:
        return None
    profiles = p.reports.get('owners') or {}
    rows = profiles.get('rows') or []
    if len(rows) < actor or len(p.portraits) != len(rows):
        return None
    who = rows[actor - 1]
    order = sorted(
        p.layout.get('panels', []),
        key=lambda t: -(t['rect'][2] - t['rect'][0]) * (t['rect'][3] - t['rect'][1]),
    )
    if panel <= 0 or panel > len(order):
        return None
    frame = order[panel - 1].get('id')
    if not frame or who.get('frame') != frame or p.portraits[actor - 1].get('frame') != frame:
        return None
    figure = who.get('figure')
    figures = profiles.get('figures') or []
    if (
        who.get('portrait') != p.portraits[actor - 1]['id']
        or who.get('index') != actor
        or not 0.40 <= (who.get('quality') or 0.0) <= 1.0
        or not isinstance(figure, int)
        or not 0 <= figure < len(figures)
    ):
        return None
    box = figures[figure]
    if not 0.0 < (box.get('score') or 0.0) <= 1.0:
        return None
    x, y, r, d = map(int, box['rect'])
    if (box.get('score') or 0.0) < 0.60 or who['quality'] < 0.5:
        # A partial figure needs a second detector which sees the same silhouette.
        def agrees(body):
            l, t, c, b = body['rect']
            hit = max(0, min(r, c) - max(x, l)) * max(0, min(d, b) - max(y, t))
            union = max(1, (r - x) * (d - y) + (c - l) * (b - t) - hit)
            return body['score'] >= 0.78 and hit / union > 0.74

        if not any(agrees(body) for body in p.layout.get('bodies', [])):
            return None
    if x >= r or y >= d:
        return None
    h, w = p.g.shape
    x, y, r, d = max(x, 0), max(0, y), min(w, r), min(h, d)
    if x >= r or y >= d:
        return None
    bound = np.zeros_like(mask)
    bound[y:d, x:r] = True
    return (frames == panel) & ~mask & bound & ((p.owners == 0) | (p.owners == actor))


def palette(p, result, score, actor, domain, at, scale):
    x, t, r, d = at
    span = int(390 * scale)
    roi = np.s_[max(0, t - span) : d + span, max(0, x - span) : r + span]
    a = result[roi]
    rb = _bias(a)
    rg = a[:, :, 0].astype('i2') - a[:, :, 1]
    use = (
        domain[roi]
        & (p.g[roi] >= 145)
        & (p.owners[roi] == actor)
        & (p.strength[roi] >= 90)
        & (p.mat[roi] == 1)
        & (p.prior[roi] == 1)
        & (score[roi] > 0.065)
        & (rb > 21)
        & (rb < 108)
        & (rg > 7)
        & (rg < rb * 0.97)
        & (rg > rb * 0.27)
        & (_bias(p.context[roi]) > 10)
    )
    if p.unaltered is not None:
        # A previous recolouring may corroborate pigment, never originate it.
        use &= _bias(p.unaltered[roi]) > 10
    n = int(use.sum())
    if n < max(500, int(0.0006 * p.g.size)):
        return None
    # Learn a hue direction only from the same outlined actor. Do not copy their texture.
    bias = float(np.median(rb[use]))
    ratio = float(np.median(rg[use] / rb[use]))
    if not 0.34 < ratio < 0.94:
        return None
    return dict(count=n, tone=round(bias, 2), red=round(ratio, 4))


def _path(z, g, legal, origin, size, *, strips=False):
    # Recover short slivers up to a printed stroke, never across it.
    core = origin & legal
    if not core.any():
        return core
    inside = core.astype('uint8')
    if not strips:
        n, labels, records, _ = cv2.connectedComponentsWithStats(inside, connectivity=4)
        if n > 2:
            # A fine stroke may split the mask obtained by morphological closing.
            # Only one connected core holds the original evidence for this gap.
            inside = np.uint8(labels == (1 + np.argmax(records[1:, 4])))
    inverse = 1 - inside
    n, holes = cv2.connectedComponents(inverse, connectivity=4)
    outside = np.zeros(n, bool)
    outside[holes[0]] = outside[holes[-1]] = True
    outside[holes[:, 0]] = outside[holes[:, -1]] = True
    # The low-pass image suppresses single halftone dots. A valley with darker
    # ink than the surrounding dots is a barrier even inside a shirt fold.
    smooth = cv2.GaussianBlur(g, (0, 0), 0.95)
    ridge = cv2.subtract(cv2.blur(smooth, (9, 9)), smooth)
    notch = cv2.subtract(cv2.blur(g, (7, 7)), g)
    line = (
        (g < 85)
        | ((ridge > 14) & ((g < 198) | (notch > 45)))
        | ((notch > 81) & (ridge > 5))
        | (smooth < 108)
    )
    permitted = legal & outside[holes] & ~line & (z > 34)
    for _ in range(size):
        grown = cv2.dilate(inside, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
        inside |= np.uint8(grown & permitted)
    return inside > 0


def _blend(before, out, g, y):
    # At a flat boundary, feather only our added chroma on the affected side.
    # No blur of the original. Strong printed edges still carry a hard colour change.
    jumps = np.zeros_like(g, 'f')
    d = out.astype('i2') - before
    norm = np.max(np.abs(d), axis=2)
    for axis in (0, 1):
        a, b = (np.s_[:-1, :], np.s_[1:, :]) if axis == 0 else (np.s_[:, :-1], np.s_[:, 1:])
        before_step = np.max(np.abs(before[a].astype('i2') - before[b]), axis=2)
        ink = cv2.absdiff(g[a], g[b])
        original = np.maximum(before_step, ink)
        q = np.max(np.abs(d[a] - d[b]), axis=2)
        artificial = (q >= 9) & (original <= 11)
        if not artificial.any():
            continue
        jumps[a] = np.maximum(jumps[a], artificial)
        jumps[b] = np.maximum(jumps[b], artificial)
    if not jumps.any():
        return
    ridge = cv2.subtract(cv2.blur(g, (7, 7)), g)
    seed = jumps.astype(bool) & (ridge < 27)
    # A delta touching a flat border costs more than one over a source stroke.
    val = np.full_like(norm, 40.0, 'f')
    val[norm == 0] = 0.0
    val[seed] = np.minimum(2.0, val[seed])
    if not seed.any():
        return
    across = []
    for a, b in [(np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])]:
        cost = np.maximum(
            cv2.absdiff(g[a], g[b]), np.max(cv2.absdiff(before[a], before[b]), axis=2)
        )
        w = 4.5 + 0.72 * np.maximum(np.float32(0.0), np.float32(cost) - 3.0)
        across.append((a, b, w))
    for _ in range(10):
        for a, b, w in across:
            np.minimum(val[a], val[b] + w, out=val[a])
            np.minimum(val[b], val[a] + w, out=val[b])
    use = (val < norm) & (val < 40.0)
    if use.any():
        correction = d[use] * (1.0 - val[use] / norm[use])[:, None]
        surface_tint.transport(out, y, use, -correction)


def _tint(image, g, y, area, palette):
    score = float(np.clip(palette['tone'], 36.0, 62.0))
    ratio = float(np.clip(palette['red'], 0.54, 0.82))
    old = _bias(image)
    legal = area & (y > 53) & (y < 250) & (old < score) & (old > -64)
    where = np.where(legal)
    if not len(where[0]):
        return 0
    before = image[where].astype('f')
    shade = y[where]
    targets = np.array([1.0, 1.0 - ratio, 0.0], 'f')
    value = score * _smooth(255 - shade, 0.0, 45.0) * (0.60 + 0.40 * _smooth(shade, 60.0, 160.0))
    # Retain gentle local chroma variation even at a constant source luma.
    value *= np.clip(1.0 + 0.0022 * old[where], 0.88, 1.05)
    delta = targets * value[:, None] - (before - shade[:, None])
    strong = _smooth(g[where].astype('f'), 77.0, 155.0) * _smooth(value - old[where], 0, 18)
    influence = 0.93 * strong
    return surface_tint.transport(image, y, legal, delta * influence[:, None])


def _inside(region, domain):
    x, y, r, d = region.box
    return _fraction(domain[y:d, x:r][region.pixels]) >= 0.98


def _cool(p, z, y, cell, domain, sample, scale):
    s = cell.meta
    # Especially small components may be a buckle or a printed texture.
    if not (
        s['shape'] > 0.35
        and s['count'] >= max(1800, p.g.size * 0.0027)
        and s['confidence'] > 0.32
        and s['bright'] > 0.72
        and s['skin'] > 0.88
        and s['second'] > 0.88
        and s['covered'] >= 0.78
        and s['cool'] > 0.42
        and s['warm'] < 0.38
        and s['agree'] > 0.82
        and s['rgb'][1] > 28
        and s['rgb'][2] <= 1
    ):
        return 0
    x, t, r, d = cell.box
    h, w = p.g.shape
    pad = max(4, round(10 * scale))
    if min(x, t, w - r, h - d) < pad:
        return 0
    roi = np.s_[t - pad : d + pad, x - pad : r + pad]
    g = p.g[roi]
    component = np.zeros_like(g, bool)
    component[pad:-pad, pad:-pad] = cell.pixels
    strong = component & (p.owners[roi] == s['id']) & (p.strength[roi] >= 90)
    if np.count_nonzero(strong) < max(64, 0.015 * s['count']):
        return 0

    def plausible(c):
        delta = _bias(c)
        r = c[:, :, 0].astype('i2') - c[:, :, 1]
        return (delta > 14) & (r > 0) & (r < 1.17 * delta)

    # A red-to-blue difference alone also accepts green and magenta.
    if _fraction((plausible(p.context[roi]) | plausible(p.precise[roi]))[component]) < 0.52:
        return 0
    legal = (
        domain[roi]
        & (p.mat[roi] == 1)
        & (p.prior[roi] == 1)
        & (_bias(p.context[roi]) > 7)
        & (_bias(p.precise[roi]) > 17)
    )
    use = _path(y[roi], g, legal, component, max(round(3 * scale), 1))
    before = z[roi].copy()
    count = _tint(z[roi], g, y[roi], use, sample)
    if not count:
        return 0
    _blend(before, z[roi], g, y[roi])
    return int(np.any(before != z[roi], axis=2).sum())


def _distance(a, b):
    return max(0, a[0] - b[2], b[0] - a[2], a[1] - b[3], b[1] - a[3])


def _island(q):
    s = q.meta
    return (
        s['kind'] == 'cloth'
        and s['confidence'] > 0.80
        and s['skin'] > 0.65
        and s['cloth'] > 0.55
        and s['warm'] > 0.60
        and s['split'] > 0.58
        and s['rgb'][1] > 14
        and s['field'] < -0.19
        and s['anchors'] > 0.7
    )


def _cloth(s):
    return (
        s['kind'] == 'cloth'
        and s['cloth'] > 0.83
        and s['skin'] < 0.24
        and s['field'] < -0.25
        and s['blue'] > 0.76
        and s['warm'] > 0.6
        and s['anchors'] > 0.7
    )


def _paired(p, image, y, pair, cloth, domain, sample, score, scale):
    x, t, r, d = pair.box
    w, h = p.g.shape[::-1]
    near = max(14, round(16 * scale))
    radius = max(near, round(min(w, h) * 0.15))
    l, u = max(0, x - radius), max(0, t - radius)
    roi = np.s_[u : d + radius, l : r + radius]
    g = p.g[roi]
    m = domain[roi] & (p.owners[roi] == pair.meta['id'])
    open_ = np.zeros_like(g, bool)
    open_[t - u : d - u, x - l : r - l] = pair.pixels
    keys = np.zeros_like(g, bool)
    for cell in cloth:
        a, b, v, f = cell.box
        if a < l or b < u or v > r + radius or f > d + radius:
            continue
        keys[b - u : f - u, a - l : v - l] |= cell.pixels
    if not keys.any():
        return 0, 0
    reach = cv2.distanceTransform(np.uint8(~keys), cv2.DIST_L2, 3)
    if np.min(reach[open_]) > near:
        return 0, 0
    rb = _bias(image[roi])
    p1 = _bias(p.precise[roi])
    p2 = _bias(p.context[roi])
    dm = p.mat[roi]
    prior = p.prior[roi]
    # Close brief breaks at low-contrast stroke intersections. Use the same
    # barrier to separate seeds, propagation paths and final paint support.
    barriers = _edge(g, scale)
    dark = np.uint8((g < 180) & (cv2.subtract(cv2.dilate(g, _ellipse(3)), g) >= 26))
    # Continue thin edges right up to a corner without linking regular dots.
    line = np.ones((5, 1), np.uint8)
    walls = (
        barriers
        | cv2.morphologyEx(dark, cv2.MORPH_OPEN, line)
        | cv2.morphologyEx(dark, cv2.MORPH_OPEN, line.T)
    ) > 0
    same = (
        m
        & ~walls
        & np.isin(dm, [1, 10])
        & np.isin(prior, [0, 1])
        & (g > 74)
        & (score[roi] < -0.085)
    )
    # Extend along the same screened paper where an outline closes briefly.
    # An opposing colour vote can be crossed by at most a narrow tip.
    legal = same & (open_ | ((prior == 1) & (p2 > 4)))
    main = _path(y[roi], g, legal, open_, round(24 * scale))
    use = _path(y[roi], g, same, main, round(10 * scale))
    # Ask for both an observed warm skin colour and cold fabric on the
    # alternate path outside the independently supported opening.
    source = m & (dm == 10) & (prior == 0) & (p1 < -14) & (p2 < -7) & (score[roi] < -0.25)
    source &= ~use & ~walls & (g > 75) & (rb > 3) & (rb < 70) & (p.strength[roi] > 120)
    proximity = cv2.distanceTransform(np.uint8(~use), cv2.DIST_L2, 5)
    source &= (proximity < radius) & (reach < radius)
    # Only the garment attached to this pair may be considered.
    touched = cv2.dilate(np.uint8(source), _ellipse(max(2, round(5 * scale))))
    touched[~m | use | walls] = 0
    n, labels = cv2.connectedComponents(touched, connectivity=4)
    seed = keys & source
    keep = np.bincount(labels[seed], minlength=n) > max(150, int(230 * scale))
    # Another strip separated by a drawn fold needs substantial independent
    # votes. A small badge or enclosed highlight cannot inherit its neighbour.
    strong = source & (p1 <= -18) & (p2 <= -12) & (score[roi] < -0.60)
    sizes = np.bincount(labels[strong], minlength=n)
    keep |= sizes >= max(540, round(0.000275 * p.g.size))
    keep[0] = False
    textile = source & keep[labels]
    extension = (
        m
        & ~walls
        & (dm == 10)
        & (p1 < -13)
        & (p2 < -7)
        & (score[roi] < -0.19)
        & ~use
        & (rb > 2)
        & (rb < 70)
        & (p.strength[roi] > 120)
        & np.isin(prior, [0, 1])
    )
    textile = _path(y[roi], g, extension | textile, textile, max(1, round(10 * scale)), strips=True)
    if textile.sum() < max(550, 0.42 * open_.sum()):
        return 0, 0
    other = use & (p1 < 14) & (p2 > 4) & (prior == 1)
    if other.sum() < 0.5 * open_.sum():
        return 0, 0
    if np.median(p2[other]) < 14 or np.median(rb[textile]) < 13:
        return 0, 0
    if sample['tone'] < 29:
        return 0, 0
    z = image[roi]
    before = z.copy()
    ct = _tint(z, g, y[roi], use, sample)
    if not ct:
        return 0, 0
    # Keep the existing shadows, borrow the sign and gentle hue of the
    # neighbouring fabric. This is a material hypothesis, not a canonical colour.
    target = p.context[roi][textile].astype('f')
    target -= np.mean(target, axis=1)[:, None]
    amp = np.minimum(1.0, 16.0 / np.maximum(1.0, np.ptp(target, axis=1)))
    proposal = target * amp[:, None]
    delta = proposal - (z[textile].astype('f') - y[roi][textile, None])
    gain = _smooth(g[textile].astype('f'), 74.0, 142.0) * 0.91
    surface_tint.transport(z, y[roi], textile, delta * gain[:, None])
    _blend(before, z, g, y[roi])
    changed = np.any(before != z, axis=2)
    return int((changed & use).sum()), int((changed & textile).sum())


def apply(p, image, field, locked, stop=lambda: False):
    """Use the skin score minus the strongest other class, not the garment margin."""
    _poll(stop)
    report = dict(version=VERSION, status='no_evidence', groups=[], changed=0)
    if field is None or not p.portraits or p.strength is None or not p.layout.get('panels'):
        report['status'] = 'unavailable'
        return image.copy(), report
    if (
        field.shape != p.g.shape
        or not np.isfinite(field).all()
        or image.dtype != np.uint8
        or image.shape != p.g.shape + (3,)
        or locked.dtype != np.bool_
        or locked.shape != field.shape
    ):
        raise ValueError('Несовместимые данные границ')
    cells = inspection(p, image, field, locked, stop)
    report['cases'] = len(cells)
    out = image.copy()
    if not cells:
        return out, report
    frames, border = _frame(p)
    forbidden = locked | p.lock | border | (p.g <= 32) | (p.claims != 0) | _faces(p)
    y = ml.luma(image)
    scale = float(np.clip(min(p.g.shape) / 1280, 0.65, 1.8))
    for cell in cells:
        _poll(stop)
        s = cell.meta
        mode = s['kind']
        actor = s['id']
        if mode != 'cool' and not _island(cell):
            continue
        if mode == 'cloth':
            other = [
                a
                for a in cells
                if _cloth(a.meta)
                and a.meta['id'] == actor
                and a.meta['frame'] == s['frame']
                and _distance(cell.box, a.box) < round(16 * scale)
            ]
            if not other:
                continue
        domain = _scope(p, actor, s['frame'], frames, forbidden)
        if domain is None or not _inside(cell, domain):
            continue
        sample = palette(p, image, field, actor, domain, cell.box, scale)
        if sample is None:
            continue
        if mode == 'cloth':
            use, material = _paired(p, out, y, cell, other, domain, sample, field, scale)
        else:
            use, material = _cool(p, out, y, cell, domain, sample, scale), 0
        if use:
            report['groups'].append(dict(s, reference=sample, updated=use, garment=material))
            forbidden |= np.any(image != out, axis=2)
    if report['groups']:
        if not np.array_equal(ml.luma(out), y) or not np.array_equal(out[locked], image[locked]):
            raise ValueError('Изменились защищённые линии')
        report.update(status='hypothesis', changed=int(np.any(out != image, axis=2).sum()))
    return out, report
