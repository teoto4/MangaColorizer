"""Reconcile local skin chroma across registered source layers at fixed luma.

Only the original scan, existing masks, and input RGB layers are evidence.
A matched hand can share a diffuse estimate with its own face in one panel.
No character palette or cross-page state is read, written or required.
"""

from dataclasses import dataclass
from operator import index

import cv2
import numpy as np

from . import moss_light as ml, press_cells, press_open_hand, surface_tint
from .press_light import ramp

VERSION = 'press-skin-1'


def _poll(stop):
    if stop():
        raise InterruptedError('Проверка цвета кожи остановлена')


def _coordinates(rgb):
    """Warm-colour coordinates D = R - B and h = (R - G) / D."""
    r, g, b = cv2.split(rgb)
    d = r.astype('f') - b
    h = (r.astype('f') - g) / np.maximum(d, 1)
    return d, h


def _sites(page):
    for i, face in enumerate(page.portraits, 1):
        marks = sum(float(v[2]) > 0.37 for v in face.get('points', []))
        threshold = 0.61 if marks >= 8 else 0.70
        if face.get('face_score', 0) >= threshold and face.get('head_score', 0) >= 0.65:
            yield 'face', i, face['face']
    for i, hand in enumerate((page.reports.get('hands') or {}).get('proposals', []), 1):
        views = set(hand.get('views', ())) & {'page640', 'page960', 'panel', 'tile'}
        x, y, a, b = hand['rect']
        if (
            hand.get('score', 0) >= 0.64
            and len(views) >= 3
            and 22 <= max(a - x, b - y) <= min(320, 0.18 * max(page.g.shape))
        ):
            yield 'hand', i, hand['rect']


def _rect(rect, shape):
    x, y, a, b = map(index, rect)
    if not (0 <= x < a <= shape[1] and 0 <= y < b <= shape[0]):
        raise ValueError('Участок за пределами страницы')
    return x, y, a, b


@dataclass(frozen=True)
class _Region:
    cut: tuple
    inside: np.ndarray
    allowed: np.ndarray
    span: int
    pad: int
    frame: int
    owner: int
    kind: str


def _region(page, frame, blocked, heads, kind, i, rect):
    """Select one surface in one panel. Abstain on ambiguous ownership."""
    x, y, a, b = _rect(rect, page.g.shape)
    span = min(a - x, b - y)
    pad = max(10, round(0.46 * span))
    left, top = max(0, x - pad), max(0, y - pad)
    cut = np.s_[top : b + pad, left : a + pad]
    inside = np.zeros_like(page.g[cut], bool)
    inside[y - top : b - top, x - left : a - left] = True
    allowed = (
        ~blocked[cut] & (page.mat[cut] == 1) & (page.prior[cut] == 1) & (page.claims[cut] == 0)
    )
    owner = page.owners[cut]
    if kind == 'face':
        which = i
        allowed &= (owner == i) & (page.strength[cut] >= 100)
    else:
        allowed &= ~heads[cut]
        values = owner[allowed & inside]
        if len(values) < 70:
            return 'weak-hand'
        ids = np.bincount(values)
        which = int(ids.argmax())
        if ids[which] < 0.85 * len(values) or which > len(page.portraits):
            return 'mixed-hand'
        allowed &= owner == which
        if which:
            allowed &= page.strength[cut] >= 100
    panels = np.unique(frame[cut][allowed & inside])
    if len(panels) != 1 or not panels[0]:
        return 'panel'
    allowed &= frame[cut] == panels[0]
    return _Region(cut, inside, allowed, span, pad, int(panels[0]), which, kind)


@dataclass(frozen=True)
class _Light:
    mid: float
    d: float
    hue: float
    draft_hue: float
    prior_hue: float
    prior_d: float
    estimate: float


@dataclass(frozen=True)
class _Face:
    frame: int
    light: _Light
    chroma: float
    hue: float


@dataclass(frozen=True)
class _Shift:
    target: float
    turn: float
    gain: float
    amount: float


def _amplitude(source, spread, diffuse):
    """Estimate diffuse chroma at a common exposure in the three source layers.

    The remaining headroom is a proxy for exposure. A fractional exponent
    compensates part of the clipping and keeps genuine lighting differences.
    """
    y = ml.luma(source)[diffuse]
    scale = ((255 * 0.16) / np.maximum(5.0, 255.0 - y)) ** (2.0 / 3.0)
    return float(np.median(spread[diffuse] * scale))


def _reference(page, draft, region, sources, visible, diffuse, mid, info):
    (d, hue), (pr, ph), (ct, ch), (art, ah) = sources
    cut = region.cut

    def median(arr):
        return float(np.median(arr[diffuse]))

    d0 = float(np.median(d[visible]))
    h0 = float(np.median(hue[visible]))
    sr, sh = median(art), median(ah)
    ref = 0.65 * median(pr) + 0.35 * median(ct)
    rh = 0.65 * median(ph) + 0.35 * median(ch)
    info.update(
        y=round(mid),
        d=round(d0),
        h=round(h0, 3),
        raw=round(sr),
        ref=round(ref),
        rh=round(rh, 3),
        hr=round(sh, 3),
    )
    if not (
        165 <= mid <= 237
        and 22 <= d0 <= 129
        and 0.37 <= h0 <= 0.735
        and 0.34 <= sh <= 0.78
        and 0.18 <= rh <= 0.77
        and 14 <= ref <= 86
        and abs(sh - h0) <= 0.13
        and abs(sh - rh) < 0.44
    ):
        return 'disagreement'
    donor = _amplitude(draft[cut], art, diffuse)
    prior = _amplitude(page.precise[cut], pr, diffuse)
    other = _amplitude(page.context[cut], ct, diffuse)
    estimate = float(np.median([donor, prior, other]))
    info.update(diffuse=[round(x, 2) for x in (donor, prior, other)])
    if not (32 <= estimate <= 116 and abs(prior - other) < 0.49 * estimate):
        return 'figure'
    return _Light(mid, d0, h0, sh, rh, ref, estimate)


def _compatible(face, frame, light):
    ref = face.light
    return (
        face.frame == frame
        and abs(light.mid - ref.mid) < 28
        and abs(light.hue - ref.hue) < 0.12
        and abs(light.draft_hue - ref.draft_hue) < 0.13
        and abs(light.prior_d - ref.prior_d) <= 0.63 * light.prior_d
        and abs(light.estimate - ref.estimate) <= 0.32 * light.estimate
    )


def _shift(region, light, faces, info):
    d0, h0, target = light.d, light.hue, light.estimate
    short = ramp((target - d0) / d0, 0.12, 0.50)
    turn = (0.19 + 0.105 * short) * (light.prior_hue - h0) + 0.27 * (light.draft_hue - h0)
    turn = float(np.clip(turn, -0.060, 0.044)) * float(ramp(h0, 0.46, 0.59))
    face = faces.get(region.owner) if region.kind == 'hand' else None
    matched = face is not None and _compatible(face, region.frame, light)
    if matched:
        target = 0.18 * target + 0.82 * face.chroma
        turn = float(np.clip(0.25 * turn + 0.75 * (face.hue - h0), -0.079, 0.052))
        info.update(matched=region.owner)
    if target < d0:
        excess = 0.53 + 0.47 * float(ramp(d0 - target, 11.0, 27.0))
        if matched:
            excess = max(excess, 0.87)
        target = d0 + excess * (target - d0)
    gain = float(np.clip((target - d0) / d0, -0.20, 0.45))
    amount = max(
        float(ramp(abs(target - d0), 1.0, 6.0)), 0.80 * float(ramp(abs(turn), 0.012, 0.038))
    )
    if region.kind == 'face':
        amount *= 1 - 0.58 * float(ramp(min(h0, light.draft_hue), 0.65, 0.73))
        angle = h0 + turn * amount
        chroma = min(d0 * (1.0 + gain * amount), (255.0 - light.mid) / (0.114 + 0.587 * angle))
        faces[region.owner] = _Face(region.frame, light, chroma, angle)
    if not amount:
        return 'stable'
    info.update(target=round(target, 1), gain=round(gain, 3), dh=round(turn, 3))
    return _Shift(target, turn, gain, amount)


def _support(region, g, y, sources, features, skin):
    """Propagate only inside components with measured material support."""
    (d, hue), (pr, ph), (ct, ch), (art, ah) = sources
    allowed, inside = region.allowed, region.inside
    agree = (ch > 0.25) & (ch < 0.74) & (art > 20) & (ah > 0.25) & (ah < 0.77)
    eligible = (
        allowed
        & (g >= 124)
        & (y >= 96)
        & (y < 245)
        & (features < 0.15)
        & (d > 12)
        & (d < 154)
        & (hue > 0.22)
        & (hue < 0.87)
        & (pr > 10)
        & (ct > 9)
        & (ph > -0.12)
        & (ph < 0.84)
        & (ch > 0.08)
        & (ch < 0.87)
        & ((ph > 0.08) | agree)
    )
    core = (
        inside
        & eligible
        & (ph > 0.08)
        & (g >= 202)
        & (y > 142)
        & (y < 241)
        & (art > 16)
        & (art < 161)
        & (ah > 0.25)
        & (ah < 0.85)
    )
    if skin is not None:
        core &= skin[region.cut] > (0.0 if region.kind == 'hand' else 0.04)
    size = int(inside.sum())
    if core.sum() < max(92, 0.075 * size):
        return 'witness'
    n, labels = cv2.connectedComponents(np.uint8(eligible), connectivity=4)
    tallies = np.bincount(labels[core], minlength=n)
    linked = tallies >= max(6, round(0.00022 * size))
    linked[0] = False
    eligible &= linked[labels]
    core &= eligible
    if core.sum() < max(86, 0.068 * size):
        return 'fragmented'
    visible = inside & allowed & (g > 175) & (d > 11) & (d < 154) & (features < 0.15)
    mid = float(np.median(y[visible]))
    diffuse = core & (y >= mid - 19) & (y <= mid + 10)
    if diffuse.sum() < max(72, 0.35 * core.sum()):
        return 'lighting'
    return eligible, core, visible, diffuse, mid


def _illumination(rgb, y, d, core, diffuse, light, info):
    """Measure the local highlight colour, including non-white reflections."""
    mid, d0 = light.mid, light.d
    shinier = max(mid + 13.0, float(np.percentile(y[core], 95)))
    shade = ramp(y, max(114, mid - 34), max(142, mid - 9))
    white = core & (y >= np.percentile(y[core], 88)) & (d < d0)
    if white.sum() >= 14:
        spec = np.median(rgb[white].astype('f'), 0)
        spec -= spec.mean()
        diffuse_rgb = np.median(rgb[diffuse].astype('f'), 0)
        axis = diffuse_rgb - diffuse_rgb.mean() - spec
        projection = np.sum((rgb.astype('f') - spec) * axis, axis=2) / max(1.0, float(axis @ axis))
        flare = ramp(y, mid + 3.0, shinier) * (1 - ramp(projection, 0.03, 0.69))
        info.update(shine=int(white.sum()))
    else:
        flare = ramp(y, mid + 3.0, shinier) * ramp(d0 - d, 0.0, max(9.0, 0.26 * d0))
    amount = (1 - flare) * shade * (1 - ramp(y, 236.0, 242.0))
    amount *= 1 - ramp(y, mid + 4.0, mid + 10.0) * ramp(d0 - d, 0.30 * d0, 0.49 * d0)
    amount *= 1 - ramp(y, 210.0, 228.0) * (1 - ramp(d, 23.0, 39.0))
    return amount


def _effect(region, g, sources, eligible, diffuse, light, shift, illumination):
    (d, hue), (pr, ph), _, (art, ah) = sources
    # Keep red excursions confirmed in the draft or in the precise layer.
    red = (hue - light.hue) * d
    prior_hue = float(np.median(ph[diffuse]))
    support = np.maximum((ah - light.draft_hue) * art, (ph - prior_hue) * pr)
    blush = ramp(red, 1.0, 6.0) * (0.30 + 0.70 * ramp(support, 0.7, 4.0))
    warm = ramp(hue, 0.64, 0.682) * ramp(ah, 0.63, 0.67) * ramp(d, 43.0, 56.0)
    blush = np.maximum(blush, warm)
    effect = shift.amount * illumination * (1 - blush) * ramp(g.astype('f'), 123.0, 192.0)
    # Feather artificial boundaries on open paper. Actual ink remains fixed.
    radius = np.clip(0.026 * region.span, 3.0, 7.0)
    distance = cv2.distanceTransform(np.uint8(eligible | (g < 125)), cv2.DIST_L2, 5)
    effect *= ramp(distance, 0.0, radius) * ramp(d, 12.0, 25.0) * ramp(0.87 - hue, 0.0, 0.10)
    taper = cv2.distanceTransform(np.uint8(~region.inside), cv2.DIST_L2, 5)
    effect *= 1 - ramp(taper, 0.32 * region.pad, 0.95 * region.pad)
    effect[~eligible] = 0.0
    return effect


def _propose(rgb, y, spread, hue, light, shift, effect):
    use = effect > 0.001
    if not use.any():
        return 'insufficient'
    dd, hh, amt = spread[use], hue[use], effect[use]
    # At fixed BT.601 luma, R = Y + D * (.114 + .587 * h).
    # Budget the change before gamut mapping to keep local hue and variation.
    hh1 = hh + (shift.turn + 0.37 * np.clip(light.hue - hh, -0.09, 0.09)) * amt
    cap = (255 - y[use]) / (0.114 + 0.587 * hh1)
    step = 0.52 * shift.gain * light.d + 0.48 * (shift.target - dd)
    change = np.clip(step, -0.20 * dd, 0.45 * dd)
    d1 = np.minimum(dd + change * amt, cap)
    rg = hh1 * d1 - hh * dd
    delta = np.stack((rg, np.zeros_like(rg), dd - d1 + rg), 1)
    delta -= (delta @ np.array([0.299, 0.587, 0.114], 'f'))[:, None]
    delta *= np.minimum(1, 14 / np.maximum(np.abs(delta).max(1), 1))[:, None]
    out = rgb.copy()
    surface_tint.transport(out, y, use, delta)
    changed = np.any(out != rgb, 2)
    if not changed.any():
        return 'no-room'
    return out, changed


def _area(page, image, draft, skin, features, region, faces, info):
    cut = region.cut
    rgb, g = image[cut], page.g[cut]
    y = ml.luma(rgb)
    sources = tuple(
        _coordinates(layer[cut]) for layer in (image, page.precise, page.context, draft)
    )
    masks = _support(region, g, y, sources, features[cut], skin)
    if isinstance(masks, str):
        return masks
    eligible, core, visible, diffuse, mid = masks
    info.update(n=int(core.sum()))
    light = _reference(page, draft, region, sources, visible, diffuse, mid, info)
    if isinstance(light, str):
        return light
    shift = _shift(region, light, faces, info)
    if isinstance(shift, str):
        return shift
    spread, hue = sources[0]
    illumination = _illumination(rgb, y, spread, core, diffuse, light, info)
    effect = _effect(region, g, sources, eligible, diffuse, light, shift, illumination)
    return _propose(rgb, y, spread, hue, light, shift, effect)


def _merge(page, image, out, count, cut, proposal, info):
    new, changed = proposal
    first = changed & (count[cut] == 0)
    mixed = changed & ~first
    own = mixed & (page.owners[cut] > 0) & (page.strength[cut] >= 100)
    out[cut][first] = new[first]
    # Combine two offsets measured against the same immutable input.
    if own.any():
        original = image[cut][own].astype('f')
        a = out[cut][own] - original
        b = new[own] - original
        ratio = np.sum(a * a, axis=1) / np.maximum(1.0, np.sum(a * a + b * b, axis=1))
        delta = b + (a - b) * ratio[:, None]
        out[cut][own] = image[cut][own]
        surface_tint.transport(out[cut], ml.luma(image[cut]), own, delta)
    count[cut] += changed
    info.update(proposed=int(changed.sum()), mixed=int(own.sum()))


def _seams(gray, image, out, log, stop):
    """Withdraw local offsets that would create a new step on smooth paper."""
    for _ in range(12):
        _poll(stop)
        bad = press_open_hand._new_seam(gray, image, out)
        log.setdefault('seams', []).append(int(bad.sum()))
        if not bad.any():
            return True
        use = np.any(out != image, 2)
        distance = cv2.distanceTransform(np.uint8(~bad), cv2.DIST_L2, 5)
        out[bad] = image[bad]
        use &= (distance > 0) & (distance < 10)
        strength = ramp(distance[use], 0.0, 10.0)
        delta = (out[use].astype('f') - image[use]) * strength[:, None]
        out[use] = image[use]
        surface_tint.transport(out, ml.luma(image), use, delta)
    return False


def _check_inputs(page, draft, skin):
    g = page.g
    if (
        draft.dtype != np.uint8
        or draft.ndim != 3
        or draft.shape[2] != 3
        or min(draft.shape[:2]) < 96
        or abs(g.shape[1] / g.shape[0] - draft.shape[1] / draft.shape[0]) > 0.035
    ):
        raise ValueError('Неверные данные совмещённого черновика')
    if skin is not None and (
        skin.shape != g.shape or skin.dtype.kind != 'f' or not np.isfinite(skin).all()
    ):
        raise ValueError('Неверная карта кожи')
    hands = (page.reports.get('hands') or {}).get('proposals', [])
    if len(page.portraits) > 24 or len(hands) > 32:
        raise ValueError('Лишние области кожи')


def apply(page, image, sealed, stop=lambda: False, *, draft=None, skin=None):
    """Return an RGB hypothesis and a JSON-compatible diagnostic report.

    Supply the existing registered RGB draft, an optional float skin margin
    on the page grid, and the cumulative bool mask of accepted corrections.
    The input layers remain unchanged. The caller retains publication checks.
    """
    _poll(stop)
    log = dict(version=VERSION, changed=0, sites=[])
    if draft is None or not page.layout.get('panels'):
        return image, dict(log, status='unavailable')
    frozen = press_open_hand.freeze(page, image, sealed)
    _check_inputs(page, draft, skin)
    g = page.g
    draft = cv2.resize(draft, g.shape[::-1], interpolation=cv2.INTER_LINEAR)
    frame, blocked = press_cells._frame(page)
    blocked |= frozen
    features = ml.features(g.shape, page.portraits)
    heads = press_cells._faces(page)
    for face in page.portraits:
        if face.get('head'):
            x, y, a, b = _rect(face['head'], g.shape)
            heads[y:b, x:a] = True
    out = image.copy()
    count = np.zeros_like(g)
    faces = {}
    for kind, i, rect in _sites(page):
        _poll(stop)
        info = dict(kind=kind, i=i)
        log['sites'].append(info)
        region = _region(page, frame, blocked, heads, kind, i, rect)
        if isinstance(region, str):
            info['reason'] = region
            continue
        proposal = _area(page, image, draft, skin, features, region, faces, info)
        if isinstance(proposal, str):
            info['reason'] = proposal
            continue
        _merge(page, image, out, count, region.cut, proposal, info)
    ambiguous = (count > 2) | ((count > 1) & (page.owners == 0))
    out[ambiguous] = image[ambiguous]
    if not _seams(g, image, out, log, stop):
        return image, dict(log, status='seam')
    changed = np.any(image != out, 2)
    if np.any(changed & blocked) or not np.array_equal(ml.luma(out), ml.luma(image)):
        raise ValueError('Нарушена защита рисунка или освещения')
    total = int(changed.sum())
    status = 'hypothesis' if total else 'abstained'
    return out if total else image, dict(log, changed=total, status=status)
