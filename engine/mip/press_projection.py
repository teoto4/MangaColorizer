"""Cross-check a colour donor against the printed contours, independent of lighting.

Keep the older, validated page wherever local registration is inconclusive.
A second DIS match sees high-pass contrast instead of absolute luminance.
Only low-frequency pigment can be transferred; source geometry is never resampled.
"""

import cv2
import numpy as np
import registration
from . import moss_light as ml, surface_tint, skin_conflicts as sc

VERSION = 'press-projection-3'


def _poll(stop):
    if stop():
        raise InterruptedError('Проверка смещения цвета остановлена')


def alternate(gray, raw):
    h, w = raw.shape[:2]
    base = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY)

    def contrast(x):
        return cv2.addWeighted(x, 1.35, cv2.GaussianBlur(x, (0, 0), 6), -1.24, 211)

    model = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = model.calc(contrast(base), contrast(rgb), None)
    flow = cv2.GaussianBlur(flow, (0, 0), 3).clip(-32, 32)
    y, x = np.indices((h, w), dtype='f')
    return cv2.remap(
        raw, x + flow[:, :, 0], y + flow[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def _strength(g, art, radii):
    v = registration.gradients(cv2.cvtColor(art, cv2.COLOR_RGB2GRAY))
    d, e, f = (g * g).sum(2), (v * v).sum(2), (g * v).sum(2)
    result = []
    for r in radii:
        c = ml.mean(d, r)
        u = ml.mean(e, r)
        t = ml.mean(f, r)
        result.append((c, u, 2 * t / np.maximum(0.004, c + u)))
    return result


def _blur(x, r):
    return cv2.GaussianBlur(x, (0, 0), r)


def _dye(img, r):
    y = ml.luma(img)
    tint = np.float32(img) - y[..., None]
    mass = np.clip((y - 28.0) / 82.0, 0.05, 1.0)
    return _blur(tint * mass[..., None], r) / np.maximum(0.05, _blur(mass, r)[..., None])


def estimates(scan, current, alt):
    h, w = current.shape[:2]
    gray = cv2.resize(scan, (w, h), interpolation=cv2.INTER_AREA)
    g = registration.gradients(gray)
    unit = float(np.clip(min(h, w) / 800.0, 0.60, 1.30))
    radii = [round(q * unit) for q in (10, 24, 44)]
    before = _strength(g, current, radii)
    after = _strength(g, alt, radii)
    old = _dye(current, 3.8 * unit)
    fresh = _dye(alt, 3.8 * unit)
    return unit, before, after, old, fresh


def _ramp(x, a, b):
    v = np.clip((x - a) / (b - a), 0.0, 1.0)
    return v * v * (3.0 - 2.0 * v)


def _norm(z):
    return np.sqrt(np.sum(z * z, axis=2))


def proposals(scan, current, alt, stop=lambda: False):
    scale, a, b, orig, second = estimates(scan, current, alt)
    _poll(stop)
    near = a[0][2]
    first = a[1][2]
    last = b[1][2]
    wide = b[2][2] - a[2][2]
    small = b[0][2] - near
    change = last - first
    distance = _norm(orig - second)
    weight = change * 0.62 + wide * 0.38
    # A spurious edge passes through a blank part of the scan, or a detailed
    # contour has better signed gradient agreement in the alternative.
    blank = (a[0][0] < 0.025) & (a[0][1] > 0.032) & (b[0][1] < a[0][1] * 0.6)
    supported = (small > -0.08) & (last > 0.37)
    space = (a[2][0] > 0.026) & (b[2][2] > 0.37) & (wide > 0.06)
    enough = space & (blank | supported) & (weight > 0.15) & (distance > 13.0)
    mask = space & (weight > 0.065) & (small > -0.21) & (distance > 6.0)
    n, ids, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'), connectivity=8)
    positive = np.bincount(ids[enough], minlength=n)
    extra = np.bincount(ids[enough & blank], minlength=n)
    choose = (positive > np.maximum(70 * scale * scale, 0.18 * stats[:, 4])) & (
        stats[:, 4] < mask.size * 0.05
    )
    choose[0] = False
    ans = []
    for j in np.flatnonzero(choose):
        _poll(stop)
        x, y, w, h, t = map(int, stats[j])
        if min(w, h) < 8 * scale:
            continue
        region = np.s_[y : y + h, x : x + w]
        m = ids[region] == j

        def med(q):
            return round(float(np.median(q[region][m])), 3)

        info = dict(
            at=[x, y, x + w, y + h],
            component=int(j),
            area=t,
            chosen=int(positive[j]),
            stray=int(extra[j]),
            before=med(first),
            after=med(last),
            confidence=med(weight),
            distance=med(distance),
        )
        ans.append(info)
    if not ans:
        return [], None
    return ans, (scale, orig, second, weight, ids, small)


def _faces(p):
    faces = np.zeros_like(p.g, bool)
    h, w = faces.shape
    for v in p.portraits:
        x, y, r, d = v['face']
        faces[max(0, y) : min(h, d), max(0, x) : min(w, r)] = True
    return faces


def _feather(image, permitted, offset, stop):
    """Bound the new transition on a flat gradient, including in shadows.

    Work on the proposal, not on the image. An existing printed edge may close
    the boundary of the correction without pushing a neutral halo into it.
    """
    if not offset.size:
        return
    x, y, w, h = cv2.boundingRect(permitted.astype('uint8'))
    roi = np.s_[max(0, y - 3) : y + h + 3, max(0, x - 3) : x + w + 3]
    use = permitted[roi]
    magnitude = np.max(np.abs(offset), axis=1)
    limit = np.zeros_like(use, 'f')
    limit[use] = magnitude
    kernel = np.ones((3, 3), 'uint8')
    detail = cv2.morphologyEx(image[roi], cv2.MORPH_GRADIENT, kernel)
    edge = np.max(detail, axis=2) >= 18
    limit[edge] = 255
    for step in range(min(25, int(np.max(magnitude) // 10))):
        if step % 5 == 0:
            _poll(stop)
        cap = cv2.erode(limit, kernel) + 10.0
        cap[edge] = 255
        if not (cap < limit).any():
            break
        np.minimum(limit, cap, out=limit)
    offset *= np.minimum(1, limit[use] / np.maximum(0.0001, magnitude))[:, None]


def correct(p, image, current, alt, locked, stop=lambda: False, *, raw=None):
    """Only colours from corroborated, locally displaced regions. No new line work."""
    _poll(stop)
    if (
        image.shape != (*p.g.shape, 3)
        or image.dtype != np.uint8
        or locked.shape != p.g.shape
        or locked.dtype != np.bool_
        or current.shape != alt.shape
        or current.dtype != np.uint8
        or alt.dtype != np.uint8
        or current.ndim != 3
        or current.shape[2] != 3
        or (raw is not None and (raw.shape != current.shape or raw.dtype != np.uint8))
    ):
        raise ValueError('Неверные данные совмещения')
    if raw is None or min(raw.shape[:2]) < 96 or not p.layout.get('panels'):
        return image, dict(version=VERSION, status='unavailable', groups=[], changed=0, cases=0)
    entries, fields = proposals(p.g, current, alt, stop)
    report = dict(version=VERSION, status='no_evidence', cases=len(entries), groups=[], changed=0)
    if not entries:
        return image, report
    scale, orig, second, weight, ids, small = fields
    witness = _dye(raw, 3.8 * scale)
    selected = np.zeros_like(weight, 'f')
    for s in entries:
        x, t, r, d = s['at']
        area = np.s_[t:d, x:r]
        use = ids[area] == s['component']
        if (
            s['confidence'] < 0.2
            or s['after'] < 0.52
            or s['before'] > 0.40
            or s['distance'] < 18
            or s['area'] < max(360, round(0.0008 * ids.size))
            or s['stray'] < max(70, s['area'] * 0.11)
        ):
            continue
        expected = second[area][use]
        first = orig[area][use]
        direct = witness[area][use]
        same = np.linalg.norm(direct - expected, axis=1) < np.linalg.norm(direct - first, axis=1)
        if float(np.mean(same)) < 0.56:
            continue
        s['direct'] = round(float(np.mean(same)), 3)
        selected[area][use] = 1.0
        report['groups'].append(s)
    if not report['groups']:
        return image, report
    _poll(stop)
    cover = cv2.dilate(selected, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    cover = _blur(cover, 3.1 * scale)
    cover *= _ramp(weight, 0.002, 0.123) * _ramp(small, -0.32, -0.06)
    cover *= _ramp(_norm(orig - second), 2.0, 11.0)
    z = p.g.shape[::-1]
    strength = cv2.resize(cover, z)
    protected = locked | p.lock | _faces(p) | (p.g <= 48) | (p.claims != 0) | (p.owners != 0)
    protected |= (p.prior != 0) | ~np.isin(p.mat, [0, 1])
    # Enforce frame ownership even if a flow crosses an inset boundary.
    frame = sc._panels(p.g.shape, p.layout['panels'], z)
    # A dilated seed is not evidence in the next panel. Require local
    # displacement before feathering the pigment inside each panel.
    relevant = (selected > 0) & (np.max(cv2.absdiff(current, raw), axis=2) >= 6)
    owner = sc._panels(p.g.shape, p.layout['panels'], current.shape[1::-1])
    votes = np.bincount(owner[relevant], minlength=len(p.layout['panels']) + 1)
    votes[0] = 0
    boundary = sc._boundaries(frame)
    protected |= (votes[frame] < 16) | boundary

    # Do not reverse a warm pigment identified independently in both versions.
    def warm(img):
        return (img[:, :, 0].astype('i2') - img[:, :, 2] > 20) & (
            img[:, :, 0].astype('i2') - img[:, :, 1] > 4
        )

    protected |= (p.mat == 1) & warm(p.precise) & warm(p.context)
    # Attenuate the transfer on smooth boundaries of a material mask.
    # Only a printed stroke can naturally break the transition. A flat
    # grey shadow, an inset and a second actor need a gradual ramp.
    ink = (p.g <= 60) & ~boundary
    open_ = np.uint8(~(protected & ~ink))
    reach = cv2.distanceTransform(open_, cv2.DIST_L2, 3)
    strength *= _ramp(reach, 0.0, max(10, round(min(p.g.shape) * 0.009)))
    # Do not let any proposal drift onto the far side of the ink.
    permitted = (strength > 0.02) & ~protected
    if not permitted.any():
        return image, report
    _poll(stop)
    a = cv2.resize(orig, z)[permitted]
    b = cv2.resize(second, z)[permitted]
    u = image[permitted]
    y = ml.luma(image)
    tint = u.astype('f') - y[permitted, None]
    delta = b - a
    sm = np.sum(delta * delta, axis=1)
    agree = np.sum((tint - a) * delta, axis=1) / np.maximum(1.0, sm)
    alpha = strength[permitted] * _ramp(p.g[permitted].astype('f'), 60.0, 155.0)
    alpha *= _ramp(agree, -1.7, -0.44) * (1.0 - _ramp(agree, 0.73, 1.3))
    # Accept a correction to displaced warm colour over cooler paper. Avoid
    # reducing an artist's deliberate red or cyan lighting on other effects.
    skinlike = tint[:, 0] - tint[:, 2]
    donor = b[:, 0] - b[:, 2]
    old = a[:, 0] - a[:, 2]
    amount = alpha * (1.0 - _ramp(y[permitted], 238.0, 253.0))
    amount *= (
        _ramp(old - donor, 3.0, 22.0)
        * (1.0 - _ramp(donor, 0.0, 21.0))
        * _ramp(skinlike - donor, 7.0, 24.0)
    )
    out = image.copy()
    offset = (b * 1.12 - tint) * amount[:, None]
    _feather(image, permitted, offset, stop)
    count = surface_tint.transport(out, y, permitted, offset)
    if count:
        strength = np.max(cv2.absdiff(image, out), axis=2)
        report['visible'] = int(np.sum(strength >= 12))
        if report['visible'] < max(100, int(0.00015 * p.g.size)):
            report['status'] = 'too_faint'
            return image, report
        if not np.array_equal(ml.luma(out), y) or not np.array_equal(
            out[protected], image[protected]
        ):
            raise ValueError('Нарушена защита краёв')
        report.update(status='hypothesis', changed=count)
    return out, report
