"""Opt-in recovery of thin, dark pen strokes on a native MOSS image.

The scan supplies location and relative pressure only. Never resample a page,
replace paper, recolor a region, or restore type. All arrays are on one grid.
"""
import cv2
import numpy as np

from registration import gradients


VERSION = "selective-ink/1"
LIGHT = 228
_K3 = np.ones((3, 3), np.uint8)
_K5 = np.ones((5, 5), np.uint8)


def _ramp(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0, 1)


def _blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def _mean(x, side):
    return cv2.boxFilter(x, -1, (side, side))


def _valley(x, fine=False):
    """Minimum light on opposite sides in the best of 4 or 8 directions.

    A hard shadow edge alone is not ink. Both sides must be brighter.
    """
    offsets = ((0, 2), (2, 0), (2, 2), (2, -2)) if fine else (
        (0, 3), (1, 3), (2, 2), (3, 1), (3, 0), (3, -1), (2, -2), (1, -3))
    h, w = x.shape
    padded = cv2.copyMakeBorder(x, 3, 3, 3, 3, cv2.BORDER_REPLICATE)

    def at(j, i):
        return padded[3+j:3+j+h, 3+i:3+i+w]

    best = np.zeros_like(x)
    for j, i in offsets:
        np.maximum(best, np.minimum(at(j, i), at(-j, -i)), out=best)
    return np.maximum(best - x, 0)


def _geometry(scan, raw):
    """Compare signed gradients. Get the tangent from the scan structure tensor."""
    a, b = gradients(scan), gradients(raw)
    f = (a * a).sum(2)
    g = (b * b).sum(2)
    cross = (a * b).sum(2)
    if 2 * float(cross.sum()) < .14 * max(1., float(f.sum() + g.sum())):
        raise ValueError("Insufficient line agreement between scan and RAW")

    def agreement(side):
        energy = (_mean(f, side) + .012) * (_mean(g, side) + .012)
        return _mean(cross, side) / np.sqrt(energy)

    u = _mean(a[:, :, 0]**2 - a[:, :, 1]**2, 7)
    v = 2 * _mean(a[:, :, 0] * a[:, :, 1], 7)
    coherence = np.hypot(u, v) / (_mean(f, 7) + .04)
    nx, ny = cv2.polarToCart(np.ones_like(scan), cv2.phase(u, v) * .5)
    return coherence, agreement(5), agreement(15), -ny, nx


def _continuation(power, tx, ty):
    """Look along the stroke on both sides. Sample the evidence, never the art."""
    peak = cv2.dilate(power, _K3)
    h, w = peak.shape
    x = np.arange(w, dtype='f')[None, :]
    y = np.arange(h, dtype='f')[:, None]

    def at(distance):
        return cv2.remap(peak, x + tx * distance, y + ty * distance,
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    return (.62 * np.minimum(at(3), at(-3)) +
            .38 * np.minimum(at(5.5), at(-5.5)))


def _print_confidence(gray):
    # Alternating stipple and JPEG grain otherwise get copied into smooth shading.
    residue = np.abs(gray - _blur(gray, .70))
    noise = _mean(np.float32((residue > 9) & (residue < 38)), 19)
    flat = _mean(np.float32(residue < 3), 19)
    dots = _ramp(noise, .38, .54) * _ramp(.38 - flat, 0, .24)
    return (1 - dots) ** 1.35


def _competition(scan, raw):
    """Penalize a second line close to a displaced RAW feature."""
    ridge = _valley(scan, True)
    conflict = _valley(raw, True) - .32 * cv2.dilate(ridge, _K3) - .57 * ridge
    near = cv2.dilate(_ramp(conflict, 16, 46), np.ones((7, 7), np.uint8))

    def span(x):
        return cv2.dilate(x, _K3) - cv2.erode(x, _K3)

    unmatched = span(raw) - cv2.dilate(span(scan), _K3)
    other = _ramp(unmatched, 25, 69)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    far = _blur(cv2.dilate(other, disk), 1.3)
    # A distant strong edge in RAW alone may be the translated stroke.
    # A second edge already present in both inputs does not trigger this veto.
    distance = cv2.distanceTransform(np.uint8(unmatched < 77), cv2.DIST_L2, 5)
    return near, np.maximum(far, _ramp(18 - distance, 0, 4))


def _pressure(gray, tone):
    coherence, local, context, tx, ty = _geometry(gray, tone)
    scan, raw = _blur(gray, .46), _blur(tone, .46)
    depth, existing = _valley(scan), _valley(raw)
    pen = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    hat = cv2.morphologyEx(scan, cv2.MORPH_BLACKHAT, pen)
    detail = .5 * depth + .5 * np.minimum(hat, depth + 47)
    fraction = detail / (scan + detail + 4)
    present = _ramp(detail, 10, 57) * _ramp(189 - scan, 0, 100)
    run = _continuation(present, tx, ty)
    del tx, ty, hat, present

    # An aligned but weakened stroke can be strengthened. A truly missing
    # stroke needs a continuous tangent and a quiet area in the painted image.
    low = cv2.erode(raw, _K5)
    span = cv2.dilate(raw, _K5) - low
    gap = raw - low
    edge = (_ramp(local, .02, .57) * _ramp(existing, 0, 14) *
            (.78 + .22 * _ramp(context, .09, .62)))
    aligned = edge * (.27 + .73 * _ramp(54 - gap, 0, 38)) * (.69 + .31 * _ramp(run, 0, .50))
    quiet = _ramp(79 - span, 0, 43) * _ramp(52 - gap, 0, 31)
    length = (.1 + .9 * _ramp(run, .04, .57)) * _ramp(coherence, .22, .71)
    density = _mean(np.float32((depth > 33) & (gray < 165)), 15)
    sparse = 1 - .88 * _ramp(density, .14, .31)
    isolated = (.59 + .41 * _ramp(detail, 14, 99)) * (.36 + .64 * sparse)
    missing = quiet * length * (.16 + .84 * isolated)

    near, far = _competition(scan, raw)
    support = np.maximum(aligned, .95 * missing) * (1 - .91 * near)
    weight = np.maximum(.55 * support + .45 * _blur(support, .92),
                        .86 * _blur(cv2.dilate(support, _K3), 1.04))
    weight *= 1 - .86 * _ramp(gap, 16, 62)
    trust = np.maximum(_ramp(_blur(edge, .85), .03, .22), _ramp(local, .32, .76))
    weight *= 1 - far * (1 - trust)
    weight *= 1 - .78 * _ramp(gap, 9, 47) * (1 - _ramp(local, .42, .76))
    weight *= _ramp(detail, 6, 36) * _ramp(184 - scan, 0, 70)
    weight *= _ramp(coherence, .16, .51) * _print_confidence(gray)
    # Subtract ink already present in RAW instead of multiplying the two drawings.
    return np.maximum(0, fraction * (raw + existing) - existing) * weight


def _limit(pressure, tone, gray, protected):
    drop = .65 * pressure + .35 * _blur(pressure, .65)
    drop = np.minimum(drop, np.minimum(.69 * tone, 105))
    drop *= _ramp(tone, 11, 45) * _ramp(LIGHT - tone, 0, 24)
    drop = np.minimum(drop, np.maximum(0, tone - gray))
    drop[protected] = 0
    drop *= _ramp(_blur(drop, 1.3), .65, 3.8)
    drop[drop < 1.6] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.uint8(drop > 0), connectivity=8)
    keep = (stats[:, 4] >= 8) & (np.maximum(stats[:, 2], stats[:, 3]) >= 5)
    drop[~keep[labels]] = 0
    return drop


def restore(scan, raw, protected):
    """Return a new uint8 RGB array. Caller must supply a boolean guard mask.

    Use the original release scan and matching RGB RAW, not a translated
    or resized copy. Fail on insufficient registration instead of warping.
    """
    if (scan.dtype != np.uint8 or scan.ndim != 2 or min(scan.shape) < 96 or
            raw.dtype != np.uint8 or raw.shape != scan.shape + (3,) or
            protected.dtype != np.bool_ or protected.shape != scan.shape):
        raise ValueError("Expected native L scan, RGB RAW and a same-size boolean mask")
    gray = scan.astype('f')
    tone = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY).astype('f')
    if protected.all() or not (gray < tone).any():
        return raw.copy()
    drop = _limit(_pressure(gray, tone), tone, gray, protected)
    active = drop > 0
    page = raw.copy()
    # Only reduce chroma when darkening the pen itself. Scale all deviations
    # from neutral together, staying inside the gamut without clipping one hue.
    light = tone[active]
    amount = drop[active]
    pixels = raw[active].astype('f')
    room = np.maximum(.01, light - pixels.min(1))
    fade = np.maximum(.58 * amount / light, 1 - (light - amount) / room)
    pixels -= amount[:, None] + (pixels - light[:, None]) * fade[:, None]
    page[active] = np.rint(pixels).clip(0, 255).astype(np.uint8)
    return page
