"""CPU-only study. Print color from a registered MOSS donor on a native scan.

Luminance detail comes from the paper. Do not copy donor outlines, warp the scan,
or change an edition. A separate exact-luma control demonstrates the gamut cost.
"""
import cv2
import numpy as np
import registration

from .ink_restore import _print_confidence, _valley

VERSION = "ink-color/1"
_K3 = np.ones((3, 3), np.uint8)
_K5 = np.ones((5, 5), np.uint8)


def _ramp(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0, 1)


def _blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def _guided(guide, value, radius, sigma, weight):
    """Weighted local affine fit. Evaluate on scan values rather than donor edges."""
    size = 2 * radius + 1

    def mean(x):
        return cv2.boxFilter(x, -1, (size, size))

    area = mean(weight)
    mid = mean(guide * weight) / area
    spread = np.maximum(0, mean(guide * guide * weight) / area - mid * mid)
    if value.ndim == 3:
        area, weight, mid, guide, spread = (a[..., None] for a in (area, weight, mid, guide, spread))
    avg = mean(value * weight) / area
    slope = (mean(guide * value * weight) / area - mid * avg) / (spread + sigma * sigma)
    return mean(slope) * guide + mean(avg - mid * slope)


def _grade(scan, region):
    """Fit a smooth printed gradient. Return None for a textured or curved patch."""
    ys, xs = np.nonzero(region)
    step = max(1, len(xs) // 4096)
    y, x = ys[::step], xs[::step]
    coords = np.column_stack((x, y, np.ones_like(x)))
    a, b, c = np.linalg.lstsq(coords, scan[y, x], rcond=None)[0]
    if np.percentile(np.abs(a*x + b*y + c - scan[y, x]), 90) > 2.8:
        return None
    h, w = scan.shape
    return (np.arange(w, dtype='f')[None, :] * float(a) +
            np.arange(h, dtype='f')[:, None] * float(b) + float(c))


def _continue_color(scan, donor, protected):
    """One print gradient may be split into painted and paper-white by a redraw.

    Require agreement of the *colored* pixels. Never propagate between scenes or
    out of a region through a strong line. A thin hatch can split a single tone.
    """
    span = cv2.dilate(scan, _K5) - cv2.erode(scan, _K5)
    quiet = (scan > 187) & (scan < 252) & (span < 9) & ~protected
    _, labels, stats, _ = cv2.connectedComponentsWithStats(quiet.astype('uint8'), connectivity=8)
    y = cv2.cvtColor(donor, cv2.COLOR_RGB2GRAY).astype('f')
    c = np.ptp(donor, axis=2)
    result = donor.copy()
    mask = np.zeros_like(scan, dtype=bool)
    for k in np.flatnonzero(stats[:, 4] >= scan.size * .008):
        if not k or min(stats[k, 2:4]) < 65:
            continue
        region = labels == k
        low, high = np.percentile(scan[region], (4, 96))
        tones = y[region]
        if high-low < 8 or (tones > 242).mean() < .27 or (tones < 157).mean() < .055:
            continue
        painted = region & (c >= max(28, np.percentile(c[region], 94))) & (y > 55)
        if painted.sum() < .021 * len(tones):
            continue
        samples = donor[painted] - y[painted, None]
        key = np.median(samples, axis=0)
        cos = samples @ key / np.maximum(.001, np.linalg.norm(samples, axis=1)*np.linalg.norm(key))
        if (cos > .95).mean() < .90:
            continue
        plane = _grade(scan, region)
        if plane is None:
            continue
        agree = (np.abs(scan - plane) < 4) & ~protected & (scan < 252)
        # Reconnect only through thin hatching where the far surface is still
        # unpainted, follows the same gradient and lacks a separate border.
        near = cv2.dilate(region.astype('uint8'), np.ones((23, 23), np.uint8))
        for peer in np.unique(labels[agree & (near > 0) & (y > 242)]):
            if not peer or peer == k or stats[peer, 4] > .2 * len(tones):
                continue
            extra = labels == peer
            if (agree[extra] & (y[extra] > 232)).mean() < .92:
                continue
            # A broad ink border rules out joining even identical tones.
            gap = cv2.dilate(extra.astype('uint8'), np.ones((23, 23), np.uint8)) & near
            if gap.sum() >= 60 and (scan[gap > 0] < 65).mean() < .12:
                region |= extra
        seed = region.astype('uint8')
        for _ in range(10):
            seed = cv2.dilate(seed, _K3) & agree
        inside = (cv2.dilate(seed, _K5) > 0) & ~protected
        if not inside.any():
            continue
        # The scan specifies the direction of light, the donor its hue.
        t = _ramp(plane[inside], low - .04*(high-low), high + .1*(high-low))
        center = np.clip(np.median(y[painted]), 130, 179)
        level = np.clip(center - 45 + 90*t, 88, 220)
        level += np.clip((y[inside] - _blur(y, 9)[inside])*.16, -11, 11)
        tone = level[:, None] + key * (1.-.26*t[:, None])
        result[inside] = np.clip(np.rint(tone), 0, 255).astype('uint8')
        mask |= inside
    return result, mask


def _light(gray, y, ink, weights, blocked):
    # Transport soft lighting, attenuate the contribution of displaced lines,
    # and keep the pressure and position of original dark strokes.
    shift = _guided(gray, y-gray, 5, 38, weights)
    value = gray + shift * (1 - .98*ink)
    spread = cv2.dilate(gray, _K5) - cv2.erode(gray, _K5)
    flat = 1 - _ramp(spread, 7, 35)
    gleam = y - _blur(y, 2.4)
    value += np.maximum(gleam, 0) * (.15+.65*flat) * _ramp(y, 110, 220) * (1-ink)
    # Highlights painted on deep black fills have no original print detail.
    value += (.72 * flat * (1 - _ramp(gray, 13, 61)) * (1 - ink) *
              np.clip(y-value, -14, 52))
    tip = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    peak = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, tip)
    white = _ramp(gray, 198, 254) * _ramp(peak, 13, 99) * _ramp(y, 65, 215)
    value += .84 * white * np.maximum(0, gray-value)
    bias = _blur(np.where(blocked, 0, y-value), 9)
    value += np.clip(bias, 0, 18) * (1-ink) * _ramp(255-value, 1, 25)
    # Keep drawn contours and reduce screen dots that would otherwise be
    # printed a second time on top of the shading already supplied by MOSS.
    dots = _blur(1 - _print_confidence(gray), 1.1)
    high = value - _blur(value, .88)
    contour = _blur(gray, 1.1)
    edge = cv2.dilate(contour, _K3) - cv2.erode(contour, _K3)
    damping = .68 * dots * (1 - .86*_ramp(edge, 15, 68)) * (1 - .64*_ramp(np.abs(high), 45, 108))
    return np.clip(value - high * damping, 0, 255)


def _gamut(y, chroma):
    """Scale both chroma axes together to fit RGB at the selected luminance."""
    high = (255-y) / np.maximum(.001, chroma.max(axis=2))
    low = y / np.maximum(.001, -chroma.min(axis=2))
    amount = np.minimum(1, np.minimum(high, low))
    out = y[..., None] + amount[..., None]*chroma
    return np.clip(np.rint(out), 0, 255).astype('uint8')


def transfer(scan, raw, protected, *, light=True, continuity=True):
    """Return RGB, evidence mask for extended colors and registration statistics."""
    if (scan.dtype != np.uint8 or raw.dtype != np.uint8 or scan.ndim != 2 or
            min(scan.shape) < 96 or raw.shape != scan.shape + (3,) or
            protected.dtype != np.bool_ or protected.shape != scan.shape):
        raise ValueError("Expected registered L, RGB and a boolean protection mask")
    score = registration.match_score(scan, raw)
    if score < .25:
        raise ValueError("Wrong page or insufficient geometric agreement")
    donor = registration.register(scan, raw, local=True)
    after = registration.match_score(scan, donor)
    if after <= score + .004:
        donor = raw
    info = dict(before=score, candidate=after, aligned=donor is not raw)
    extended = np.zeros_like(protected)
    if light and continuity:
        donor, extended = _continue_color(scan, donor, protected)
    gray = scan.astype('f')
    color = donor.astype('f')
    y = cv2.cvtColor(color, cv2.COLOR_RGB2GRAY)
    ink = _ramp(_valley(gray), 10, 75) * _ramp(180-gray, 0, 110)
    outlines = _ramp(_valley(y), 12, 78)
    weight = .045 + .955*(1-outlines)*(1-ink)
    chroma = _guided(gray, color-y[..., None], 2, 33, weight)
    value = _light(gray, y, ink, weight, protected) if light else gray
    out = _gamut(value, chroma * (1.034 if light else 1.))
    out[protected] = scan[protected, None]
    return out, extended, info
