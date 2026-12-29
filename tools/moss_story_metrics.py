"""Diagnostics for predefined, half-size scan regions. Never estimate canonical colour."""
import itertools
import math
import numpy as np


def chroma(rgb):
    """sRGB to CIE 1976 a*,b* under D65, ignoring luminance."""
    v = np.asarray(rgb, dtype=np.float64) / 255.
    if v.shape[-1] != 3 or not np.isfinite(v).all() or np.any((v < 0) | (v > 1)):
        raise ValueError('Expected sRGB components')
    linear = np.where(v <= .04045, v/12.92, ((v+.055)/1.055)**2.4)
    xyz = linear @ np.array([[.4124564, .2126729, .0193339],
                             [.3575761, .7151522, .1191920],
                             [.1804375, .0721750, .9503041]])
    x = xyz / np.array([.95047, 1., 1.08883])
    d = 6 / 29
    x = np.where(x > d**3, np.cbrt(x), x/(3*d*d) + 4/29)
    return np.stack((500*(x[..., 0]-x[..., 1]), 200*(x[..., 1]-x[..., 2])), axis=-1)


def edges(grey, rgb):
    """Mean absolute error of signed luma differences at strong source transitions."""
    y = np.asarray(rgb, dtype='f') @ np.array([.299, .587, .114], dtype='f')
    total, count = 0., 0
    for axis in (0, 1):
        orig = np.diff(grey.astype('f'), axis=axis)
        hard = np.abs(orig) >= 90
        count += int(hard.sum())
        total += float(np.abs((np.diff(y, axis=axis) - orig)[hard]).sum(dtype='d'))
    return round(total/count, 3) if count else None


def continuity(grey, rgb, box, target):
    """Track a patch across a chapter on a separate quarter-scale annotation grid."""
    x, y, x1, y1 = [v*4 for v in box]
    h, w = grey.shape
    if (rgb.shape != grey.shape+(3,) or not (0 <= x < x1 <= w and 0 <= y < y1 <= h)
            or not all(type(v) is int for v in box)):
        raise ValueError('Invalid continuity window')
    keep = grey[y:y1, x:x1] > 8
    pixels = rgb[y:y1, x:x1][keep]
    if not len(pixels):
        raise ValueError('Empty continuity window')
    ab = np.median(chroma(pixels), axis=0)
    goal = chroma(list(bytes.fromhex(target[1:])))
    angle = math.degrees(math.atan2(ab[1], ab[0])) % 360
    ref = math.degrees(math.atan2(goal[1], goal[0])) % 360
    delta = abs((angle-ref+180) % 360 - 180)
    strength = float(np.linalg.norm(ab))
    return dict(xy=[(x+x1)//2, (y+y1)//2], actual='#%02x%02x%02x' %
                tuple(int(v) for v in np.median(pixels, axis=0)),
                ab=[round(float(t), 2) for t in ab], distance=round(float(np.linalg.norm(ab-goal)), 2),
                angle=round(delta, 2), strength=round(strength, 2),
                hit=bool(delta <= 45 and strength >= 6) if np.linalg.norm(goal) >= 6 else None)


def measure(grey, rgb, regions, groups):
    if (grey.ndim != 2 or rgb.shape != grey.shape + (3,)
            or grey.dtype != np.uint8 or rgb.dtype != np.uint8 or not regions):
        raise ValueError('Native greyscale scan, RGB output and regions required')
    h, w = grey.shape
    samples, colors = [], {}
    for key, name, target, box in regions:
        x0, y0, x1, y1 = [v*2 for v in box]
        if (key in colors or not all(type(v) is int for v in box)
                or not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h)):
            raise ValueError('Missing or duplicated region')
        mask = grey[y0:y1, x0:x1] > 8
        pixels = rgb[y0:y1, x0:x1][mask]
        if not pixels.size:
            raise ValueError('No non-ink samples for ' + key)
        actual = np.median(chroma(pixels), axis=0)
        if len(target) != 7 or target[0] != '#':
            raise ValueError('Use #RRGGBB')
        goal = chroma(list(bytes.fromhex(target[1:])))
        a, b = map(float, (np.linalg.norm(actual), np.linalg.norm(goal)))
        if b < 6:
            raise ValueError('Neutral targets need a different test')
        angle = math.degrees(math.acos(np.clip(float(actual @ goal) / (a*b), -1, 1))) if a > 0 else 180.
        colors[key] = actual
        samples.append(dict(id=key, name=name, target=target, actual='#%02x%02x%02x' %
                            tuple(int(v) for v in np.median(pixels, axis=0)),
                            pixels=len(pixels), chroma=round(a, 2), angle=round(angle, 2),
                            distance=round(float(np.linalg.norm(actual-goal)), 2),
                            hit=bool(a >= 6 and angle <= 45)))
    repeat = []
    for group in groups:
        if len(set(group)) != len(group) or len(group) < 2:
            raise ValueError('Repeat groups need different regions')
        offsets = [np.linalg.norm(colors[i] - colors[j]) for i, j in itertools.combinations(group, 2)]
        repeat.append(dict(ids=group, distance=round(float(np.mean(offsets)), 2)))
    return dict(hits=sum(t['hit'] for t in samples), n=len(samples),
                distance=round(float(np.mean([t['distance'] for t in samples])), 2),
                edges=edges(grey, rgb), regions=samples, consistency=repeat)
