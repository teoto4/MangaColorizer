"""Read the interior and fringe of a surface from the ink of the original.

Numbers are temporary component labels, not identities or reading order.
When fronts meet at a gap, leaving the disputed pixel out makes the
assignment independent of which label was discovered first.
"""

import cv2
import numpy as np
from . import press_chroma as color, press_pigment as pg


def ramp(x, a, b):
    return np.clip((x - a) / (b - a), 0.0, 1.0)


def unit(v):
    return v / np.maximum(0.01, color.norm(v)[..., None])


def describe(v, minimum=4.0):
    c = color.norm(v)
    use = c > minimum
    med = np.median(v, 0)
    axis = unit(med)
    coherence = float(np.mean(unit(v[use]) @ axis)) if use.any() else 0.0
    return axis, float(color.norm(med)), float(np.mean(use)), coherence


def rivals(p, idx, axis, ok):
    # A *local* disagreement in material is significant. The overall hue of a
    # whole object may differ between the independent palette estimates.
    a = color.lab(p.context[idx])[:, 1:]
    b = color.lab(p.precise[idx])[:, 1:]
    strong = (color.norm(a) > 12) & (color.norm(b) > 12)
    u = unit(a)
    v = unit(b)
    agree = strong & ((u * v).sum(1) > 0.83)
    if axis is not None:
        agree &= ((u @ axis) < 0.55) & ((v @ axis) < 0.55)
    if not agree.any():
        return agree

    def unusual(t, direction):
        center = np.median(t[ok], axis=0)
        if color.norm(center) < 6.0:
            return np.ones(len(t), bool)
        return direction @ unit(center) < 0.56

    return agree & unusual(a, u) & unusual(b, v)


def cells(g, stop, *, pigment=False):
    """Two scales. Small pale accents require cleaner original paper."""
    pg._poll(stop)
    r = float(np.clip(min(g.shape) / 620, 1.51, 3.8))
    floor, minimum, span, maximum = (
        (169, 50, 4, min(45000, g.size * 0.05))
        if pigment
        else (139, 270, 7, min(95000, g.size * 0.068))
    )
    margin = max(4, r + 1) if pigment else 4
    h, w = g.shape
    L, stats, inner = split_regions(g, floor, r, stop)
    for i in np.flatnonzero((stats[:, 4] >= minimum) & (stats[:, 4] <= maximum)):
        if not i:
            continue
        x, y, a, b, size = map(int, stats[i])
        if (
            min(x, y, w - x - a, h - y - b) <= margin
            or min(a, b) < span
            or max(a, b) > min(h, w) * 0.72
        ):
            continue
        if a * b > 14 * size:
            continue
        pg._poll(stop)
        yy, xx = np.where(L[y - 4 : y + b + 4, x - 4 : x + a + 4] == i)
        yy += y - 4
        xx += x - 4
        idx = (yy, xx)
        yield int(i), idx, inner[idx], [x, y, x + a, y + b]


def split_regions(g, level, r, stop):
    air = (g >= level).astype("u1")
    core = cv2.distanceTransform(air, cv2.DIST_L2, 5) > r
    pg._poll(stop)
    n, L, stats, _ = cv2.connectedComponentsWithStats(core.astype("u1"), connectivity=4)
    if n > 100000:
        raise ValueError("Слишком много участков рисунка")
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for _ in range(int(np.ceil(r))):
        pg._poll(stop)
        ids = L.astype("f")
        high = cv2.dilate(ids, cross)
        ids[ids == 0] = 1e8
        low = cv2.erode(ids, cross)
        pick = (L == 0) & (air > 0) & (low == high)
        L[pick] = high[pick].astype("i")
    return L, stats, core


def _raised_band(scan, rim):
    """Thin ink can be antialiased. Compare against its own local paper."""
    outer = scan[(rim >= 3.5) & (rim < 5.5)]
    if not outer.size:
        return False
    background = np.median(outer)
    for radius in (1, 2):
        band = scan[(rim >= radius - 0.5) & (rim < radius + 0.5)]
        if band.size and np.mean(band >= 224) >= 0.20 and np.median(band) >= background + 18:
            return True
    return False


def outlined_marks(g, stop):
    # Thick isolated ink surrounded by a narrow white keyline. This includes
    # hand-lettered sound effects outside all known speech balloon rectangles.
    pg._poll(stop)
    h, w = g.shape
    scale = float(np.clip(min(g.shape) / 1250.0, 0.6, 2.4))
    open_ = np.uint8(g < 99)
    # Estimate component density before allocating the full statistics on
    # a pathological alternating scan. Every island has at least one run.
    if cv2.countNonZero(open_[:, 1:] & (1 - open_[:, :-1])) > 750000:
        raise ValueError("Слишком много штрихов")
    n, L, stats, _ = cv2.connectedComponentsWithStats(open_, connectivity=8)
    if n > 175000:
        raise ValueError("Слишком много участков туши")
    d = cv2.distanceTransform(open_, cv2.DIST_L2, 5)
    counts = np.bincount(L[d > max(1.9, 3.55 * scale)], minlength=n)
    fine = np.bincount(L[d > 1.9], minlength=n)
    del open_, d
    avoid = np.zeros_like(g, bool)
    report = []
    side = int(np.ceil(9 * scale))
    for label in np.flatnonzero(fine >= 21):
        if not label:
            continue
        x, y, a, b, size = map(int, stats[label])
        large = (
            size >= 272 * scale * scale
            and max(a, b) >= 46 * scale
            and counts[label] >= max(21, 46 * scale * scale)
        )
        local = (
            scale if large else min(scale, max(0.60, min(np.sqrt(size / 500.0), max(a, b) / 50.0)))
        )
        if a > 0.7 * w or b > 0.7 * h:
            continue
        normal = (
            size >= 272 * local * local
            and max(a, b) >= 46 * local
            and (large or (local < scale and fine[label] >= 0.15 * size))
        )
        small = 78 <= size <= 2200 and 23 <= max(a, b) <= 135 and fine[label] >= 0.15 * size
        if not normal and not small:
            continue
        if a * b > 33 * size:
            continue
        pg._poll(stop)
        crop = np.s_[max(0, y - side) : y + b + side, max(0, x - side) : x + a + side]
        seed = L[crop] == label
        rim = cv2.distanceTransform((~seed).astype("u1"), cv2.DIST_L2, 5)
        white = g[crop] >= 224

        def paper(offset):
            at = (rim >= max(1.35, local * (offset - 0.45))) & (
                rim < max(2.42, local * (offset + 0.55))
            )
            return np.mean(white[at]) if at.any() else 0.0

        band = min(paper(2.0), paper(3.0))
        if band < 0.86 or not normal:
            if small and _raised_band(g[crop], rim):
                avoid[crop] |= rim <= 3.5
                report.append(dict(box=[x, y, x + a, y + b], radius=3.5, ink=int(size), thin=True))
            continue
        border = 3
        while border < 6 and paper(border + 1.0) > 0.82:
            border += 1
        # Large islands on unprinted paper often encompass a complete figure.
        if border >= 6 and (not large or size > g.size * 0.005 or counts[label] < 0.12 * size):
            continue
        # A plain fold in a bright garment is not an outlined character.
        # Freezing a uniform neighbourhood creates an artificial white halo.
        if border >= 6 and small:
            outer = g[crop][(rim >= 4.5) & (rim < 5.5)]
            inner = g[crop][(rim >= 1.5) & (rim < 2.5)]
            if outer.size and inner.size and np.median(inner) < np.median(outer) + 12:
                continue
        protect = rim <= (border + 2.0) * local
        avoid[crop] |= protect
        report.append(dict(box=[x, y, x + a, y + b], radius=border, ink=int(size)))
    return avoid, report


def boundaries(p, field, held):
    g = p.g
    regions = pg.sc._panels(g.shape, p.layout["panels"], g.shape[::-1])
    protected = (regions == 0) | pg.sc._boundaries(regions)
    veto = (field >= 0.22) | ((field >= 0.10) & ((p.mat == 1) | (p.prior == 1)))
    allowed = (p.mat == 1) | (p.mat == 3) | (p.mat == 10) | (p.mat == 0)
    prior = (p.prior == 1) | (p.prior == 3) | (p.prior == 10) | (p.prior == 0)
    return regions, held | p.lock | veto | ~allowed | ~prior | protected


def in_view(p, idx, held, regions):
    keep = ~held[idx]
    if not np.any(keep):
        return False
    ids = regions[idx][keep]
    if ids.min() != ids.max():
        return False
    a = p.owners[idx][keep]
    b = p.claims[idx][keep]
    key = max(a.max(), b.max())
    return not (np.any((a != 0) & (a != key)) or np.any((b != 0) & (b != key)))
