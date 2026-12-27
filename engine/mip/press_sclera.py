"""Check coloured halos in bright eye whites, separately from iris matching.

Only paired, registered aperture maps from the active run are eligible. Require
ink evidence for the iris contour even for the more tolerant initial centre.
Overlapping sites abstain together. Never raise brightness or invent an iris hue.
"""

from types import SimpleNamespace
import cv2
import numpy as np
from . import iris_regions as ir, moss_light as ml, surface_tint as st
from .press_light import ramp


def scores(site, maps, shape):
    wm = ir._window(site, 34)
    wl = ir._window(site, 56)
    a, b, aperture = [
        cv2.remap(field, uv, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
        for field, uv in zip(maps, (wm, wl, wl))
    ]
    native = ir.native(site, [a, b, aperture], shape)
    return native


def grow(field, center, limit):
    n, ix, stats, _ = cv2.connectedComponentsWithStats(field.astype('uint8'), 8)
    near = ix[center]
    hist = np.bincount(near, minlength=n)
    valid = (hist >= limit) & (stats[:, 4] >= limit)
    valid[0] = False
    return valid[ix]


def locus(site, maps, shape):
    if site['peak'] < 0.31:
        return
    geo = scores(site, maps, shape)
    if not geo:
        return
    box, (a, b, aperture) = geo
    s = min(a.shape)
    if s < 18:
        return
    y, x = np.indices(a.shape, dtype='f')
    radius = ((x - (a.shape[1] - 1) * 0.5) ** 2 + (y - (a.shape[0] - 1) * 0.5) ** 2) ** 0.5
    avg = (a + b) * 0.5
    inner = (radius < s * 0.18) & (aperture > 0.46)
    if not inner.any() or np.max(np.minimum(a, b)[inner]) < 0.52:
        return
    akey = grow((a > 0.41) & (aperture > 0.31), inner, max(3, a.size * 0.002))
    bkey = grow((b > 0.41) & (aperture > 0.31), inner, max(3, a.size * 0.002))
    if min(akey.sum(), bkey.sum()) < a.size * 0.005:
        return
    overlap = (akey & bkey).sum() / (akey | bkey).sum()
    if overlap < 0.45:
        return
    core = grow((avg > 0.41) & (aperture > 0.29), inner, max(4, a.size * 0.003))
    fill = int(core.sum())
    if fill < 10 or fill > 0.17 * a.size:
        return
    pad = max(0.8, round(s * 0.042))
    distance = cv2.distanceTransform((~core).astype('uint8'), cv2.DIST_L2, 5)
    extent = distance > pad
    return SimpleNamespace(
        box=box,
        s=s,
        core=core,
        extent=extent,
        aperture=aperture,
        distance=distance,
        radius=radius,
        avg=avg,
        pad=pad,
    )


def dark_ring(gray, item):
    n, tags, areas, _ = cv2.connectedComponentsWithStats(np.uint8(gray < 156))
    counts = np.bincount(tags[item.distance < 3], minlength=n)
    strong = (
        (counts >= np.maximum(4, 0.59 * areas[:, 4]))
        & (areas[:, 2] < item.s * 0.53)
        & (areas[:, 3] < item.s * 0.56)
    )
    strong[0] = False
    if not np.any(strong):
        return None
    seeds = strong[tags]
    if seeds.sum() < item.core.sum() * 0.14:
        return None
    pts = np.vstack(np.nonzero(seeds | item.core))[::-1].T.copy().astype('int32')
    hull = cv2.convexHull(pts)
    shape = np.zeros_like(gray, 'uint8')
    cv2.fillConvexPoly(shape, hull, 1)
    if shape.sum() > 0.21 * gray.size:
        return None
    item.distance = cv2.distanceTransform(np.uint8(shape == 0), cv2.DIST_L2, 5)
    item.pad = 2.1
    item.extent = item.distance > item.pad
    other = (gray < 138) & ~seeds
    boundary = cv2.distanceTransform(np.uint8(~other), cv2.DIST_L2, 5)
    item.extent &= boundary > 1.95
    return True


def neutral(p, img, site, maps):
    item = locus(site, maps, p.g.shape)
    if not item:
        return
    closed = dark_ring(p.g[item.box], item)
    if not closed:
        if site['peak'] < 0.45:
            return
        # The iris can be connected to the upper lashes. Guard the local ring and
        # attached ink near it; avoid using connected skin as an eye.
        g = p.g[item.box]
        solid = (g < 163) & (item.distance <= max(2.6, 0.049 * item.s))
        if (solid & item.core).sum() < 0.19 * item.core.sum():
            return
        edge = solid | item.core
        near = (np.maximum(item.avg, item.aperture * 0.37) > 0.31) & (item.distance < 2)
        edge |= near
        pts = np.vstack(np.nonzero(edge))[::-1].T.copy().astype('int32')
        hull = cv2.convexHull(pts)
        shape = np.zeros_like(g, 'uint8')
        cv2.fillConvexPoly(shape, hull, 1)
        edge = shape > 0
        item.distance = cv2.distanceTransform(np.uint8(~edge), cv2.DIST_L2, 5)
        item.pad = 1.6
        item.extent = item.distance > item.pad
        walls = cv2.distanceTransform(np.uint8(g >= 141), cv2.DIST_L2, 5)
        item.extent &= walls > 1
        item.extent &= item.aperture > 0.23
        if edge.sum() > 0.29 * edge.size:
            return
    patch = img[item.box]
    g = p.g[item.box]
    u = ml.luma(patch)
    lab = cv2.cvtColor(patch.astype('f') / 255, cv2.COLOR_RGB2LAB)
    x, y = lab[:, :, 1], lab[:, :, 2]
    a = item.aperture
    light = (g > 161) & (u > 147) & ~p.lock[item.box]
    nonwarm = (x < -8.0) | ((y > 17) & (x < 5.0)) | ((y < -20.0) & (x < 14.0))
    hi = 19.0
    ap = 0.35
    size = item.core.sum()
    tint = np.hypot(x, y)
    bright = (g > 196) & (u > 169)
    start = (a > ap) & nonwarm & (tint > hi) & item.extent & bright & light
    if closed:
        start = (a > 0.25) & nonwarm & (tint > 18) & item.extent & bright & light
        if start.sum() < max(16.0, size * 0.33, item.s**2 * 0.016):
            return
    else:
        flat = light & item.extent
        rare = (x < -12) | ((y < -21) & (x < 9))
        gold = (x <= 3) & (y > 24)
        d = lab[:, :, 1:]
        fringe = (g > 136) & (u > 115) & (a < 0.32) & (item.distance > 2.8)
        if fringe.sum() < 32:
            return
        tone = np.median(d[fringe], axis=0)
        divergence = np.linalg.norm(d - tone, axis=2)
        gate = rare & (divergence > 26)
        if tone[1] < 16 and abs(tone[0]) < 25:
            gate |= gold & (divergence > 27)
        if (start & gate).sum() < max(10.0, size * 0.085, item.s**2 * 0.005):
            return
        start &= gate
        if not flat.any():
            return
    if np.percentile(tint[start], 85) < 23:
        return
    possible = (
        (tint > 6)
        & light
        & item.extent
        & (a > 0.06)
        & ((x < 3) | ((x < 10) & (y > 9)) | (y < -12.0))
    )
    if not closed:
        v = np.median(d[start], axis=0)
        n = np.linalg.norm(v)
        if n < 12:
            return
        sim = (d @ v) / np.maximum(1.0, tint * n)
        agree = (sim > 0.78) & (tint >= 11) & (divergence > 19)
        possible &= agree
    support = grow(possible, start, max(8, size * 0.16) if closed else max(5, size * 0.048))
    if support.sum() < (max(20, size * 0.48) if closed else max(12, size * 0.11)):
        return
    dist = cv2.distanceTransform(np.uint8(~support), cv2.DIST_L2, 5)
    gate = ramp(a, 0.025, 0.19) * ramp(item.distance, item.pad, item.pad + 1.35)
    mask = (dist < 2.2) & (a > 0.05) & light & item.extent & (tint > 4)
    if not closed:
        factor = ramp(sim, 0.67, 0.91) * ramp(divergence, 14, 25) * ramp(tint, 7, 15)
        gate *= factor
    gate *= ramp(g.astype('f'), 176, 206) * ramp(u, 147, 189)
    gate *= 1.0 - ramp(dist, 0, 2.4)
    gate *= 1.0 - ramp(item.radius, 0.47 * item.s, 0.53 * item.s)
    alpha = np.maximum(0.0, 1.0 - 3.75 / np.maximum(tint, 1)) * gate
    use = mask & (alpha > 0.01)
    if not use.any():
        return
    offset = -(patch[use].astype('f') - u[use][:, None]) * alpha[use, None]
    result = patch.copy()
    change = st.transport(result, u, use, offset)
    label = dict(
        roi=[item.box[1].start, item.box[0].start, item.box[1].stop, item.box[0].stop],
        peak=round(site['peak'], 3),
        core=int(size),
        bright=int(start.sum()),
        spot=int(support.sum()),
        pixels=change,
    )
    return item.box, result, dict(label, closed=bool(closed)), item.distance <= item.pad


def clean(page, pairs):
    """Return optional corrected base, exact footprint, and the iris exclusion zone."""
    initial = page.candidate
    pending = []
    protected = np.zeros_like(page.g, bool)
    overlap = np.zeros_like(page.g, 'uint16')
    for site, fields in pairs:
        credible = ir.regions(site, fields)
        native = ir.native(site, credible, page.g.shape) if credible is not None else None
        if native is not None:
            hit, (dot, _, _, lid) = native
            protected[hit] |= (dot > 0.36) & (lid > 0.46)
            overlap[hit] += 1
        item = neutral(page, initial, site, fields)
        if item is None:
            continue
        box, patch, log, ring = item
        if native is None:
            overlap[box] += 1
        pending.append((site['id'], box, patch, log, ring))
    out = initial
    events = []
    for key, box, patch, log, ring in pending:
        if np.max(overlap[box]) > 1 or not log['pixels']:
            continue
        if np.any(protected[box] & np.any(initial[box] != patch, axis=2)):
            continue
        if out is initial:
            out = initial.copy()
        out[box] = patch
        protected[box] |= ring | np.any(initial[box] != patch, axis=2)
        events.append(dict(id=key, **log))
    if events and (
        not np.array_equal(ml.luma(initial), ml.luma(out))
        or not np.array_equal(initial[page.lock], out[page.lock])
    ):
        raise ValueError('Нарушена защита при проверке белков глаз')
    return out, protected, events
