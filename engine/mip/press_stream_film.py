"""Photometric support for a transparent film inside a verified channel.

Input is one original 8-bit scan and the three aligned rough binary masks.
No painting, model calls, panel coordinates or external labels are involved.
"""

from __future__ import annotations

import cv2
import numpy as np
from . import press_stream_rims as rims


F = np.float32
U = np.uint8
CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def _smoothstep(a, b, x):
    t = np.clip((x - a) / np.maximum(0.001, b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _distance(mask):
    return cv2.distanceTransform(mask.astype(U), cv2.DIST_L2, 5)


def _corridor(g, masks, traces):
    # The upstream detector samples parallel cross-sections. Reuse its observed
    # positions, without straightening or resampling the original grayscale.
    left = traces["l_xy"].astype("d")
    r = traces["r_xy"].astype("d")
    if len(left) < 3:
        return
    across = (r - left).mean(axis=0)
    across /= max(np.linalg.norm(across), 1.0e-6)
    along = np.array([-across[1], across[0]])
    t = ((left + r) * 0.5) @ along
    if t[-1] < t[0]:
        t = -t
        along = -along
    if np.min(np.diff(t)) <= 0.0 or np.min((r - left) @ across) <= 0.0:
        return

    xy = np.vstack([left, r])
    pad = max(5, int(np.ceil(0.15 * np.median(traces["width"]))))
    start = np.maximum(0, np.floor(xy.min(axis=0)).astype(int) - pad)
    stop = np.minimum(g.shape[::-1], np.ceil(xy.max(axis=0)).astype(int) + pad + 1)
    x, y = start
    u, v = stop
    crop = np.s_[y:v, x:u]
    gx = np.arange(x, u, dtype="d")[None, :]
    gy = np.arange(y, v, dtype="d")[:, None]
    line = gx * along[0] + gy * along[1]
    trans = gx * across[0] + gy * across[1]
    lo = np.interp(line, t, left @ across)
    hi = np.interp(line, t, r @ across)
    width = np.interp(line, t, traces["width"]).astype(F)
    idx = np.clip(np.searchsorted(t, line), 1, len(t) - 1)
    consecutive = traces["row"][idx] - traces["row"][idx - 1] == 1
    inside = (line > t[0]) & (line < t[-1]) & (trans > lo) & (trans < hi) & consecutive
    for m in masks:
        inside &= m[crop] != 0
    depth = _distance(inside)
    # Both transverse rims and the endpoints are protected. The ramp is measured
    # in local widths, with a lower limit set by pixel sampling.
    # Distance-to-background counts pixel centers. Reserve half a pixel for
    # the contour's unknown subpixel location as well as a visible rim.
    margin = 0.5 + np.maximum(2.5, 0.04 * width)
    safe = (depth > margin) & ((hi - lo) > 0.27 * width)
    if np.count_nonzero(safe) < 128:
        return
    edge = _smoothstep(margin, margin + np.maximum(1.7, 0.035 * width), depth)
    pos = ((line - t[0]) / (t[-1] - t[0])).astype(F)
    return dict(
        crop=crop,
        gray=g[crop],
        depth=depth,
        safe=safe,
        width=width,
        pos=pos,
        edge=edge.astype(F),
        scale=float(np.median(width[safe])),
    )


def _tones(values, stats):
    # A narrow, recurrent ground tone must be separated from a lighter film.
    hist = np.bincount(values, minlength=256).astype(F)
    p05, p15, p60, p90, p98 = np.percentile(values, [5, 15, 60, 90, 98])
    sigma = float(np.clip((p90 - p15) * 0.024, 1.35, 3.2))
    h = cv2.GaussianBlur(hist[:, None], (1, 0), sigma, borderType=cv2.BORDER_REPLICATE).ravel()
    modes = np.flatnonzero((h[1:-1] >= h[:-2]) & (h[1:-1] > h[2:])) + 1
    lo = modes[(modes > max(65.0, p05)) & (modes < p60)]
    if not len(lo):
        return
    ground = int(lo[h[lo].argmax()])
    hi = modes[(modes > ground + max(14.0, 0.16 * (p90 - p15))) & (modes < min(228.0, p90))]
    if not len(hi):
        return
    light = int(hi[h[hi].argmax()])
    gap = light - ground
    valley = ground + 1 + int(h[ground + 1 : light].argmin())
    ratio = float(h[valley] / max(min(h[ground], h[light]), 0.001))
    cut = min(220.0, light + 0.62 * gap)
    stats.update(
        ground=ground,
        film=light,
        valley=valley,
        dip_ratio=ratio,
        glint_cut=cut,
        dynamic_range=float(p98 - p05),
    )
    if (
        ratio > 0.82
        or h[ground] < 0.007 * len(values)
        or h[light] < 0.004 * len(values)
        or not (ground + 0.15 * gap < valley < ground + 0.85 * gap)
        or p98 < cut
        or cut < light + 0.30 * gap
    ):
        return
    return dict(ground=ground, light=light, gap=gap, valley=valley, cut=cut)


def _blocked(g, safe, scale):
    # The fixed parent detector already checks for internal block grids.
    # Also veto broad nearly rectangular opaque regions near the wider field.
    n, _, boxes, _ = cv2.connectedComponentsWithStats(
        ((g <= 18) | (g >= 250)).astype(U), connectivity=8
    )
    for x, y, w, h, area in boxes[1:]:
        if (
            min(w, h) >= max(5, 0.08 * scale)
            and area > 0.025 * scale * scale
            and area > 0.92 * w * h
            and safe[y : y + h, x : x + w].any()
        ):
            return True
    return False


def _anchors(data, tone, stats):
    """Trace light-connected areas before cutting out all white glints."""
    g = data["gray"]
    safe, scale = data["safe"], data["scale"]
    base, light = tone["ground"], tone["light"]
    gap, glint = tone["gap"], tone["cut"]
    level = max(base + 0.70 * gap, tone["valley"] + 0.14 * gap)
    bright = safe & (g >= level)
    ink_dist = _distance(g > base - 0.3 * gap)
    stats.update(anchor_level=float(level))
    count, labels, st, _ = cv2.connectedComponentsWithStats(bright.astype(U), connectivity=8)
    seeds = np.zeros(g.shape, F)
    closed = glossy = 0
    for i in range(1, count):
        x, y, w, h, n = st[i]
        if n < max(4.0, 0.0009 * scale * scale):
            continue
        sl = np.s_[y : y + h, x : x + w]
        region = labels[sl] == i
        raw = g[sl][region]
        width = float(np.median(data["width"][sl][region]))
        frac = float(n) / width**2
        if frac < 0.0014 or (raw < glint).sum() < max(2, 0.09 * n):
            continue
        a = region.astype(U)
        contour = max(
            cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea
        )
        shape = cv2.contourArea(contour) / max(1.0, cv2.contourArea(cv2.convexHull(contour)))
        boundary = region & (
            cv2.erode(a, CROSS, borderType=cv2.BORDER_CONSTANT, borderValue=0) == 0
        )
        closed_fraction = float(np.mean(ink_dist[sl][boundary] <= max(2.0, 0.075 * width)))
        radius = float(np.max(_distance(np.pad(a, 1))))
        if radius < max(1.2, 0.017 * width):
            continue
        # A visible glint can anchor a filament. A rounded, ink-enclosed lobe
        # can also qualify when its own reflection is absent or very weak.
        gleam = np.count_nonzero(raw >= glint) >= max(2.0, 0.00065 * width * width)
        enclosed = (
            shape > 0.42
            and closed_fraction > 0.66
            and frac > 0.006
            and np.percentile(raw, 75) > light - 0.16 * gap
        )
        if not (gleam or enclosed):
            continue
        if gleam:
            glossy += 1
        else:
            closed += 1
        seeds[sl][region] = min(1.0, 0.79 + 0.1 * float(gleam) + 0.12 * closed_fraction)
    stats.update(glossy_anchors=glossy, contour_anchors=closed, seed_pixels=int((seeds > 0).sum()))
    glints = (seeds > 0) & (g >= glint)
    cnt, lab, boxes, _ = cv2.connectedComponentsWithStats(glints.astype(U), connectivity=8)
    keep = boxes[:, 4] >= max(3.0, 0.001 * scale * scale)
    keep[0] = False
    positions = data["pos"][keep[lab]]
    spread = float(np.ptp(positions)) if len(positions) else 0.0
    stats.update(glints=int(keep.sum()), glint_span=spread)
    if keep.sum() < 3 or spread < 0.40:
        return
    return seeds, ink_dist


def _grow(data, tone, seeds, ink_dist, stats):
    """Geodesic growth through film shoulders. Ink and flat gaps are barriers."""
    g = data["gray"].astype(F)
    width = data["width"]
    base, light, gap = tone["ground"], tone["light"], tone["gap"]
    lower = base + 0.15 * gap
    shoulder = max(tone["valley"] + 0.1 * gap, base + 0.55 * gap)
    tint = _smoothstep(lower, shoulder, g)
    allowed = data["safe"] & (g > lower)
    reach = seeds.copy()
    # Crossing a dim neck costs more than following the same luminous film.
    cost = (0.55 + 3.0 * (1.0 - tint)) / np.maximum(width, 1.0)
    for _ in range(int(np.ceil(0.22 * data["scale"]))):
        grown = cv2.dilate(reach, CROSS) - cost
        updated = np.maximum(reach, grown) * allowed
        if np.array_equal(reach, updated):
            break
        reach = updated

    # Highlight pixels and all ink are excluded after testing connectedness.
    roll = 1.0 - _smoothstep(light + 0.13 * gap, tone["cut"], g)
    edge = data["edge"]
    outline = 0.44 + 0.56 * _smoothstep(1.0, np.maximum(1.6, 0.035 * width), ink_dist)
    outline *= _smoothstep(0.35 * base, 0.72 * base, cv2.erode(g, CROSS))
    raw = (reach * tint * roll * edge * outline).astype(F)
    raw[(g >= tone["cut"]) | ~allowed | (raw < 0.5 / 255.0)] = 0.0
    # Tiny isolated remnants can result from cutting glare out of a narrow line.
    n, labels, boxes, _ = cv2.connectedComponentsWithStats((raw > 0.0).astype(U), connectivity=8)
    keep = boxes[:, 4] >= max(3.0, 0.00065 * data["scale"] ** 2)
    keep[0] = False
    raw[~keep[labels]] = 0.0
    stats.update(
        ground_cut=lower,
        grown_pixels=int((reach > 0).sum()),
        excluded_glare=int(((g >= tone["cut"]) & (reach > 0)).sum()),
        soft_pixels=int((raw > 0).sum()),
        effective_area=float(raw.sum()),
    )
    if raw.sum() < max(32.0, 0.045 * data["scale"] ** 2):
        return
    return raw.astype(F)


def detect(gray, both, box, point):
    """Return an aligned float32 soft mask, its uint8 encoding and diagnostics.

    The grayscale original is never changed. Confidence encodes the soft mask
    on a 0..255 scale. This evidence is not a calibrated semantic probability.
    """
    g = np.asarray(gray)
    masks = tuple(np.asarray(m) for m in (both, box, point))
    traces = {}
    previous = rims.detect(g, *masks, diagnostics=traces)
    stats = dict(channel_reason=previous["reason"], channel_core=int(previous["core"].sum()))
    soft = np.zeros(g.shape, F)

    def done(reason):
        conf = np.rint(soft * 255.0).astype(U)
        return dict(
            soft=soft, confidence=conf, core=(conf >= 160).astype(U), reason=reason, stats=stats
        )

    if previous["reason"] != "paired_rims":
        return done(previous["reason"])
    del previous
    data = _corridor(g, masks, traces)
    if data is None:
        return done("uncertain_boundaries")
    stats.update(inside=int(data["safe"].sum()), working_width=data["scale"])
    if _blocked(data["gray"], data["safe"], data["scale"]):
        return done("opaque_block")
    tone = _tones(data["gray"][data["safe"]], stats)
    if not tone:
        return done("no_distinct_film_tone")
    evidence = _anchors(data, tone, stats)
    if not evidence:
        return done("insufficient_glint_sequence")
    values = _grow(data, tone, *evidence, stats)
    if values is None:
        return done("no_safe_film")
    soft[data["crop"]] = values
    return done("shaded_film")


def _axis(mask):
    y, x = np.nonzero(mask > 0)
    pts = np.column_stack([x, y]).astype("f")
    mid = np.mean(pts, 0)
    cov = np.cov(pts.T)
    _, vectors = np.linalg.eigh(cov)
    v = vectors[:, -1]
    if v[1] < 0:
        v = -v
    n = np.array([-v[1], v[0]])
    t = (pts - mid) @ v
    pos = (pts - mid) @ n
    lo, hi = np.percentile(t, [2, 98])
    end = mid + hi * v + np.median(pos[t > hi - 0.15 * (hi - lo)]) * n
    return end, v, n


def nearby(g, confidence, stats, coarse, blocked):
    """Continue a visible film along interior ridges. Never cross an ink rim."""
    if np.count_nonzero(confidence) < 90:
        return None, {}
    end, v, n = _axis(confidence)
    s = stats["working_width"]
    base = stats["ground"]
    peak = stats["film"]
    if v[1] < 0.70 or s > 185 or s < 28 or peak - base < 16:
        return None, {}
    x, y = end
    a, b = max(0, round(x - 4 * s)), max(0, round(y - 1.6 * s))
    roi = np.s_[b : round(y + 4.8 * s), a : round(x + 4.0 * s)]
    q = g[roi]
    h, w = q.shape
    yy, xx = np.indices((h, w), "f")
    t = ((xx - x + a) * v[0] + (yy - y + b) * v[1]) / s
    u = ((xx - x + a) * n[0] + (yy - y + b) * n[1]) / s
    refs = confidence[roi] > 48
    if refs.sum() < 90 or h * w < 0.1 * s * s:
        return None, {}
    half = min(0.365, float(np.percentile(np.abs(u[refs]), 87)))
    extent = half * 0.88 + np.clip(t - 0.62, 0, 2.4) * 0.68
    ext = (t > -0.24) & (t < 4.2) & (np.abs(u) < np.minimum(2.8, extent))
    # Locally darker gaps and light blocks.
    ok = cv2.dilate(np.uint8(blocked[roi]), np.ones((3, 3), "u1")) == 0
    clean = q >= max(base - 45, 100)
    step = cv2.erode(clean.astype("u1"), np.ones((3, 3), "u1")).astype(bool)
    roll = np.clip((q.astype("f") - (base + 0.07 * (peak - base))) / (0.45 * (peak - base)), 0, 1)
    lap = cv2.morphologyEx(
        q,
        cv2.MORPH_TOPHAT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(0.16 * s) + 1,) * 2),
    ).astype("f")
    ledge = ext & (q > base + 0.14 * (peak - base)) & clean & ok & (lap > 4)
    guide = confidence[roi]
    m0 = (guide > 80) & (t > -0.28)
    # May only recover islands with a glint bridge or a visual rim inside an
    # already supported main mask; a white centre still has zero pigment.
    cores = (q > 220) & ok & ext
    # bright material near a real point highlight
    near = cv2.distanceTransform((~cores).astype("u1"), cv2.DIST_L2, 5)
    safe = cv2.distanceTransform((coarse[roi] != 0).astype("u1"), cv2.DIST_L2, 5) > 0.14 * s
    shape = (lap > 12) & (near < 0.46 * s) & safe & ext
    valid = ledge & (shape | (safe & (near < 0.44 * s)))
    # Only a linked continuation or an island with multiple highlight pixels.
    n1, labels, st, _ = cv2.connectedComponentsWithStats(valid.astype("u1"), connectivity=8)
    vote = np.bincount(labels[(q > 220) & valid], minlength=n1)
    w0 = np.bincount(labels[valid & m0], minlength=n1)
    keep = ((vote >= 0.002 * s * s) & (st[:, 4] >= 0.004 * s * s)) | (w0 >= 0.001 * s * s)
    keep[0] = False
    pairs = (keep[labels]) & step & ok & (q < 220)
    tone = roll * np.clip((220.0 - q) / 16, 0, 1)
    seed = pairs * tone
    info = dict(n=int(pairs.sum()), N=int(keep.sum()), half=float(half))
    # A bent highlight may continue briefly below the tracked section.
    # Reject the optional extension on any block grid near this area.
    if not pairs.any() or _blocked(q, pairs, s) or (rims._guard_blocks(q, s)[1][pairs] != 0).any():
        return None, {}
    if not 1 <= info["N"] <= 12 or info["n"] > np.count_nonzero(confidence):
        return None, {}
    full = np.zeros_like(g)
    full[roi] = np.rint(np.clip(seed, 0, 1) * 255).astype("u1")
    return full, info
