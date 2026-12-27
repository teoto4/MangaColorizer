"""Conservative core of a winding, tapered, shaded stream in a grayscale image.

Only a rough support region and image pixels are used. The return scores
are geometric evidence for a core, not calibrated class probabilities.
"""

import math
import cv2
import numpy as np


# Sampling units per local support width. Longitudinal sampling is deliberately
# coarser than transverse sampling, as visible rims vary more slowly along flow.
NX = 96
NY = 48
PAD = 16
U8 = np.uint8
F = np.float32
X = (np.arange(-PAD, NX + 1 + PAD, dtype=F) / NX)[None, :]


def _smooth(a, sigma):
    if sigma <= 0.2:
        return np.asarray(a, dtype=F)
    return cv2.GaussianBlur(
        np.asarray(a, dtype=F).reshape(-1, 1),
        (1, 0),
        sigma,
        borderType=cv2.BORDER_REPLICATE,
    ).ravel()


def _clip(a):
    return np.clip(a, 0.0, 1.0)


def _ratio(a, b):
    return float(a) / max(float(b), 1.0)


def _q(a, q):
    return float(np.percentile(a, q))


def _smooth_observed(a, weight, sigma):
    return _smooth(a * weight, sigma) / np.maximum(_smooth(weight, sigma), 1e-4)


def _dominant(mask):
    """Dominant component and bounding ROI in the original coordinates."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return
    i = stats[1:, 4].argmax() + 1
    x, y, w, h, count = map(int, stats[i])
    return (lab[y : y + h, x : x + w] == i).astype(U8), x, y, count


def _geometry(mask, stats):
    """Map a component into coordinates transverse to its principal axis."""
    mom = cv2.moments(mask, binaryImage=True)
    t = 0.5 * math.atan2(2 * mom["mu11"], mom["mu20"] - mom["mu02"])
    a, b = math.cos(t), math.sin(t)
    rot = np.array([[b, -a], [a, b]], dtype=np.float64)
    eig = np.linalg.eigvalsh([[mom["mu20"], mom["mu11"]], [mom["mu11"], mom["mu02"]]])
    axis_ratio = math.sqrt(eig[1] / max(1.0, eig[0]))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outer = np.concatenate(contours).reshape(-1, 2) @ rot.T
    lo = outer.min(axis=0)
    span, length = np.ptp(outer, axis=0) + 1
    width = mom["m00"] / length
    stats.update(
        principal_ratio=axis_ratio,
        length=float(length),
        mean_width=float(width),
        slenderness=float(length / width),
    )
    if axis_ratio < 2.5 or length < 3.5 * width:
        return "short_or_broad"
    if width < 13 or length < 70 or length > 80 * width:
        return "unresolved_cross_section"
    # Bound rectification memory even for very large scans.
    scale = min(1.0, 3072.0 / length, 1024.0 / span)
    tr = np.column_stack((rot * scale, 2.0 - lo * scale))
    size = int(math.ceil(span * scale)) + 4, int(math.ceil(length * scale)) + 4
    oriented = cv2.warpAffine(mask, tr, size, flags=cv2.INTER_NEAREST)
    nz = np.flatnonzero(oriented.any(axis=1))
    if len(nz) < 32:
        return "insufficient_rows"
    s = np.arange(nz[0], nz[-1] + 1, dtype=F)
    oriented = oriented[nz[0] : nz[-1] + 1]
    raw_l = oriented.argmax(1).astype(F) - 0.5
    raw_r = oriented.shape[1] - 0.5 - oriented[:, ::-1].argmax(1).astype(F)
    extent = raw_r - raw_l
    occupied = oriented.sum(axis=1) / np.maximum(1, extent)
    w0 = width * scale
    obs = _clip((occupied - 0.55) / 0.4)
    sigma = max(1, 0.11 * w0)
    left = _smooth_observed(raw_l, obs, sigma)
    right = _smooth_observed(raw_r, obs, sigma)
    width = right - left
    usable = (width > 0.35 * w0) & (width < 2.5 * w0) & (occupied > 0.82)
    if np.mean(usable) < 0.5:
        return "fragmented_or_branching"
    center = (left + right) * 0.5
    residual = center[usable] - np.polyval(np.polyfit(s[usable], center[usable], 1), s[usable])
    bend = (_q(residual, 95) - _q(residual, 5)) / w0
    widening = _q(width[usable], 85) / max(1.0, _q(width[usable], 15))
    stats.update(
        usable_fraction=float(usable.mean()), lateral_bend=float(bend), taper=float(widening)
    )
    if bend < 0.25 or widening < 1.22:
        return "straight_or_uniform"
    # Longitudinal arc coordinate in units of local width.
    ds = 1.0 / np.maximum(width, 0.45 * w0)
    along = np.cumsum(ds, dtype=np.float64)
    along -= along[0]
    t = np.linspace(0, along[-1], int(round(along[-1] * NY)) + 1)

    def grid(v):
        return np.interp(t, along, v).astype(F)

    sl = np.maximum(np.abs(np.gradient(left)), np.abs(np.gradient(right)))
    err = np.maximum(np.abs(left - raw_l), np.abs(right - raw_r)) / np.maximum(width, 1)
    valid = usable & (sl < 0.85) & (err < 0.12) & (width > 15 * scale)
    yy, start_x, w = grid(s), grid(left), grid(width)
    xx = start_x[:, None] + w[:, None] * X
    ti = cv2.invertAffineTransform(tr).astype(F)
    px = ti[0, 0] * xx + ti[0, 1] * yy[:, None] + ti[0, 2]
    py = ti[1, 0] * xx + ti[1, 1] * yy[:, None] + ti[1, 2]
    return dict(
        matrix=tr,
        inverse=ti,
        px=px,
        py=py,
        w=w,
        l=start_x,
        yy=yy,
        scale=scale,
        valid=grid(valid) > 0.95,
        s=s,
        t=t,
        along=along,
        left=left,
        width=width,
    )


def _seam(scores):
    """Viterbi track of a continuous ridge in the normalized strip."""
    n, m = scores.shape
    back = np.empty((n, m), dtype=np.int16)
    axis = np.arange(m, dtype=np.int16)
    offset = np.arange(-3, 4, dtype=np.int16)
    delta = offset[:, None] + axis[None, :]
    cost = (0.05 * np.abs(offset) + 0.045 * offset**2)[:, None].astype(F)
    delta = np.clip(delta, 0, m - 1)
    state = scores[0]
    for j in range(1, n):
        choices = state[delta] - cost
        parent = delta[choices.argmax(axis=0), axis]
        back[j] = parent
        state = state[parent] + scores[j] - cost[np.abs(parent - axis) + 3, 0]
        state -= state.max()
    path = np.empty(n, dtype=np.int16)
    path[-1] = state.argmax()
    for j in range(n - 1, 0, -1):
        path[j - 1] = back[j, path[j]]
    return path


def _rims(profile, valid, level, contrast):
    """Trace one inner wall, then verify the distinct outer lip and bright band."""
    rows = np.arange(len(profile))
    pos = np.arange(10, 39)
    # A rim is a trough with upward recovery on each side.
    windows = np.lib.stride_tricks.sliding_window_view(profile, 10, axis=1)
    light = windows.max(axis=2)
    a = PAD + pos
    trough = profile[:, a]
    outside = light[:, a - 12]
    inside = light[:, a + 3]
    prominence = 0.7 * np.minimum(inside, outside) + 0.3 * np.maximum(inside, outside) - trough
    strength = 0.7 * _clip(prominence / contrast) + 0.3 * _clip((level - trough) / contrast)
    strength *= _clip((np.minimum(inside, outside) - trough) / (0.40 * contrast))
    # Prefer plausible wall depths weakly. No row receives credit for the prior itself.
    prior = 0.10 * ((pos - NX * 0.21) / (NX * 0.16)) ** 2
    best = _seam((strength * valid[:, None] - prior[None, :]).astype(F))
    d = pos[best]
    ink = strength[rows, best]
    darkest = profile[rows, d + PAD]
    a = np.arange(-8, 8)
    near = profile[:, PAD + a]
    peak = np.max(np.where((X >= 0.025) & (X < (d[:, None] - 2) / NX), profile, -1), axis=1)
    shell = _clip((peak[:, None] - near) / contrast) * _clip(
        (level + 0.2 * contrast - near) / contrast
    )
    shell -= 0.1 * (a / 8.0) ** 2
    outer = _seam((shell * valid[:, None]).astype(F))
    outer_x = a[outer]
    low = profile[rows, PAD + outer_x]
    both = _clip((peak - np.maximum(darkest, low)) / contrast)
    lip = both * _clip((d - outer_x - 6) / 5.0) * _clip((level + 0.4 * contrast - low) / contrast)
    return d.astype(F) / NX, ink, lip, peak, low, darkest


def _profiles(g, geo, stats):
    raw = cv2.remap(g, geo["px"], geo["py"], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    p = cv2.GaussianBlur(raw.astype(F), (0, 0), sigmaX=1.15, sigmaY=0.85)
    good = geo["valid"]
    if good.mean() < 0.33 or good.sum() < 3 * NY:
        return "too_few_clean_sections"
    sample = raw[good, PAD + 5 : PAD + NX - 4]
    lo, mid, hi = np.percentile(sample, [10, 55, 90])
    contrast = float(np.clip((hi - lo) * 0.50, 35.0, 80.0))
    level = float(mid)
    stats.update(gray_p10=float(lo), gray_p55=level, gray_p90=float(hi), contrast=contrast)
    if not (85 < level < 228 and hi - lo > 48):
        return "no_shaded_midtones"
    lrim = _rims(p, good, level, contrast)
    rrim = _rims(p[:, ::-1], good, level, contrast)
    left, right = lrim[0], 1.0 - rrim[0]
    gap = right - left
    mid = (right + left) / 2
    walls = np.minimum(lrim[1], rrim[1])
    bands = np.minimum(lrim[2], rrim[2])
    bilateral = (gap > 0.28) & (gap < 0.81) & (np.abs(mid - 0.5) < 0.1)
    return dict(
        p=p,
        raw=raw,
        l=left,
        r=right,
        gap=gap,
        lrim=lrim,
        rrim=rrim,
        walls=walls,
        bands=bands,
        bilateral=bilateral,
        level=level,
        contrast=contrast,
    )


def _segments(geo, p, stats):
    """Require a long unbranched interval, with independent outer-lip evidence."""
    bright = np.minimum(p["lrim"][3], p["rrim"][3])
    paired = (
        geo["valid"]
        & p["bilateral"]
        & (p["walls"] > 0.50)
        & (bright > p["level"] - 0.32 * p["contrast"])
    )
    visibility = _smooth(paired, 0.22 * NY)
    reliable = visibility > 0.72
    borders = np.flatnonzero(np.diff(np.r_[False, reliable, False]))
    runs = list(zip(borders[::2], borders[1::2]))
    stats.update(
        clean_rows=int(geo["valid"].sum()),
        paired_rows=int(paired.sum()),
        longest_run_widths=max([float(b - a) / NY for a, b in runs] or [0.0]),
    )
    if not runs or stats["longest_run_widths"] < 3.5:
        return "no_continuous_pair"
    accepted = []
    features = []
    for a, b in runs:
        if b - a < 3.5 * NY:
            continue
        sl = slice(a, b)
        w, y = geo["w"][sl], geo["yy"][sl]
        rim_l, rim_r = p["l"][sl], p["r"][sl]
        center = geo["l"][sl] + 0.5 * w * (rim_l + rim_r)
        residual = center - np.polyval(np.polyfit(y, center, 1), y)
        gap = (rim_r - rim_l) * w
        aspect = (y[-1] - y[0]) / w.mean()
        variation = np.std(gap) * np.std(y)
        trend = np.mean((y - y.mean()) * (gap - gap.mean())) / max(float(variation), 1.0e-6)
        diagnostics = dict(
            normalized_length=float(aspect),
            inner_support=float(paired[sl].mean()),
            outer_support=float((p["bands"][sl] > 0.45).mean()),
            depth_left=float(np.median(rim_l)),
            depth_right=float(np.median(1 - rim_r)),
            relative_bend=(_q(residual, 95) - _q(residual, 5)) / float(w.mean()),
            inner_taper=_q(gap, 85) / max(1.0, _q(gap, 15)),
            trend=abs(float(trend)),
            jitter=float(np.std(center - _smooth(center, 0.20 * NY)) / w.mean()),
        )
        features.append(diagnostics)
        if diagnostics["inner_support"] < 0.80 or diagnostics["outer_support"] < 0.42:
            diagnostics["reject"] = "missing_companion_lips"
            continue
        if (
            diagnostics["relative_bend"] < 0.105
            or diagnostics["jitter"] > 0.04
            or diagnostics["inner_taper"] < 1.25
            or diagnostics["trend"] < 0.40
        ):
            diagnostics["reject"] = "weak_curve_or_taper"
            continue
        # A plain stripe and a parallel scratch carry little transverse texture.
        # Check for a non-constant interior with highlights *and* moving strokes.
        inner = (X > rim_l[:, None] + 0.07) & (X < rim_r[:, None] - 0.07) & paired[sl, None]
        vals = p["p"][sl][inner]
        if len(vals) < 1:
            diagnostics["reject"] = "empty_interior"
            continue
        dy, dx = np.gradient(p["p"][sl])
        dy *= NY / NX
        edges = np.hypot(dx, dy) > 0.105 * p["contrast"]
        angles = np.arctan2(dy[edges & inner], dx[edges & inner])
        orientation = abs(np.mean(np.exp(2j * angles))) if angles.size else 1.0
        diagnostics.update(
            interior_dark=float((vals < p["level"] - 0.58 * p["contrast"]).mean()),
            interior_light=float((vals > p["level"] + 0.58 * p["contrast"]).mean()),
            edge_fraction=float(edges[inner].mean()),
            orientation_strength=float(orientation),
        )
        if (
            min(diagnostics["interior_dark"], diagnostics["interior_light"]) < 0.028
            or not (0.1 < diagnostics["edge_fraction"] < 0.77)
            or not (0.12 < orientation < 0.91)
        ):
            diagnostics["reject"] = "missing_interior_detail"
            continue
        accepted.append((int(a), int(b)))
    stats["runs"] = features
    if not accepted:
        return features[0]["reject"] if features else "no_supported_run"
    if len(accepted) > 1:
        return "multiple_channels"
    a, b = accepted[0]
    active = np.zeros_like(paired)
    active[a:b] = True
    stats["run_start"] = a
    stats["run_stop"] = b
    return dict(paired=paired, active=active, visibility=visibility)


def _guard_blocks(g, width):
    """Conservative local veto for block-like discontinuities and saturated ink.

    Axis-aligned block grids require step edges in both directions. Run this
    check in the scan frame, before any interpolation. A caller's explicit
    exclusion bitmap always takes precedence over this heuristic.
    """
    s = max(3, min(8, int(round(width * 0.065))))
    diff_x = np.zeros_like(g)
    diff_y = np.zeros_like(g)
    diff_x[:, 1:] = cv2.absdiff(g[:, 1:], g[:, :-1])
    diff_y[1:, :] = cv2.absdiff(g[1:, :], g[:-1, :])
    # Look for straight steps between neighboring plateaus, not isolated gradients.
    vert = np.zeros_like(g)
    horiz = np.zeros_like(g)
    vert[:, 2:-1] = (diff_x[:, 2:-1] > 7) & (diff_x[:, 1:-2] <= 3) & (diff_x[:, 3:] <= 3)
    horiz[2:-1, :] = (diff_y[2:-1, :] > 7) & (diff_y[1:-2, :] <= 3) & (diff_y[3:, :] <= 3)

    def groups(a, shape):
        lines = cv2.morphologyEx(a, cv2.MORPH_OPEN, np.ones(shape, U8))
        return cv2.boxFilter(lines, cv2.CV_32F, (s * 5 + 1, s * 5 + 1), normalize=False)

    grid = (groups(vert, (s, 1)) >= s * 2) & (groups(horiz, (1, s)) >= s * 2)
    opaque = (g < 40) | (g >= 242)
    opaque = cv2.morphologyEx(opaque.astype(U8), cv2.MORPH_OPEN, np.ones((s, s), U8))
    square = cv2.dilate(grid.astype(U8), np.ones((s * 4 + 1, s * 4 + 1), U8))
    stroke = cv2.dilate(opaque, np.ones((s * 2 + 1, s * 2 + 1), U8))
    return (square | stroke).astype(bool), square


def _islands(qual, threshold, scale):
    """Eliminate isolated specks. This operation can only remove evidence."""
    mask = (qual >= threshold).astype(U8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = (st[:, 4] >= max(5, int(round((scale * 0.045) ** 2)))) & (
        np.minimum(st[:, 2], st[:, 3]) >= 2
    )
    keep[0] = False
    return keep[lab]


def _project(g, mask, point, exclude, geo, p, support, stats):
    """Project tested rows into original pixels, with no interpolation of membership."""
    sl = slice(stats["run_start"], stats["run_stop"])
    width = float(np.median(geo["w"][sl])) / geo["scale"]
    # Preserve the tighter of the observed and smoothed inner boundaries.
    left = np.maximum(p["l"], _smooth(p["l"], 0.075 * NY))
    right = np.minimum(p["r"], _smooth(p["r"], 0.075 * NY))
    correct = support["active"] & support["paired"]
    rows = (
        support["visibility"] * 0.42
        + _smooth(p["bands"], 0.18 * NY) * 0.25
        + _smooth(p["walls"], 0.11 * NY) * 0.33
    ) * correct
    tr = geo["matrix"].astype(F)
    py, px = np.nonzero(mask)
    u = tr[0, 0] * px + tr[0, 1] * py + tr[0, 2]
    v = tr[1, 0] * px + tr[1, 1] * py + tr[1, 2]
    along = np.interp(v, geo["s"], geo["along"])

    def grid(x):
        return np.interp(along, geo["t"], x)

    w = grid(geo["w"])
    x = (u - grid(geo["l"])) / np.maximum(w, 1.0)
    ll, rr = grid(left), grid(right)
    distance = np.minimum(x - ll, rr - x)
    # Reserve 12% of the gap on each side plus a minimum sampling margin.
    margin = np.maximum(
        np.maximum(0.055, 0.12 * (rr - ll)), 1.65 * geo["scale"] / np.maximum(w, 1.0)
    )
    depth = _clip((distance - margin) / 0.065)
    # Over any uncertain sample, both bracketing rows must be observed.
    good = (grid(correct) > 0.999) & (grid(support["active"]) > 0.999)
    score = np.zeros_like(g, dtype=F)
    score[py, px] = depth * good * grid(rows)
    band = score > 0
    stats["geometric_pixels"] = int(band.sum())

    # Protect edges using original, unresampled gray values. The absolute
    # cutoffs are vetoes, with stricter bounds from observed image contrast.
    lower = max(108.0, p["level"] - 0.56 * p["contrast"])
    upper = min(220.0, p["level"] + 0.64 * p["contrast"])
    tone = (g > lower) & (g < upper)
    blocked, grids = _guard_blocks(g, width)
    stats["grid_intersection"] = int((band & (grids != 0)).sum())
    if stats["grid_intersection"]:
        return "possible_block_grid"
    reject = blocked | ~tone | ~mask.astype(bool)
    if point is not None:
        reject |= ~point
    if exclude is not None:
        reject |= exclude
    distance = cv2.distanceTransform((~reject).astype(U8), cv2.DIST_L2, 5)
    guard = max(1.0, min(4.0, 0.015 * width))
    score *= _clip((distance - guard) / max(0.55, 0.015 * width))
    # Fine antialiased line remnants and local extremes also stay untouched.
    local = cv2.GaussianBlur(g.astype(F), (0, 0), max(1.0, 0.026 * width))
    deviation = np.abs(g - local)
    score *= _clip((0.55 * p["contrast"] - deviation) / (0.23 * p["contrast"]))
    score *= 0.80 + 0.20 * _clip((upper - g.astype(F)) / (0.3 * p["contrast"]))
    score = np.rint(_clip(score) * 255).astype(U8)
    keep = _islands(score, 160, width)
    score[(score >= 160) & ~keep] = 0
    n, labels = cv2.connectedComponents((score > 0).astype(U8), connectivity=8)
    retained = np.zeros(n, bool)
    retained[labels[keep]] = True
    score[~retained[labels]] = 0
    stats.update(
        guard=float(guard),
        gray_low=lower,
        gray_high=upper,
        hard_veto_pixels=int((band & reject).sum()),
        remaining_pixels=int(keep.sum()),
        working_width=width,
    )
    if keep.sum() < max(45, width**2 * 0.12):
        return "too_little_safe_interior"
    return score


def detect(gray, both, box=None, point=None, exclude=None, *, diagnostics=None):
    """Return {confidence, core, reason, stats} for a single proposed instance.

    Inputs are aligned two-dimensional arrays. Gray is uint8 with 255 white.
    Mask arrays are binary. Nonzero exclusion values denote forbidden pixels.
    Confidence is uint8 evidence, core is uint8 0/1 at confidence >= 160.
    There are no learned parameters or references to panel identifiers.
    """
    g = np.asarray(gray)
    if g.ndim != 2 or g.dtype != U8 or g.size == 0:
        raise ValueError("gray must be a nonempty uint8 matrix")

    def binary(x):
        if x is None:
            return
        a = np.asarray(x)
        if a.shape != g.shape or a.dtype.kind not in "bui":
            raise ValueError("masks must be boolean or integer arrays aligned with gray")
        return a if a.dtype == bool else a != 0

    if g.size > 4_600_000 or max(g.shape) > 4200 or min(g.shape) < 2:
        raise ValueError("unsupported channel grid")
    main, box, point, exclude = (binary(v) for v in (both, box, point, exclude))
    if main is None:
        raise ValueError("both is required")
    scores = np.zeros(g.shape, U8)
    stats = dict(main_pixels=int(main.sum()))

    def finish(reason):
        return dict(confidence=scores, core=(scores >= 160).astype(U8), reason=reason, stats=stats)

    if box is not None:
        rough = main & box
        stats["box_iou"] = _ratio(rough.sum(), np.count_nonzero(main | box))
    else:
        rough = main
    n = int(rough.sum())
    stats["rough_pixels"] = n
    if n < 180:
        return finish("insufficient_support")
    if point is not None:
        stats["point_fraction"] = _ratio(np.count_nonzero(rough & point), n)
    if stats.get("box_iou", 1.0) < 0.55 or stats.get("point_fraction", 1.0) < 0.65:
        return finish("disagreeing_masks")
    comp, x, y, count = _dominant(rough.astype(U8))
    stats["dominant_fraction"] = _ratio(count, n)
    if count < 0.74 * n:
        return finish("separate_components")
    region = np.s_[y : y + comp.shape[0], x : x + comp.shape[1]]
    stats["roi_xywh"] = [x, y, int(comp.shape[1]), int(comp.shape[0])]
    geo = _geometry(comp, stats)
    if isinstance(geo, str):
        return finish(geo)
    if exclude is not None:
        # A known occluder interrupts support across the entire section.
        occult = cv2.remap(
            exclude[region].astype(U8),
            geo["px"],
            geo["py"],
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_REPLICATE,
        )
        crossed = occult[:, PAD : PAD + NX + 1].any(axis=1)
        geo["valid"] &= ~crossed
        stats["excluded_sections"] = int(crossed.sum())
    p = _profiles(g[region], geo, stats)
    if isinstance(p, str):
        return finish(p)
    support = _segments(geo, p, stats)
    if isinstance(support, str):
        return finish(support)

    def crop(src):
        return None if src is None else src[region]

    result = _project(g[region], comp, crop(point), crop(exclude), geo, p, support, stats)
    if isinstance(result, str):
        return finish(result)
    if diagnostics is not None:
        rr = np.flatnonzero(support["active"] & support["paired"])
        for side in ["l", "r"]:
            ix = np.rint(p[side][rr] * NX + PAD).astype(int)
            diagnostics[side + "_xy"] = np.column_stack(
                (geo["px"][rr, ix] + x, geo["py"][rr, ix] + y)
            )
        diagnostics.update(
            row=rr, wall=p["walls"][rr], lip=p["bands"][rr], width=geo["w"][rr] / geo["scale"]
        )
    scores[region] = result
    return finish("paired_rims")
