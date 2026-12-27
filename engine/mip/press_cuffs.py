"""Detect rounded light surfaces attached to a large limb across a broad dark cuff.

No page lookup, target coordinates, color model or learned parameters. A proposed
correction requires compatible evidence on both sides of the band, a closed
distal contour and local checks for linework and metal. Inputs stay read-only.
"""

from __future__ import annotations

import math
import cv2
import numpy as np


F = np.float32
U = np.uint8


def _smoothstep(a, b, x):
    t = np.clip((x - a) / max(b - a, 1.0e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _kernel(radius):
    r = max(0, int(round(radius)))
    y, x = np.ogrid[-r : r + 1, -r : r + 1]
    return ((x * x + y * y) <= (r + 0.30) ** 2).astype(U)


def _morph(a, op, r):
    return cv2.morphologyEx(a.astype(U), op, _kernel(r)).astype(bool)


def _dilate(a, r):
    return cv2.dilate(a.astype(U), _kernel(r)).astype(bool)


def _distance(mask):
    return cv2.distanceTransform(mask.astype(U), cv2.DIST_L2, 5)


def _fill(a):
    mask = np.zeros(a.shape, U)
    contours = cv2.findContours(a.astype(U), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    cv2.drawContours(mask, contours, -1, 1, -1)
    return mask.astype(bool)


def _largest_at(mask, seeds):
    n, lab, _, _ = cv2.connectedComponentsWithStats(mask.astype(U), connectivity=4)
    if n <= 1:
        return np.zeros_like(mask, bool)
    votes = np.bincount(lab[seeds], minlength=n)
    if votes[1:].max() == 0:
        return np.zeros_like(mask, bool)
    return lab == (1 + votes[1:].argmax())


def _components(mask, minimum=1):
    _, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(U), connectivity=8)
    for i in np.argsort(stats[1:, 4])[::-1] + 1:
        x, y, w, h, n = map(int, stats[i])
        if n < minimum:
            break
        sl = np.s_[y : y + h, x : x + w]
        yield lab[sl] == i, sl, (x, y, w, h, n)


def _bands(g):
    """Extract broad dark masses using light blur at page scale."""
    scale = min(1.0, 800.0 / min(g.shape))
    if scale < 1.0:
        coarse = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        coarse = g
    size = min(coarse.shape)
    image = cv2.GaussianBlur(coarse, (0, 0), max(1.2, size * 0.006))
    proposals = []
    # The second cutoff covers dark material interspersed with bright screentone.
    for cutoff in (95, 115):
        dark = _morph(image < cutoff, cv2.MORPH_OPEN, max(1.0, size * 0.008))
        for island, sl, (x, y, w, h, n) in _components(dark, max(80, 0.0008 * size**2)):
            if x == 0 or y == 0 or x + w == coarse.shape[1] or y + h == coarse.shape[0]:
                continue
            if max(w, h) > 0.46 * size:
                continue
            pts = cv2.findNonZero(island.astype(U)).reshape(-1, 2).astype(F)
            center, (major, minor), angle = cv2.minAreaRect(pts)
            if minor > major:
                major, minor, angle = minor, major, angle + 90.0
            if major < max(27, 0.05 * size) or minor < max(14, 0.025 * size):
                continue
            aspect = minor / major
            density = n / max(1.0, major * minor)
            if not (0.30 <= aspect <= 0.92 and density >= 0.60):
                continue
            values = coarse[sl][island]
            black = np.mean(values < 85)
            if black < 0.55 or np.mean(values > 158) > 0.14:
                continue
            center = (np.array(center) + np.array([x, y]) + 0.5) / scale - 0.5
            width, height = float(major / scale), float(minor / scale)
            phi = math.radians(angle)
            ex = np.array([math.cos(phi), math.sin(phi)])
            # A second measurement of one band should not create a second instance.
            if any(
                np.linalg.norm(center - p["center"]) < 0.18 * width
                and abs(np.dot(ex, p["ex"])) > 0.93
                and 0.8 < p["width"] / width < 1.25
                for p in proposals
            ):
                continue
            proposals.append(
                dict(
                    center=center,
                    width=width,
                    height=height,
                    ex=ex,
                    aspect=float(aspect),
                    fill=float(density),
                    ink=float(black),
                    cutoff=cutoff,
                )
            )
    return proposals


def _properties(g, prior, mat, field, lock, claims, owners):
    if g.ndim != 2 or g.dtype != U or not g.size:
        raise ValueError("gray must be a nonempty uint8 matrix")
    inputs = dict(g=g)
    for k, v in dict(
        prior=prior, mat=mat, field=field, lock=lock, claims=claims, owners=owners
    ).items():
        if v is not None:
            v = np.asarray(v)
            if v.shape != g.shape:
                raise ValueError(k + " must be aligned with the scan")
            if k == "field" and not np.isfinite(v).all():
                raise ValueError("nonfinite input field")
            inputs[k] = v
    return inputs


def _patch(inputs, band):
    """Measure normal and tangent coordinates without interpolating the source."""
    L = band["width"]
    cx, cy = band["center"]
    u = band["ex"]
    v = np.array([-u[1], u[0]])
    h, w = inputs["g"].shape
    # Room to test continuing boundaries on either side of the band.
    dx, dy = np.ceil((1.10 * np.abs(u) + 1.85 * np.abs(v)) * L).astype(int)
    x, y = max(0, int(cx) - dx), max(0, int(cy) - dy)
    b, r = min(h, int(cy) + dy + 2), min(w, int(cx) + dx + 2)
    if (r - x) * (b - y) > 2500000:
        return
    sl = np.s_[y:b, x:r]
    px = (np.arange(x, r, dtype=F)[None, :] - float(cx)) / float(L)
    py = (np.arange(y, b, dtype=F)[:, None] - float(cy)) / float(L)
    a = {k: v0[sl] for k, v0 in inputs.items()}
    a.update(
        origin=(x, y),
        sl=sl,
        u=px * F(u[0]) + py * F(u[1]),
        v=px * F(v[0]) + py * F(v[1]),
        axis=v,
        L=L,
        T=band["height"],
        half=0.5 * band["aspect"],
    )
    material = [a[k] == 1 for k in ("prior", "mat") if k in a]
    a["touch"] = np.logical_or.reduce(material) if material else None
    blocked = a["g"] <= 32
    for name in ("lock", "claims"):
        if name in a:
            blocked |= a[name] > 0
    a["context_blocked"] = blocked.copy()
    for name in ("prior", "mat"):
        if name in a:
            blocked |= (a[name] != 0) & (a[name] != 1)
    a["blocked"] = blocked
    return a


def _mean(values, zone):
    return float(np.mean(values[zone])) if zone.any() else 0.0


def _connection(p, sign, stats):
    """Independent support along normal transects through a dark separator."""
    u, v = p["u"], p["v"] * sign
    g, half, L = p["g"], p["half"], p["L"]
    prox = (np.abs(u) < 0.41) & (-v > half + 0.045) & (-v < half + 0.81)
    far = (np.abs(u) < 0.37) & (v > half + 0.035) & (v < half + 0.43)
    middle = (np.abs(u) < 0.36) & (np.abs(v) < 0.60 * half)
    if min(prox.sum(), far.sum()) < 0.18 * L**2:
        return "truncated"
    skin = (g > 145) & ~p["context_blocked"]
    if p["touch"] is not None:
        skin &= p["touch"]
    if "field" in p:
        skin &= p["field"] > 0.055
    prox_ratio = _mean(skin, prox)
    distal_light = _mean(g >= 192, far)
    separator = _mean(g <= 105, middle)
    stats.update(proximal_skin=prox_ratio, distal_light=distal_light, separator_ink=separator)
    if separator < 0.69 or distal_light < 0.62 or prox_ratio < 0.43:
        return "no_light_regions_across_band"
    if p["touch"] is not None:
        supported = _mean(p["touch"], far)
        stats["distal_material"] = supported
        if supported < 0.48:
            return "weak_distal_material"
    if "field" in p:
        prior_prox = _mean(p["field"], prox)
        prior_distal = _mean(p["field"], far)
        stats.update(proximal_field=prior_prox, distal_field=prior_distal)
        # A local material correction is unnecessary where both sides already
        # have strong, continuous support. Do not select the opposite side.
        if prior_prox < 0.08 or prior_distal > 0.10 or prior_prox - prior_distal < 0.22:
            return "no_distal_conflict"
    if "claims" in p and _mean(p["claims"] > 0, far) > 0.04:
        return "hair_claim"

    # Count aligned normal transects carrying a dark strap, the bright distal
    # patch and proximal skin reaching away from the contact over a wide span.
    bins = max(12, min(42, int(round(L / 4.0))))
    x = np.clip(np.floor((u + 0.36) * bins / 0.72), 0, bins - 1).astype(np.int32)
    lane = np.abs(u) < 0.36

    def fractions(zone, positive):
        valid = lane & zone
        den = np.bincount(x[valid], minlength=bins)
        num = np.bincount(x[valid & positive], minlength=bins)
        return num / np.maximum(1, den)

    near = fractions((-v > half + 0.03) & (-v < half + 0.37), skin)
    deep = fractions((-v > half + 0.37) & (-v < half + 0.96), skin)
    dark = fractions(middle, g < 111)
    light = fractions(far, (g >= 174) & ~p["blocked"])
    paired = (near > 0.40) & (deep > 0.34) & (dark > 0.60) & (light > 0.50)
    # A single missing transect can be a visible fold.
    repaired = (
        cv2.morphologyEx(paired[None, :].astype(U), cv2.MORPH_CLOSE, np.ones((1, 3), U))
        .ravel()
        .astype(bool)
    )
    runs = np.flatnonzero(np.diff(np.r_[False, repaired, False]))
    best = int(max((runs[1::2] - runs[::2]), default=0))
    stats.update(paired_transects=int(paired.sum()), transects=bins, continuous_span=best / bins)
    if paired.mean() < 0.39 or best < 0.35 * bins:
        return "no_continuous_limb"
    p["lanes"] = paired
    if "owners" in p:
        owned = p["owners"][prox & skin]
        if len(owned):
            identities, amount = np.unique(owned[owned != 0], return_counts=True)
            if len(identities):
                stats.update(
                    proximal_owner=int(identities[amount.argmax()]),
                    owner_support=float(amount.max() / len(owned)),
                )
    return None


def _outline_test(p, v, seed, rim, level):
    """Trace a single bright component through the pixels adjacent to the band."""
    g, L, half, u = p["g"], p["L"], p["half"], p["u"]
    light = _morph(g > level, cv2.MORPH_OPEN, max(1.0, 0.016 * L))
    component = _largest_at(light, seed)
    if _mean(component, seed) < 0.38 or component.sum() > 1.6 * L**2:
        return None
    # This smoothing is solely for measuring shape. The output must lie inside
    # both the filled outline and the original connected bright component.
    filled = _morph(_fill(component), cv2.MORPH_CLOSE, 0.035 * L)
    obj = _largest_at(_morph(filled, cv2.MORPH_OPEN, 0.055 * L), seed)
    area = obj.sum() / L**2
    if (
        not 0.2 < area < 1.38
        or obj[0].any()
        or obj[-1].any()
        or obj[:, 0].any()
        or obj[:, -1].any()
    ):
        return None
    x, y = u[obj], v[obj]
    spread = np.ptp(x)
    reach = np.ptp(y)
    if abs(x.mean()) > 0.31 or y.min() < max(0.055, half - 0.23) or y.max() > half + 1.4:
        return None
    if not (0.59 < spread < 1.62 and 0.27 < reach < 1.51):
        return None
    contour = max(
        cv2.findContours(obj.astype(U), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
        key=cv2.contourArea,
    )
    area_px = cv2.contourArea(contour)
    solidity = area_px / max(1.0, cv2.contourArea(cv2.convexHull(contour)))
    roundness = (4.0 * math.pi * area_px) / max(1.0, cv2.arcLength(contour, True) ** 2)
    if solidity < 0.78 or roundness < 0.36:
        return None
    pts = contour[:, 0, :]
    iy, ix = pts[:, 1], pts[:, 0]
    edge_dark = float(rim[iy, ix].mean())
    coverage = _mean(obj, seed)
    attach = _mean(obj, (np.abs(u) < 0.37) & (v > half + 0.02) & (v < half + 0.13))
    stable_light = _mean(component, obj)
    material = _mean(p["touch"], obj) if p["touch"] is not None else None
    veto = _mean(p["blocked"], obj)
    stats = dict(
        level=int(level),
        area=float(area),
        roundness=float(roundness),
        solidity=float(solidity),
        edge_dark=edge_dark,
        coverage=coverage,
        attach=attach,
        light_fill=stable_light,
        surface_material=material,
        blocked=veto,
        width=float(spread),
        length=float(reach),
    )
    return obj, component, stats


def _overlap(first, second):
    n = np.count_nonzero(first & second)
    return n / max(1, np.count_nonzero(first) + np.count_nonzero(second) - n)


def _surface(p, sign, stats):
    """Require a stable rounded contour with a broad attachment to the separator."""
    L, g, half = p["L"], p["g"], p["half"]
    u, v = p["u"], p["v"] * sign
    seed = (np.abs(u) < 0.36) & (v > half + 0.035) & (v < half + 0.37)
    rim = _dilate(g < 153, 0.030 * L)
    good = []
    for level in range(150, 223, 3):
        result = _outline_test(p, v, seed, rim, level)
        if result is None:
            continue
        obj, component, m = result
        if min(m["coverage"], m["attach"]) < 0.65:
            continue
        if m["edge_dark"] < 0.83 or m["light_fill"] < 0.60 or m["blocked"] > 0.18:
            continue
        if m["roundness"] < 0.48 or m["solidity"] < 0.88:
            continue
        if m["surface_material"] is not None and m["surface_material"] < 0.60:
            continue
        score = (
            m["edge_dark"]
            + m["roundness"]
            + m["solidity"]
            + 0.3 * m["coverage"]
            + 0.3 * m["attach"]
            + 0.25 * m["light_fill"]
        )
        good.append((score, m, obj, component))
    stats["valid_levels"] = len(good)
    winner = None
    for i, (score, m, obj, component) in enumerate(good):
        agreements = [
            _overlap(obj, alt[2])
            for j, alt in enumerate(good)
            if j != i and abs(alt[1]["level"] - m["level"]) <= 12
        ]
        if not agreements or max(agreements) < 0.85:
            continue
        score += 0.15 * max(agreements) + 0.05 * np.mean(agreements)
        if winner is None or score > winner[0]:
            winner = (score, m, obj, component, max(agreements))
    if winner is None:
        return None
    _, m, obj, component, iou = winner
    stats.update(m)
    stats["adjacent_iou"] = float(iou)
    return obj, component


def _trimmings(p, obj, component, stats):
    """Treat small contrast-rich round enclosures as hardware, not skin.

    A second threshold prevents bright stud caps and slivers from reconnecting
    across thin outlines. The near-circular holes should repeat at a common
    size. A larger open loop is a separate cue, not another small disk.
    """
    g, L = p["g"], p["L"]
    threshold = max(stats["level"], min(223, int(np.percentile(g[obj], 45)) - 31))
    bright = _morph(g > threshold, cv2.MORPH_OPEN, max(1.0, 0.012 * L))
    inner = _largest_at(bright & obj, obj & component)
    if inner.sum() < 0.5 * obj.sum():
        return None
    gap = _morph(obj & ~inner, cv2.MORPH_OPEN, max(1.0, 0.014 * L))
    hardware = np.zeros_like(g, U)
    clearance = _distance(obj)
    dots = []
    loops = 0
    for bit, sl, (x, y, w, h, n) in _components(gap, 0.0015 * L**2):
        pts = cv2.findNonZero(bit.astype(U))
        (_, _), (a, b), _ = cv2.minAreaRect(pts)
        ratio = min(a, b) / max(1.0, max(a, b))
        if ratio < 0.20 or max(a, b) > 0.68 * L:
            continue
        lo, hi = np.percentile(g[sl][bit], (10, 85))
        if lo > 146 or hi < 198:
            continue
        area = n / L**2
        radius = math.sqrt(area / math.pi)
        solid = min(1.0, n / max(1.0, cv2.contourArea(cv2.convexHull(pts))))
        _, rad = cv2.minEnclosingCircle(pts)
        circular = n / (math.pi * (rad + 0.5) ** 2)
        depth = clearance[sl][bit]
        internal = depth.min() > max(1.0, 0.012 * L) and np.median(depth) > 0.045 * L
        if (
            0.026 < radius < 0.076
            and ratio >= 0.61
            and solid >= 0.8
            and lo < 133
            and hi > 204
            and circular > 0.53
            and internal
        ):
            dots.append((radius, sl, bit))
        # Allow one side of a loop or stud to meet the outer edge, but
        # never count an open contour as a complete disk.
        touches = depth.min() <= max(1.0, 0.012 * L)
        loop = (
            0.007 < area < 0.090
            and ratio >= 0.25
            and hi > 206
            and (solid < 0.92 or touches or area > 0.018)
        )
        cap = 0.004 < area < 0.018 and internal and ratio > 0.48 and lo < 135 and hi > 201
        if loop or cap:
            hardware[sl][bit] = 1
        if loop and area > 0.014 and ratio >= 0.38:
            loops += 1

    # A crease can have bright and dark pixels too. Require at least two
    # compact details of comparable area for an independent positive cue.
    repeat = 0
    nominal = 0.0
    if dots:
        radii = np.array([item[0] for item in dots])
        agreement = np.abs(np.log(radii[None, :] / radii[:, None])) < math.log(1.32)
        chosen = int(agreement.sum(axis=1).argmax())
        repeat = int(agreement[chosen].sum())
        nominal = float(np.median(radii[agreement[chosen]]))
        for radius, sl, bit in dots:
            if 0.71 < radius / nominal < 1.38:
                hardware[sl][bit] = 1
    stats.update(
        hardware_level=int(threshold),
        disks=len(dots),
        repeated_disks=repeat,
        disk_radius=nominal * L,
        loops=int(loops),
        inner_fraction=float(inner.sum() / obj.sum()),
    )
    hardware = _dilate(hardware, max(1.0, 0.007 * L)) & obj
    return inner & component, hardware


def _glints(g, inner, L):
    """Distinguish a local reflection from broad, bright illumination.

    Both averages are normalised by the same visible surface. Black contour
    lines, white paper, and embedded metal never contribute to the mean.
    Narrow ribbons and small hot spots are vetoes. A broad gradient is a
    separate weak attenuation available to the caller.
    """
    core = _distance(inner) > max(1.0, 0.022 * L)
    if not core.any():
        return np.zeros_like(inner), np.zeros_like(g, U)
    mass = inner.astype(F)
    weighted = g * mass

    def mean(radius):
        sigma = max(0.70, radius * L)
        total = cv2.GaussianBlur(weighted, (0, 0), sigma)
        weights = cv2.GaussianBlur(mass, (0, 0), sigma)
        return total / np.maximum(0.05, weights)

    tone = mean(0.009)
    reference = float(np.median(tone[core]))
    if reference >= 247.0:
        return np.zeros_like(inner), np.zeros_like(g, U)
    contrast = tone - mean(0.060)
    hot = (tone > max(243.0, reference + 8.0)) & inner & (contrast > 8.0)
    peaks = np.zeros_like(inner)
    for bit, sl, (_, _, _, _, n) in _components(hot, max(3.0, 0.00024 * L**2)):
        if n > 0.095 * inner.sum():
            continue
        if contrast[sl][bit].max() >= 10.3 and tone[sl][bit].max() >= 246:
            peaks[sl][bit] = True
    glints = _dilate(peaks, max(1.0, 0.006 * L)) & inner
    sheen = _smoothstep(max(241.0, reference + 6.0), max(252.0, reference + 17.0), tone)
    sheen *= 1.0 - _smoothstep(6.0, 10.0, contrast)
    sheen[~inner | glints] = 0.0
    return glints, np.rint(255.0 * sheen).astype(U)


def _outside_veto(p, obj, inner, arrays):
    """Mark compact material spills separated from the lobe by a visible line.

    This is a conservative veto for existing skin assignments on small fittings.
    A large nearby surface is never vetoed just because it has low skin logits.
    """
    g, L = p["g"], p["L"]
    veto = np.zeros_like(g, U)
    if "mat" not in p or "field" not in p:
        return veto
    assigned = (p["mat"] == 1) & ~p["blocked"] & (g >= 140)
    excluded = (arrays["support"] | arrays["hardware"] | arrays["glints"]) > 0
    unknown = assigned & ~excluded & (_distance(obj) < 0.075 * L)
    exterior = _distance(~obj)
    candidates = []
    for bit, sl, (x, y, w, h, n) in _components(unknown, 0.00050 * L**2):
        if n > 0.02 * L**2 or max(w, h) > 0.22 * L or min(w, h) < 0.28 * max(w, h):
            continue
        d = exterior[sl][bit]
        if d.min() > 0.04 * L or d.max() < 0.024 * L or d.max() > 0.18 * L:
            continue
        if np.median(p["field"][sl][bit]) > 0.0 or np.percentile(g[sl][bit], 80) < 215:
            continue
        candidates.append((bit, sl, x, y))
    if not candidates:
        return veto
    deep = (arrays["mask"] > 0) & (_distance(inner) > 0.022 * L)
    if not deep.any():
        return veto
    # The nearest well-supported skin pixel defines a short comparison
    # transect. A physical separator forms a luminance minimum on that path.
    _, labels = cv2.distanceTransformWithLabels(
        (~deep).astype(U), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    sy, sx = np.nonzero(deep)
    keys = labels[sy, sx]
    ymap = np.zeros(int(keys.max() + 1), np.int32)
    xmap = np.zeros_like(ymap)
    xmap[keys], ymap[keys] = sx, sy
    for bit, sl, x, y in candidates:
        iy, ix = np.nonzero(bit)
        iy, ix = iy + y, ix + x
        ids = labels[iy, ix]
        ty, tx = ymap[ids], xmap[ids]
        dist = np.hypot(tx - ix, ty - iy)
        if np.median(dist) > 0.15 * L:
            continue
        count = min(max(10, int(np.ceil(dist.max())) * 2), 80)
        t = np.linspace(0.05, 0.95, count, dtype=F)[:, None]
        rayx = np.rint(ix[None, :] + t * (tx - ix)[None, :]).astype(np.int32)
        rayy = np.rint(iy[None, :] + t * (ty - iy)[None, :]).astype(np.int32)
        low = g[rayy, rayx].min(axis=0)
        contrast = np.minimum(g[ty, tx], g[iy, ix]).astype(np.int16) - low
        if (contrast > 24).mean() >= 0.60:
            veto[sl][bit] = 1
    return veto


def _surface_masks(p, obj, inner, hardware, stats):
    g, L = p["g"], p["L"]
    glints, sheen = _glints(g, inner & ~hardware, L)
    # Reach the visible inner edge without crossing a dark outline. Isolated
    # antialiased marks inside the connected fill can use the same material.
    border = inner.copy()
    # Do not let a short outward step cross a faint antialiased edge and
    # brighten again on the opposite side, for example on a white chain.
    floor = np.where(inner, g, 0).astype(U)
    for _ in range(max(1, round(0.017 * L))):
        previous = cv2.dilate(floor, _kernel(1))
        grow = (~border) & obj & (g > 126) & (g <= cv2.add(previous, 12))
        border |= grow
        floor[grow] = np.minimum(g[grow], previous[grow])
    clear = ~p["blocked"] & ~hardware & ~glints
    # Close isolated screentone holes without filling an unrecognised loop.
    interior = _fill(inner) & _dilate(inner, max(1.0, 0.013 * L))
    permitted = (interior | border) & obj & clear
    allowed = permitted & (g > 145)
    sheen[~permitted] = 0
    # Keep a narrow safety margin on the silhouette and around pen strokes.
    edge = _distance(allowed)
    outer = _distance(obj)
    support = np.minimum(
        _smoothstep(0.006 * L, 0.024 * L, edge), _smoothstep(0.010 * L, 0.034 * L, outer)
    )
    # Small loose islands do not convey material identity.
    selected = np.zeros_like(g, U)
    for bit, sl, _ in _components(support > 0.0, 0.005 * L**2):
        selected[sl][bit] = 1
    support *= selected
    support *= 1.0 - 0.35 * sheen.astype(F) / 255.0
    confidence = np.rint(support * 255.0).astype(U)
    mask = confidence >= 128
    stats.update(
        support_pixels=int(permitted.sum()),
        soft_pixels=int(np.count_nonzero(confidence)),
        core_pixels=int(mask.sum()),
        excluded_metal=int(hardware.sum()),
        excluded_glints=int(glints.sum()),
        sheen_pixels=int((sheen >= 128).sum()),
        core_fraction=float(mask.sum() / obj.sum()),
    )
    if stats["core_fraction"] < 0.36:
        return None
    arrays = dict(
        mask=mask.astype(U),
        support=permitted.astype(U),
        confidence=confidence,
        hardware=hardware.astype(U),
        glints=glints.astype(U),
        sheen=sheen,
    )
    arrays["outside"] = _outside_veto(p, obj, inner, arrays)
    stats["outside_pixels"] = int(arrays["outside"].sum())
    return arrays


def _source_samples(p, sign, stats):
    """Offer matte proximal samples, confined to verified crossing transects.

    Weights combine depth away from boundaries, local tone, same-owner support
    and the skin field. A changed initial material weakens the score. The
    current material and any supplied locks are strict.
    """
    g, L, half = p["g"], p["L"], p["half"]
    u, prox = p["u"], -p["v"] * sign - half
    lanes = p["lanes"]
    idx = np.clip(np.floor((u + 0.36) * len(lanes) / 0.72), 0, len(lanes) - 1).astype(np.int32)
    eligible = (
        (np.abs(u) < 0.39) & (prox > 0.035) & (prox < 0.82) & (g > 121) & ~p["context_blocked"]
    )
    if "mat" in p:
        eligible &= p["mat"] == 1
    elif p["touch"] is not None:
        eligible &= p["touch"]
    owner = stats.get("proximal_owner", 0)
    if "owners" in p:
        if not owner or stats.get("owner_support", 0.0) < 0.6:
            return []
        eligible &= p["owners"] == owner
    weight = np.ones_like(g, F)
    if "field" in p:
        eligible &= p["field"] > 0.10
        weight *= 0.45 + 0.55 * _smoothstep(0.10, 0.52, p["field"])
    if "prior" in p:
        weight[p["prior"] != 1] *= 0.78
    depth = _distance(eligible)
    mean = cv2.GaussianBlur(g, (0, 0), max(1.0, 0.026 * L)).astype(F)
    matte = _smoothstep(153.0, 190.0, mean) * (1.0 - _smoothstep(220.0, 247.0, mean))
    weight *= matte * _smoothstep(0.022 * L, 0.115 * L, depth)
    weight *= 1.0 - 0.30 * _smoothstep(0.22, 0.80, prox)
    weight *= 1.0 - 0.22 * _smoothstep(0.08, 0.38, np.abs(u))
    weight *= np.exp(-0.5 * ((g.astype(F) - mean) / 19.0) ** 2)
    weight[~eligible | ~lanes[idx] | (np.abs(u) >= 0.36) | (g > 244) | (g < 158)] = 0.0
    samples = []
    x0, y0 = p["origin"]
    for _ in range(10):
        _, score, _, (x, y) = cv2.minMaxLoc(weight)
        if score < 0.30:
            break
        samples.append(
            dict(
                x=int(x + x0),
                y=int(y + y0),
                weight=float(score),
                owner=int(owner),
                gray=int(g[y, x]),
                clearance=float(depth[y, x]),
                field=float(p["field"][y, x]) if "field" in p else None,
                prior_match=bool(p["prior"][y, x] == 1) if "prior" in p else None,
            )
        )
        cv2.circle(weight, (x, y), int(round(0.085 * L)), 0.0, -1)
    return samples


def detect(
    g,
    prior=None,
    mat=None,
    field=None,
    lock=None,
    claims=None,
    owners=None,
    *,
    diagnostics=None,
    stop=lambda: False,
):
    """Return one dict per supported surface, ordered by evidence.

    All image outputs have the shape of the source. Mask, support, outside, hardware and
    glints are uint8 0/1 arrays. Confidence is a uint8 0..255 feathered
    mask, not a calibrated probability. Stats includes the directed normal,
    evidence along transects and shape/contrast measurements. Optional
    diagnostics is a mutable list, appended once per tested direction.
    Support reaches the inner edge and includes antialiased internal marks.
    Hardware and glints are veto masks only, never color assignments.
    Outside vetoes detached bright slivers erroneously labelled skin.
    Sheen is a uint8 0..255 estimate of broad illumination within support.
    Confidence includes a light attenuation from sheen.
    """
    inputs = _properties(g, prior, mat, field, lock, claims, owners)
    hits = []
    bands = _bands(g)
    if len(bands) > 32:
        return []
    for r in bands:
        if stop():
            raise InterruptedError("Проверка контура манжеты остановлена")
        p = _patch(inputs, r)
        if p is None:
            continue
        for sign in (-1, 1):
            stats = dict(
                center=r["center"].tolist(),
                band_width=r["width"],
                band_height=r["height"],
                band_cutoff=r["cutoff"],
                normal=(p["axis"] * sign).tolist(),
                connected=False,
            )
            if diagnostics is not None:
                diagnostics.append(stats)
            fail = _connection(p, sign, stats)
            if fail:
                stats["reason"] = fail
                continue
            stats["connected"] = True
            tested = _surface(p, sign, stats)
            if tested is None:
                stats["reason"] = "no_stable_closed_contour"
                continue
            obj, component = tested
            details = _trimmings(p, obj, component, stats)
            if details is None:
                stats["reason"] = "ambiguous_interior"
                continue
            inner, hardware = details
            need = 3 if p["touch"] is None or "field" not in p else 2
            if stats["repeated_disks"] < need:
                stats["reason"] = "no_repeatable_hardware"
                continue
            arrays = _surface_masks(p, obj, inner, hardware, stats)
            if arrays is None:
                stats["reason"] = "no_clear_surface"
                continue
            score = (
                stats["roundness"]
                + stats["solidity"]
                + stats["continuous_span"]
                + stats["edge_dark"]
                + stats["adjacent_iou"]
            )
            stats["samples"] = _source_samples(p, sign, stats)
            stats["reason"] = "accepted"
            hits.append((score, stats, p["sl"], arrays))
            if len(hits) > 8:
                return []
    out = []
    for score, stats, sl, arrays in sorted(hits, key=lambda a: -a[0]):
        core = arrays["mask"]
        if any(np.count_nonzero(core & prev["mask"][sl]) > 0.4 * core.sum() for prev in out):
            stats["reason"] = "duplicate"
            continue
        if len(out) >= 4:
            return []
        result = dict(stats=stats)
        for k, array in arrays.items():
            dest = np.zeros_like(g, U)
            dest[sl] = array
            result[k] = dest
        out.append(result)
    return out
