"""Shade the existing surface without pasting pixels from a shifted colour draft.

Choose between a shared tonal distribution and local detail using correlation
of normalized, in-mask averages. The chroma and exposure passes both start
from the verified image. Overlap is reconciled once before the stroke audit.
"""

import numpy as np
import cv2
from . import moss_light as ml, press_chroma as color, press_edges as pe
from . import press_tint, press_relief_guard as guard
from . import press_inlay
from mip.press_islands import (
    boundaries,
    cells,
    describe,
    in_view,
    outlined_marks,
    ramp,
    rivals,
    unit,
)

REVISION = "exposure-4"


def blur(ix, features, mask, sigma):
    y, x = ix
    yt, xt = y - int(y.min()), x - int(x.min())
    roi = np.zeros((int(yt.max()) + 1, int(xt.max()) + 1, len(features) + 1), "f")
    roi[yt, xt, : len(features)] = np.stack(features, 1) * mask[:, None]
    roi[yt, xt, -1] = mask
    k = int(np.ceil(sigma * 2)) * 2 + 1
    z = cv2.GaussianBlur(roi, (k, k), sigma, borderType=cv2.BORDER_CONSTANT)[yt, xt]
    return (z[:, :-1] / np.maximum(0.001, z[:, -1:])).T


def reflect(y, ab):
    # Lab chroma is specified at the actual print level. Project to gamut
    # at fixed Y. Taking RGB-constant deltas darkens saturated pigment twice.
    lstar = cv2.cvtColor(
        (np.repeat(y[:, None], 3, 1) * (1.0 / 255.0)).astype("f")[None], cv2.COLOR_RGB2LAB
    )[0, :, 0]
    values = np.column_stack([lstar, ab]).astype("f")
    pixels = cv2.cvtColor(values[None], cv2.COLOR_LAB2RGB)[0] * 255.0
    tint = pixels - (pixels @ np.float32([0.299, 0.587, 0.114]))[:, None]
    return pe.exact(color.compress(y, tint)[None], y[None])[0]


def _witness(reference, center):
    """Support rotation from actual independent material decisions."""
    if reference is None:
        return 0.0
    sample = color.lab(reference)[:, 1:]
    direction, amount, coverage, coherence = describe(sample)
    return (
        ramp(amount, 5, 14)
        * ramp(direction @ center, 0.72, 0.92)
        * ramp(coverage, 0.42, 0.78)
        * ramp(coherence, 0.62, 0.9)
    )


def dye_support(p, second, idx, ok, center, val, c, quality, d):
    # A stable saturated surface should keep its character and rich shading.
    # Near neutrals are strongly affected by reflected light. Verify pigment
    # separately rather than interpreting the reflected hue as a new dye.
    strength = max(ramp(min(val, c), 22, 29), ramp(c, 24, 31) * ramp(val, 9, 16)) * ramp(
        min(quality, d), 0.87, 0.94
    )
    if strength >= 0.995:
        return 1.0
    support = max(
        _witness(a[idx][ok], center) for a in (p.precise, p.context, second) if a is not None
    )
    return float(max(support, strength))


def pigment(
    rgb, level, delta, ink, sat, key, neutral, center, u, val, c, gap, quality, d, trust_color
):
    y = level - delta
    if neutral:
        dest = rgb.astype("f") - delta[:, None]
        return pe.exact(np.uint8(np.rint(dest).clip(0, 255))[None], y[None])[0]
    # An independent observation or a coherent, saturated surface is
    # required to rotate the hue while intensifying a shadow.
    factor = key * ramp(np.abs(delta), 1.0, 9.0) * trust_color
    source = unit(ink)
    agreed = ramp(source @ center, 0.73, 0.96) * ramp(sat, 5.0, 14.0) * factor
    trust = ramp(u @ center, 0.89, 0.98) * ramp(min(quality, d), 0.89, 0.968)
    blend = 0.77 * trust * agreed
    axis = unit(source + blend[:, None] * (center - source))
    rich = ramp(c - val, 5.0, 15.0) * ramp(c, 18.0, 29.0)
    budget = np.clip((c - val) * (0.68 + 0.15 * rich) + 0.013 * gap, 0.0, 10.0 + 4 * rich)
    amount = sat + np.minimum(sat * (0.38 + 0.15 * rich), budget) * factor
    dest = reflect(y, axis * amount[:, None])
    return dest


def cushion(idx, block, span):
    y, x = idx
    if not block.any():
        return 1.0
    y0, x0 = y - y.min(), x - x.min()
    box = np.ones((int(y0.max()) + 1, int(x0.max()) + 1), "u1")
    box[y0[block], x0[block]] = 0
    dist = cv2.distanceTransform(box, cv2.DIST_L2, 5)[y0, x0]
    ratio = np.minimum(1.0, dist / span)
    return ratio * ratio * (3.0 - 2.0 * ratio)


def tone(p, image, held, g, field, raw, idx, h, second=None):
    y, x = idx
    if h.sum() < 270:
        return
    ok = h & ~held[idx]
    if ok.sum() < 0.70 * h.sum():
        return
    gray = g[idx].astype("f")
    if (gray[ok] >= 169).mean() < 0.75:
        return
    mat = p.mat[idx]
    prior = p.prior[idx]
    material = ((mat == 3) | (mat == 10)) & ((prior == 3) | (prior == 10))
    skin = field[idx]
    if (mat[ok] > 0).mean() < 0.65:
        return
    rgb = image[idx]
    paint = raw[idx]
    ink = color.lab(rgb)[:, 1:]
    a = color.lab(paint)[:, 1:]
    u, val, frac, quality = describe(ink[ok])
    center, c, prop, d = describe(a[ok])
    axis = unit(0.67 * u + 0.33 * center)
    sat = color.norm(ink)
    war = color.norm(a)
    level = ml.luma(rgb[None])[0].astype("f")
    proposed = ml.luma(paint[None])[0].astype("f")
    A, B, C = np.percentile(level[ok], [12, 50, 88])
    E, F, G = np.percentile(proposed[ok], [12, 50, 88])
    gap = B - F
    gain = G - E - (C - A)
    neutral = val < 12 and c < 14 and A > 95 and B > 138 and (G - E) > 40 and (C - A) > 17
    # Estimate light from one interior. Object logits are evidence about the region,
    # never the silhouette to stamp onto the result.
    strong = (
        val >= 19
        and c >= 17
        and frac > 0.86
        and prop > 0.86
        and u @ center > 0.9
        and d > 0.96
        and quality > 0.95
        and np.median(skin[ok]) < -0.18
    )
    confident = (
        strong and np.mean(skin[ok] > -0.04) < 0.075 and np.mean(np.isin(mat[ok], [3, 10])) > 0.84
    )
    if neutral:
        if np.mean(skin[ok] > 0) > 0.38:
            return
        if np.median(color.norm(ink[ok])) > 13 or np.median(color.norm(a[ok])) > 15:
            return
        if np.mean((war[ok] > 21) | (sat[ok] > 17)) > 0.12:
            return
    else:
        if (
            val < 6
            or c < 10
            or min(frac, prop) < 0.52
            or min(quality, d) < 0.88
            or u @ center < 0.83
        ):
            return
        if (material[ok].mean() < 0.67 and not confident) or np.mean(skin[ok] > -0.04) > 0.19:
            return
    # A second material boundary can live inside one ink island.
    # An opposing colour family in the independent pass vetoes the merged island.
    alt = color.lab(p.precise[idx][ok])[:, 1:]
    _, _, support, similar = describe(alt)
    if support > 0.58 and similar < 0.53 and np.mean(color.norm(alt) > 12) > 0.22:
        return
    if neutral:
        body = (mat[ok] == 1) & (prior[ok] == 1)
        if body.mean() > 0.48 and np.mean(skin[ok] > 0.1) > 0.115:
            return
        if d < 0.72 and c > 10 and val > 6 and quality > 0.88:
            return
        if val >= 6 and c >= 6 and u @ center < 0.46:
            return
    if gap < 8 and gain < 15:
        return
    if gap < 0 or max(gap * 0.52, gain * 0.45) < 8:
        return
    if neutral:
        trust = (
            ramp(26.0 - sat, 0.0, 10.0)
            * ramp(33.0 - war, 0.0, 12.0)
            * ramp(0.42 - skin, 0.04, 0.22)
        )
    else:
        trust = np.maximum(ramp(unit(ink) @ axis, 0.31, 0.81), ramp(8.0 - sat, 0.0, 5.0))
        trust *= np.maximum(ramp(unit(a) @ axis, 0.2, 0.77), ramp(8.0 - war, 0.0, 5.0))
        trust *= ramp(0.12 - skin, 0.0, 0.20)
        if not confident:
            trust *= np.where((mat == 1) & (prior == 1), 0.2, 1.0)
    # The in-mask average cannot decide the colour of the centre pixel.
    # Retain even a tiny contrasting emblem corroborated in another view.
    agreed = (sat >= 21) & (war >= 21) & ((unit(ink) * unit(a)).sum(axis=1) > 0.80)
    if neutral:
        rival = agreed | ((sat >= 21) & rivals(p, idx, None, ok))
    else:
        rival = rivals(p, idx, axis, ok) | (agreed & (unit(ink) @ axis < 0.46))
    accept = ~held[idx] & (gray >= 139) & ~rival
    normal = accept & ok & (trust > 0.55)
    if normal.sum() < 0.63 * ok.sum():
        return
    sigma = float(np.clip(np.sqrt(float(ok.sum())) * 0.051, 2.1, 10.0))
    paper = gray > 202
    valid = accept.copy()
    if (paper & normal).sum() > 0.6 * normal.sum():
        valid &= paper
    wt = valid * trust + accept * 0.05
    old, art = blur(idx, [level, proposed], wt, sigma)
    weight = blur(idx, [trust], accept, max(2.0, sigma * 0.79))[0]
    a0 = old[normal]
    a1 = art[normal]
    corr = float(((a0 - a0.mean()) * (a1 - a1.mean())).mean() / max(1.0, a0.std() * a1.std()))
    if corr < 0.34 and not strong:
        return
    difference = old - art
    local = B - old
    # Predict scene-wide exposure from the common tone distribution.
    # Local shading at the scale of the material only if the gradients agree.
    evidence = ramp(corr, 0.28, 0.84) * 0.92
    bias = np.clip(gap * (1.0 - evidence) + evidence * difference, -18.0, 136.0)
    gainterm = max(0.0, min(0.48, gain / max(C - A, 20) * 0.4))
    limit = 92.0 if strong or neutral else 47.0
    want = bias * 0.68 + gainterm * local
    if corr > 0.68 and (neutral or strong):
        fine, gloss = blur(idx, [level, proposed], wt, max(1.7, sigma * 0.35))
        softness = ramp(corr, 0.68, 0.94)
        want += 0.44 * softness * (fine - gloss - difference)
    want = limit * np.tanh(np.maximum(-9.0, want) / (limit * 0.95))
    key = np.minimum(1.0, gray / 200.0) * ramp(level, 38, 128) * ramp(255 - level, 1.0, 15.0)
    key *= ramp(weight, 0.15, 0.86) * ramp(0.35 - skin, 0.0, 0.20)
    # Do not attenuate according to the point grey value a second time.
    # A steep curve here creates a bright halo around weak interior hatching.
    key *= accept
    block = (held[idx] & (skin > 0.03)) | rival
    if np.any(block):
        span = np.clip(np.sqrt(float(h.sum())) * 0.18, 9.0, 32.0)
        key *= cushion(idx, block, span)
    # High-chroma yellows lose apparent purity quickly at lower light levels.
    # Retain soft shadows on light pigment, preserve specular highlights.
    if not neutral:
        warm = max(0.0, float(center[1])) ** 3 * ramp(val, 8.0, 19.0) * ramp(gap, 14.0, 55.0)
        want -= 0.48 * warm * np.maximum(want, 0.0)
    shade = want * key
    shade = np.clip(shade, -0.8 * (255 - level), level * 0.412)
    use = accept & (np.abs(shade) >= 1.1)
    if np.count_nonzero(use) < 0.075 * ok.sum():
        return
    delta = np.rint(shade[use])
    pigment_weight = 0.0 if neutral else dye_support(p, second, idx, ok, center, val, c, quality, d)
    out = pigment(
        rgb[use],
        level[use],
        delta,
        ink[use],
        sat[use],
        key[use],
        neutral,
        center,
        u,
        val,
        c,
        gap,
        quality,
        d,
        pigment_weight,
    )
    proof = dict(
        statistical=bool(corr < 0.34),
        neutral=bool(neutral),
        pigment_support=round(pigment_weight, 3),
        n=int(use.sum()),
        c=round(c, 1),
        base=round(val, 1),
        gap=round(float(gap), 1),
        corr=round(corr, 3),
        strength=round(float(shade[use].mean()), 2),
    )
    return (y[use], x[use]), out, proof


def paint(p, image, held, base, draft, auxiliary, field, stop=lambda: False):
    rows = []
    g = p.g
    letters, ink_areas = outlined_marks(g, stop)
    regions, held = boundaries(p, field, held | letters)
    out = image.copy()
    for i, idx, h, box in cells(g, stop):
        if not in_view(p, idx, held, regions):
            continue
        result = tone(p, image, held, g, field, draft, idx, h, auxiliary)
        if result is None:
            continue
        sites, new, proof = result
        rows.append(dict(proof, no=i, box=box, is_pigment=False))
        out[sites] = new
    # Draw both proposals from the original, reconcile at common exposure.
    for j, key, inside, box in cells(g, stop, pigment=True):
        if not in_view(p, key, held, regions):
            continue
        result = press_tint.attempt(p, image, held, g, field, draft, auxiliary, key, inside)
        if result is None:
            continue
        pos, bright, status = result
        shadow = out[pos]
        c = color.norm(color.lab(bright)[:, 1:])
        s = color.norm(color.lab(shadow)[:, 1:])
        take = c > s + 0.25
        if not np.any(take):
            continue
        area = tuple(i[take] for i in pos)
        y1 = ml.luma(bright[take][None])[0]
        y2 = ml.luma(shadow[take][None])[0]
        fade = np.maximum(y1 - y2, 0)
        new = pe.exact(
            np.uint8(np.clip(bright[take].astype("f") - fade[:, None], 0, 255))[None],
            (y1 - fade)[None],
        )[0]
        out[area] = new
        rows.append(dict(status, no=j, box=box, n=int(take.sum()), is_pigment=True))
    if not rows:
        return image, dict(status="no-evidence", changed=0)
    changed = np.any(out != image, 2)
    if not changed.any():
        return image, dict(status="abstained", changed=0)
    paper, bands = press_inlay.printed(g, image, changed, stop)
    if np.any(paper):
        out[paper] = image[paper]
        changed &= ~paper
        if not changed.any():
            return image, dict(status="abstained", changed=0, trim=bands)
    lock = ~changed | held
    out, diagnostics = guard.project(p, image, out, base, lock, stop)
    changed = int(np.any(out != image, 2).sum())
    return out, dict(
        status="hypothesis" if changed else "abstained",
        changed=changed,
        views=rows,
        guard=diagnostics,
        marks=ink_areas,
        trim=bands,
        revision=REVISION,
    )
