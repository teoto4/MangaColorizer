"""Recover depth and existing hues lost in printing the background.

Use registered layers at the *same* location. The two MOSS inputs
share a colour pass and are not independent semantic evidence. No
artwork, shapes or coordinates from the unregistered draft are used.
Unassigned pixels are candidates, not proven scenery. A separate local
inspection can exclude lettering and figures missed at full-page scale.
"""

import numpy as np
import cv2
from . import moss_light as ml, press_light as pl, press_pigment as pg, press_chroma as color
from . import panel_evidence, press_exposure as ex, press_islands as islands, press_inlay
from .press_islands import ramp

VERSION = "atmosphere-2"


def mean(a, r):
    return cv2.boxFilter(a, cv2.CV_32F, (2 * r + 1, 2 * r + 1))


def feather(distance, left, right):
    x = ramp(distance, left, right)
    return x * x * (3 - 2 * x)


def field(p, held, skin, stop):
    g = p.g
    scale = np.clip(min(g.shape) / 1250.0, 0.65, 2.4)
    q = max(5, int(np.rint(scale * 9)))
    human = (p.mat != 0) | (p.prior != 0) | (p.claims != 0) | (p.owners != 0) | (skin > -0.115)
    for rec in p.portraits:
        for key in ("face", "head"):
            if rec.get(key):
                x, y, r, b = map(int, rec[key])
                human[max(0, y) : b, max(0, x) : r] = True
    pg._poll(stop)
    regs = pg.sc._panels(g.shape, p.layout["panels"], g.shape[::-1])
    safe = ~human & ~held & (regs != 0) & ~pg.sc._boundaries(regs) & ~p.lock
    # Do not let a change follow the rectangular outline of a detected panel.
    solids = human | (regs == 0) | pg.sc._boundaries(regs)
    quiet = mean(held.astype("f"), 3) >= 0.75
    solids |= quiet
    avoid = cv2.distanceTransform(np.uint8(~solids), cv2.DIST_L2, 5)
    reach = feather(avoid, 0.0, float(q) + 3.0) * ramp(-skin, 0.115, 0.41)
    # A tiny unsupported class speck can put a bright dot onto a flat
    # surface. Leave the classification untouched and fade the local
    # adjustment over a much wider stretch than the normal edge feather.
    support = mean(np.float32(human), q * 2)
    specks = human & (support < 0.083)
    if specks.any():
        clearance = cv2.distanceTransform(np.uint8(~specks), cv2.DIST_L2, 5)
        reach *= 0.032 + 0.968 * feather(clearance, float(q) * 0.7, float(q) * 8.0)
    reach *= 1.0 - pl.figure_support(p, q) * 0.93
    return q, safe, reach


def notes(g, scale, stop):
    # Dense glyphs and white inset lettering survive without a bubble or OCR.
    cover = np.zeros_like(g, "u1")
    for polarity, marks in enumerate((g < 137, g >= 211)):
        pg._poll(stop)
        open_ = np.uint8(marks)
        if cv2.countNonZero(open_[:, 1:] & (1 - open_[:, :-1])) > 750000:
            raise ValueError("Слишком много штрихов")
        n, L, stats, _ = cv2.connectedComponentsWithStats(open_, connectivity=8)
        if n > 165000:
            raise ValueError("Слишком много печатных участков")
        d = cv2.distanceTransform(open_, cv2.DIST_L2, 5)
        lengths = np.maximum(stats[:, 2], stats[:, 3])
        size = stats[:, 4]
        thick = np.bincount(L[d > max(1.34, 1.52 * scale)], minlength=n)
        group = (
            (size >= max(16, 26 * scale**2)) & (size < 5250 * scale**2) & (lengths < 178 * scale)
        )
        glyph = group & (lengths >= 9 * scale) & (thick >= np.maximum(4, 0.05 * size))
        # A compact dot or part of a slash can be thinner.
        glyph |= (
            group & (lengths >= 7 * scale) & (lengths < 26 * scale) & (size >= 0.21 * lengths**2)
        )
        if polarity:
            # Very small white-on-dark sound marks may be only a few
            # pixels wide. Include their disconnected strokes and dots.
            glyph |= (
                (size >= max(6, 7 * scale**2)) & (lengths >= 3 * scale) & (lengths < 21 * scale)
            )
        glyph[0] = False
        cover |= np.uint8(glyph[L])
        del L, d
    radius = max(4, round(7 * scale))
    wide = cv2.dilate(
        cover, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    )
    return wide > 0


def centres(p, image, first, stop):
    g = p.g
    scale = float(np.clip(min(g.shape) / 1250.0, 0.65, 2.4))
    labels, _ = islands.outlined_marks(g, stop)
    h, w = g.shape
    side = round(8 * scale)
    words = labels | notes(g, scale, stop)
    for box in list(getattr(p, "captions", ()) or ()) + [
        q["rect"] for q in p.layout.get("texts", [])
    ]:
        x, y1, r, b = map(int, box)
        words[max(0, y1 - side) : min(h, b + side), max(0, x - side) : min(w, r + side)] = True
    pg._poll(stop)
    air = np.uint8(g >= 230)
    if cv2.countNonZero(air[:, 1:] & (1 - air[:, :-1])) > 750000:
        raise ValueError("Слишком много светлых участков")
    n, L, stats, _ = cv2.connectedComponentsWithStats(air, connectivity=4)
    if n > 165000:
        raise ValueError("Слишком много светлых участков")
    size = np.maximum(stats[:, 4], 1)

    def share(z):
        return np.bincount(L[z], minlength=n) / size

    y = ml.luma(image)

    # Estimate the protected fraction continuously. Single-unit
    # channel changes do not switch a whole component on or off.
    def pool(value):
        return np.bincount(L.ravel(), weights=value.ravel(), minlength=n) / size

    white = pool(ramp(y, 203, 231))
    flare = pool(ramp(y - first, 24, 55) * ramp(y, 198, 226))
    speech = pool(
        (1.0 - ramp((image.max(2) - image.min(2)).astype("f"), 4, 21)) * ramp(y, 230, 252)
    )
    keep = np.maximum.reduce(
        [
            ramp(speech, 0.39, 0.68),
            ramp(flare, 0.20, 0.5),
            ramp(share(words), 0.18, 0.48) * ramp(white, 0.42, 0.71),
        ]
    )
    keep[0] = 0.0
    radius = max(3, round(4.5 * scale))
    wide = cv2.dilate(
        keep.astype("f")[L],
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)),
    )
    wide[words] = 1.0
    return wide


def _inspected(g, evidence, reach, q):
    # Restrict colour-only changes to panels actually inspected. A rectangle
    # edge must not become a visible border, even inside a giant panel.
    seen = np.zeros(g.shape, "u1")
    for view in evidence.get("views", ()):
        x, t, r, b = view["rect"]
        seen[t:b, x:r] = 1
    distance = cv2.distanceTransform(seen, cv2.DIST_L2, 5)
    consent = reach * feather(distance, 0.0, float(q) + 7.0)
    return consent


def _coherent(take, q, force, thumb, fit, now, was, amount):
    # Some washes reach paper white in print but keep a weak, precisely
    # aligned hue. Use neighbours only as evidence of spatial support.
    # No neighbour donates chroma, position, lightness, or semantic labels.
    same_hue = feather(fit, 0.74, 0.96) * feather(was, 7.0, 16.0)
    concord = same_hue * feather(now, 0.62, 2.4)
    signal = concord * thumb * ramp(amount[take], 5.0, 25.0)
    local = np.zeros(take.shape, "f")
    local[take] = signal
    broad = feather(mean(local, max(3, q))[take], 0.20, 0.67)
    del local
    return signal * (0.47 + 0.53 * broad) * feather(force, 0.04, 0.32)


def _excess(p, take, y, force, plain, guide, axis, pigment, was):
    # The registered Precise layer may preserve a colour that was weak
    # in MOSS. It can only veto an attenuation, never supply pigment.
    want = color.norm(pigment)
    cue = color.norm(color.lab(p.candidate[take])[:, 1:])
    support = np.maximum(cue, was)
    same = ramp((plain * axis).sum(1) / np.maximum(guide, 0.1), 0.31, 0.84) * ramp(guide, 4.0, 14.0)
    # A vivid surface can have competing estimates of *how* vivid its
    # saturated colour is. Keep such a hue when both prints support it.
    vivid = feather(np.minimum(want, guide), 22.0, 36.0)
    same *= 1.0 - ramp(guide - support, 5.0, 21.0) * (1.0 - vivid)
    quiet = force * (1.0 - ramp(support, 12.0, 26.0)) * (1.0 - same)
    quiet = np.minimum(1.0, quiet * 1.35)
    quiet *= ramp(y[take], 65.0, 110.0) * (1.0 - ramp(y[take], 234.0, 245.0))
    boost = np.minimum(12.0, np.maximum(0.0, want - (1.05 * support + 0.61)))
    # Retain low saturation and the direction of local variations. Even if
    # every other layer is grey, do not flatten a coloured ramp to grey.
    return want, np.minimum(boost * quiet, 0.62 * np.maximum(0.0, want - 8.9))


def propose(root, p, image, held, skin, stop):
    pg._poll(stop)
    g = p.g
    first = ml.luma(p.unaltered)
    y = ml.luma(image)
    candidate = ml.luma(p.candidate)
    amount = y - np.maximum(first, candidate)
    if not np.any((amount > 1.5) & ~held):
        return image, dict(status="no-light")
    q, free, reach = field(p, held, skin, stop)
    if np.count_nonzero(free & (amount > 1.5)) < 100:
        return image, dict(status="no-light")
    burn = centres(p, image, first, stop)
    reach *= 1.0 - mean(burn, 3)
    reach *= 1.0 - burn
    dense = cv2.distanceTransform(np.uint8(burn < 0.99), cv2.DIST_L2, 5)
    reach *= 0.15 + 0.85 * feather(dense, 0.0, float(q) * 2.8)
    del dense
    free &= burn < 1.0
    if np.count_nonzero(free) < 900:
        return image, dict(status="no_interiors")
    priority = free & (reach > 0.18) & (g > 52) & (amount > 1.5)
    evidence = panel_evidence.inspect(root, p, priority, stop)
    text, figures = panel_evidence.caution(g, evidence["proposals"])
    bodyguard = figures | text
    if np.any(bodyguard):
        free &= ~bodyguard
        away = cv2.distanceTransform(np.uint8(~bodyguard), cv2.DIST_L2, 5)
        reach *= feather(away, 0.0, float(q) + 7.0)
    pg._poll(stop)
    gain = (1.03 + 0.16 * ramp(amount, 5.0, 24.0)) * reach * ramp(y, 42, 110.0)
    consent = _inspected(g, evidence, reach, q)
    light = free & (g > 52) & (amount * gain > 1.0)
    near = (consent > 0.10) & (y > 65) & (y < 245)
    near &= (image.max(2) - image.min(2)) >= 3
    take = light | (free & near & (g > 52))
    if int(take.sum()) > 1600000:
        take = light
    sites = int(take.sum())
    if sites < 100:
        return image, dict(status="no-evidence", evidence=evidence)
    if sites > 1600000:
        return image, dict(status="budget", evidence=evidence)
    force = consent[take]
    del burn, free, first, priority, reach, bodyguard, figures, text, near, consent
    old = image[take]
    ab = color.lab(old)[:, 1:]
    now = color.norm(ab)
    u = color.lab(p.unaltered[take])[:, 1:]
    was = color.norm(u)
    axis = ab / np.maximum(now[:, None], 0.1)
    unit = u / np.maximum(was[:, None], 0.1)
    fit = (unit * axis).sum(1)
    agreement = ramp(fit, 0.5, 0.92) * ramp(now, 1.0, 7.0)
    # Colour is inherited along an already printed hue. The draft cannot
    # lend a silhouette to blank paper, nor cast colour across any contour.
    alive = agreement * ramp(was, 5.0, 16.0)
    thumb = feather(y[take], 203.0, 233.0) * feather(g[take].astype("f"), 210.0, 233.0)
    restore = _coherent(take, q, force, thumb, fit, now, was, amount)
    agreement = np.maximum(agreement, restore)
    alive = np.maximum(alive, restore)
    mass = 1.0 - thumb * (1.0 - alive)
    strength = gain[take] * mass * light[take]
    pg._poll(stop)
    plain = color.lab(p.precise[take])[:, 1:]
    guide = color.norm(plain)
    clear = thumb * feather(candidate[take], 183.0, 214.0) * (1.0 - ramp(guide, 5.0, 19.0))
    strength *= 1.0 - 0.33 * clear * (1.0 - 0.56 * restore)
    strength = np.minimum(strength, 1.19 - 0.19 * restore)
    delta = np.minimum(np.minimum(np.maximum(0.0, amount[take]), 0.29 * y[take]), 68.0) * strength
    new = delta >= 1.0
    target = y[take] - np.rint(delta) * new
    add = np.maximum(0.0, np.minimum(14.0 + 9.0 * restore, was - now)) + (
        0.23 - 0.13 * restore
    ) * np.minimum(was, now)
    add *= strength * agreement
    pigment = ab + (add * new)[:, None] * unit
    want, trim = _excess(p, take, y, force, plain, guide, axis, pigment, was)
    pigment *= 1.0 - (trim / np.maximum(want, 1.0))[:, None]
    pg._poll(stop)
    rgb = ex.reflect(target, pigment)
    out = image.copy()
    valid = new | (trim >= 0.84)
    patch = old.copy()
    patch[valid] = rgb[valid]
    out[take] = patch
    keep, _ = press_inlay.printed(g, image, take, stop)
    out[keep] = image[keep]
    return out, dict(
        status="proposal",
        sites=sites,
        quieted=int((trim >= 0.84).sum()),
        coherent=int(((restore > 0.4) & new).sum()),
        clear=int(((clear > 0.4) & new).sum()),
        mean_request=float(delta.mean()),
        peak_request=float(delta.max()),
        mean_chroma_request=float(add.mean()),
        evidence=evidence,
    )
