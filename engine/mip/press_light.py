"""Lighting for the opt-in print finish. All maps stay on the original pixel grid.

Derive the paper level from Precise and illumination from the registered colour
donor. Colours on nearly black strokes should not jump to the underlying version
just because the transfer becomes weaker in deep shadow.
"""

from types import SimpleNamespace
import cv2
import numpy as np
from . import moss_detail as md, moss_light as ml, surface_warmth as sw


def ramp(x, a, b):
    v = np.clip((x - a) / (b - a), 0, 1)
    return v * v * (3.0 - 2.0 * v)


def blur(x, w):
    return cv2.boxFilter(x, -1, (2 * w + 1, 2 * w + 1), borderType=cv2.BORDER_REPLICATE)


def exact(dest, ref):
    """Correct only integer rounding, including saturated channels."""
    y = ml.luma(dest)
    for n in range(2):
        bad = y != ref
        if not bad.any():
            break
        adj = ref[bad].astype('int16') - y[bad].astype('int16')
        tmp = np.clip(dest[bad].astype('int16') + adj[:, None], 0, 255).astype('uint8')
        dest[bad] = tmp
        y = ml.luma(dest)
    bad = y != ref
    if bad.any():
        dest[bad] = np.uint8(ref[bad, None])
    return dest


def chroma(y, img):
    return img.astype('f') - y[:, :, None]


def nm(a):
    return np.sqrt(np.maximum(0, (a * a).sum(axis=2)))


def dots(a, b):
    return (a * b).sum(axis=2)


def paint(x, v):
    return x * v[:, :, None]


def mix(x, z, v):
    return x + paint(z - x, v)


def measured(p, raw, aligned=None):
    """Estimate colour fields from this registration and this input only."""
    g = p.g.astype('f')
    h, w = g.shape
    a = ml.luma(p.precise)
    y = ml.luma(p.candidate)
    uv = chroma(y, p.candidate)
    pr = chroma(a, p.precise)
    field, q, info, rgb = ml.donor_field(p.g, raw, retry=md.retry, include_rgb=True)
    if aligned is not None and not np.array_equal(rgb, aligned):
        raise ValueError('Разные совмещения цвета для глаз и света')
    del rgb
    draft = field[:, :, 1:4].copy() * 1.27
    del field
    n = sw._night(p.g, p.layout['panels'], p.reports['light']['rows']).astype('f')
    sp = max(4, round(min(h, w) / 140))
    soft = max(2, round(sp * 0.38))
    sk = blur(((p.mat == 1) | (p.prior == 1)).astype('f'), soft)
    ha = blur(((p.mat == 3) | (p.prior == 3)).astype('f'), soft)
    cl = blur(((p.mat == 10) | (p.prior == 10)).astype('f'), soft)
    bc = blur(((p.mat == 0) & (p.prior == 0)).astype('f'), soft)
    features = ml.features(p.g.shape, p.portraits)
    open_ = 1.0 - features
    return SimpleNamespace(
        p=p,
        g=g,
        a=a,
        y=y,
        uv=uv,
        pr=pr,
        draft=draft,
        q=q,
        sp=sp,
        n=n,
        sk=sk,
        ha=ha,
        cl=cl,
        bc=bc,
        open_=open_,
        alignment=info,
    )


def paper(t):
    a, y, g = t.a, t.y, t.g
    sh = (a - y).clip(-120.0, 148.0)
    valid = ramp(g, 50, 151)
    contrast = ramp(sh, 5, 85) * ramp(a, 160, 226)
    # Match the perception of paper, allowing a page to keep its atmospheric lighting.
    top = ramp(a, 224, 255) * ramp(g, 200, 244)
    hp = blur(top, t.sp)
    shoulder = blur(top, 2 * t.sp)
    episode = (
        (0.43 + 0.4 * (1.0 - t.q) + 0.17 * contrast) * top * (0.31 + 0.46 * hp + 0.23 * shoulder)
    )
    fabric = 1.0 - 0.78 * t.sk - 0.23 * t.cl
    blend = (0.19 + 0.23 * contrast + 0.12 * top) * valid
    blend += 0.22 * valid
    # high-confidence paper may be lifted. Do not copy the darker facial shading from the other artist.
    blend *= 1.0 - 0.74 * t.ha
    blend *= 1.0 - 0.47 * t.sk - 0.23 * t.cl
    blend *= 1.0 - 0.61 * t.n
    blend += episode * np.clip(fabric - 0.83 * t.ha, 0, 1) * (0.73 - 0.40 * t.n)
    blend *= 0.32 + 0.68 * ramp(sh, -7, 7)
    blend = blur(np.minimum(0.98, blend), 2)
    # Restore fine texture erased by migration between two luma fields.
    detail = sh - blur(sh, 2)
    after = y + sh * blend + detail * (0.48 - 0.38 * blend) * ramp(np.abs(detail), 1.0, 12.0)
    after = ml.ink_floor(t.p.g, y, np.clip(after, 0.0, 255.0))
    after[t.p.lock] = y[t.p.lock]
    return np.rint(after)


def ink_tint(t, uv):
    # Derive a neutral boundary condition close to black ink. The earlier palette should not
    # flood shadows only because it is dark. Never move an edge, increase saturation or affect light.
    c = nm(uv)
    v = nm(t.draft)
    a = nm(t.pr)
    slope = 1.0 - ramp(t.g, 60, 143)
    ink = ramp(t.g, 31.0, 55.0)
    dark = ramp(blur((t.g < 135).astype('f'), t.sp), 0.19, 0.67)
    donor = ramp(a - 0.72 * v, 1.0, 17.0)
    agree = ramp(dots(uv, t.pr) / np.maximum(c * a, 1.0), -0.1, 0.84)
    lit = ramp(t.y, 32.0, 61.0)
    rated = ramp(c - np.minimum(0.89 * v, 17.0 - 7.0 * (1.0 - lit)), 1.0, 19.0)
    spare = ramp(c, 18.0, 43.0) * (1 - ramp(t.y, 43.0, 77.0))
    support = 1.0 - 0.33 * (1.0 - t.q) * (1.0 - t.sk)
    protect = (1 - t.ha * 0.78) * t.open_
    authority = slope * np.maximum(
        rated * dark * np.maximum(0.60, donor) * (0.57 + 0.43 * agree), spare
    )
    alpha = (authority * support) * protect
    alpha = np.maximum(blur(alpha, 1), alpha)
    neardark = (1.0 - ramp(t.g, 33.0, 57.0)) * ramp(c, 6, 26)
    alpha = np.maximum(alpha, neardark * (1.0 - t.ha * 0.76) * t.open_)
    limited = paint(
        t.draft, np.clip(np.minimum(c, t.y * 0.48) / np.maximum(1, v), 0, 1) * (0.18 + 0.82 * ink)
    )
    return mix(uv, limited, alpha.clip(0, 1))


def highlight(t, y):
    # Keep white details that are already visible on the line drawing and the precise result.
    g = t.g
    radius = t.sp
    clean = ramp(g, 214.0, 253.0) * ramp(t.a, 218.0, 250.0)
    mask = (g > 218) & (t.a > 208) & ~t.p.lock
    n, ids, s, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'), 8)
    a = s[:, 4].astype('f')
    a[0] = 0
    areas = a[ids] / (min(g.shape) / 1280) ** 2
    bright = (
        clean
        * (1 - ramp(areas, 256.0, 6900.0))
        * ramp(areas, 15.0, 166.0)
        * ramp(t.a - y, 23.0, 93.0)
    )
    near = blur(t.a, radius * 2)
    gate = ramp(t.a - near, 4.0, 32.0)
    protected = (1.0 - 0.67 * t.ha) * (1.0 - 0.61 * t.n)
    amount = bright * protected * (0.44 + 0.56 * gate)
    yy = y + blur(amount, 1) * np.maximum(0, t.a - y)
    return np.rint(yy)


def light_pass(p, raw, stop, *, aligned=None):
    """Pass seed. Re-gamut the two stages separately to protect small ink corrections."""
    t = measured(p, raw, aligned)
    uv = ink_tint(t, t.uv)
    low = exact(ml.gamut_map(t.y, uv), t.y)
    keep = p.lock | (t.g <= 32) | (np.max(np.abs(uv - t.uv), axis=2) < 0.5)
    low[keep] = p.candidate[keep]
    del uv, t.draft, t.uv, t.open_
    if stop():
        raise InterruptedError('Уточнение глубины тени остановлено')
    y = highlight(t, paper(t))
    y[p.lock | (t.g <= 32)] = t.y[p.lock | (t.g <= 32)]
    after = vibrance(t, low, y)
    return after, dict(
        alignment=float(t.alignment['selected']),
        shadow=int(np.any(low != p.candidate, axis=2).sum()),
        lifted=int((y > t.y).sum()),
        lowered=int((y < t.y).sum()),
    )


def figure_support(p, radius):
    """Feather two torso detections. No boxes apply a colour or claim a pixel.
    Strong agreement in geometry supports a weaker score from either detector."""
    h, w = p.g.shape
    votes = []
    for entries in (p.layout.get('bodies', []), p.reports.get('owners', {}).get('figures', [])):
        mask = np.zeros((h, w), 'f')
        for item in entries:
            score = float(item.get('score', 0))
            if not np.isfinite(score) or score <= 0.4:
                continue
            x, y, r, b = map(int, item['rect'])
            x = max(0, x)
            y = max(0, y)
            r = min(w, r)
            b = min(h, b)
            if x >= r or y >= b:
                continue
            dest = mask[y:b, x:r]
            np.maximum(dest, min(1.0, score), out=dest)
        votes.append(mask)
    agreement = np.minimum(*votes)
    high = np.maximum(*votes)
    attenuate = ramp(agreement, 0.41, 0.53) * ramp(high, 0.54, 0.79)
    return blur(attenuate, max(3, 2 * radius))


def vibrance(t, low, y):
    """Keep direction. A second colour vote can add strength but cannot replace a hue."""
    p = t.p
    G = t.g
    low_y = t.y
    uv = chroma(low_y, low)
    cs = nm(uv)
    s, sk, ha, veil, n = t.sp, t.sk, t.ha, t.bc, t.n
    mean = blur(uv, s)
    coherence = nm(mean) / np.maximum(1.0, blur(cs, s))
    warm = ramp(uv[:, :, 0], 2.0, 15.0) * ramp(-uv[:, :, 2], 2.0, 18.0)
    weak = 1.0 - ramp(blur(cs, s), 9.0, 33.0)
    keep = ramp(G, 50.0, 108.0) * (1 - ramp(cs, 34, 72)) * ramp(cs, 0.6, 8.0)
    mild = (0.43 + 0.32 * weak) * (0.4 + 0.60 * ramp(coherence, 0.20, 0.89)) * (1.0 - 0.95 * sk)
    mild *= 1.0 - 0.87 * blur(warm, 3)
    # enhance chroma in the same hue only when the alternative pass recovers more saturation
    alt = t.pr
    past = blur(alt, s)
    a = nm(mean)
    b = nm(past)
    d = nm(alt)
    sim = ramp(dots(mean, past) / np.maximum(a * b, 1.0), 0.38, 0.93)
    co = ramp(b / np.maximum(blur(d, s), 1), 0.42, 0.95)
    extra = sim * co * ramp(b - a, 0, 45) * veil * ramp(a, 6.0, 15.0)
    # A dark garment can be mistaken for a background. Avoid multiplying
    # a tint across a jacket or skirt when two detectors agree on the person.
    del mean, past, a, b, d, sim, co, coherence, weak
    body = figure_support(p, s)
    mild *= 1.0 - 0.67 * np.maximum(t.cl, body * veil)
    mild += extra * (1.0 - 0.69 * blur(warm, 2)) * (1.0 - 0.97 * body)
    gain = 1.0 + blur(keep * mild * (1.0 - 0.60 * ha) * (1.0 - 0.59 * n), 2)
    vivid = paint(uv, gain)
    out = exact(ml.gamut_map(y, vivid), y)
    block = p.lock | (G <= 32) | ((low_y == y) & ((gain - 1.0) * cs < 0.5))
    out[block] = low[block]
    return out
