"""Recover pigment only with corroborated local evidence.

The second draft (when verified and available) votes on colour coherence,
never on identity. An absent/monochrome second draft requires a narrow
consistently supported shape instead.
"""

import numpy as np
from . import press_chroma as color, moss_light as ml
from .press_islands import describe, unit, rivals, ramp


def attempt(p, image, held, g, field, raw, second, idx, h):
    y, x = idx
    if h.sum() < 50:
        return
    ok = h & ~held[idx]
    if ok.sum() < 0.8 * h.sum():
        return
    if (g[idx][ok] >= 215).mean() < 0.72:
        return
    if ok.sum() < 115:
        return
    material = ((p.mat[idx] == 3) | (p.mat[idx] == 10)) & (
        (p.prior[idx] == 3) | (p.prior[idx] == 10)
    )
    if material[ok].mean() < 0.63:
        return
    if (field[idx][ok] > -0.08).mean() > 0.2:
        return
    if np.unique(p.owners[idx][ok & (p.owners[idx] > 0)]).size > 1:
        return
    if np.unique(p.claims[idx][ok & (p.claims[idx] > 0)]).size > 1:
        return
    b = color.lab(second[idx])[:, 1:] if second is not None else np.zeros((len(y), 2), "f")
    z, zmag, zprop, zqual = describe(b[ok], 1.9)
    # Opposite pigments cancel the median vector, not their visible evidence.
    if zprop >= 0.50 and zqual < 0.84:
        return
    monochrome = zprop < 0.50 or float(np.median(color.norm(b[ok]))) < 2.0
    if not monochrome and zqual < 0.84:
        return
    if monochrome:
        if (
            np.count_nonzero(((p.prior[idx] != p.mat[idx]) | ~material | (field[idx] > -0.16)) & ok)
            > 0.055 * ok.sum()
        ):
            return
        yz = np.float32([y[ok], x[ok]])
        length = np.linalg.eigvalsh(np.cov(yz))
        if length[1] < 16 * max(1.0, length[0]):
            return
    ink = color.lab(image[idx])[:, 1:]
    a = color.lab(raw[idx])[:, 1:]
    k = color.lab(p.unaltered[idx])[:, 1:]
    center, c, prop, d = describe(a[ok])
    if c < 10 or prop < 0.65 or d < 0.87:
        return
    u, val, frac, quality = describe(ink[ok])
    if frac < 0.48 or val < 4 or u @ center < 0.87 or quality < 0.89:
        return
    v, orig, of, oq = describe(k[ok])
    if of < 0.4 or orig < 3 or v @ center < 0.875 or oq < 0.88:
        return
    # Ignore unfamiliar disputed colors on both drawings.
    hint = color.lab(p.context[idx])[:, 1:]
    hax, hm, _, hq = describe(hint[ok])
    same = hm > 12 and hq > 0.82 and hax @ center > 0.72
    if not same and (val < 17 or c < 19 or frac < 0.86 or zmag < 3.6):
        return
    sat = color.norm(ink)
    war = color.norm(a)
    shade = color.norm(b)
    target = np.percentile(war[ok], [50, 83])
    if target[1] < 15:
        return
    pale = same and val < 16.0 and c > val + 4 and hm > val + 7
    faint = (sat < min(val * 0.66, 18)) & (shade > 2.65) & ((unit(b) @ z) > 0.8)
    fractured = val > 19 and c > 17 and (faint & ok).sum() >= max(0.025 * ok.sum(), 45) and zmag > 3
    if not pale and not fractured:
        return
    if monochrome:
        if not pale or hm < 18 or hq < 0.92 or of < 0.52 or d < 0.92 or v @ center < 0.95:
            return
        direct = color.lab(p.precise[idx])[:, 1:]
        hue, cm, cf, cq = describe(direct[ok])
        if cm < 17 or cf < 0.9 or cq < 0.90 or hue @ center < 0.77:
            return
    weak = (sat <= min(val * 0.47, 12.0)) & ok
    if not pale and np.count_nonzero(weak) < max(36, 0.014 * ok.sum()):
        return
    if pale and np.count_nonzero((sat < 12) & ok) < max(30, 0.21 * ok.sum()):
        return
    if not pale and ((orig > val + 3 and c < -1 + orig) or zmag < 3.2):
        return
    if pale:
        amount = min(33.0, 0.53 * float(np.percentile(war[ok], 88)) + 0.47 * hm, 2.1 * c)
    else:
        amount = min(36.0, 0.58 * c + 0.42 * val)
    if pale and amount < val + 3.0:
        return
    axis = unit(0.64 * center + 0.22 * u + 0.14 * v)
    accept = ~held[idx] & (g[idx] > 172) & (field[idx] < -0.04)
    accept &= ~rivals(p, idx, axis, ok)
    accept &= (p.mat[idx] != 1) & (p.prior[idx] != 1)
    accept &= (sat < 5) | (unit(ink) @ axis > 0.75)
    accept &= (war < 5) | (unit(a) @ axis > 0.52)
    if not monochrome:
        accept &= (shade < 2.8) | (unit(b) @ z > 0.52)
    else:
        accept &= (
            (h | (g[idx] >= 220)) & (unit(direct) @ center > 0.74) & (unit(hint) @ center > 0.72)
        )
    if accept[ok].mean() < 0.6:
        return
    # Bounded by observed hue, not a projected outline from the source.
    level = ml.luma(image[idx][None])[0].astype("f")
    gain = (
        0.93
        * ramp(g[idx].astype("f"), 172.0, 206.0)
        * ramp(level, 30, 96)
        * ramp(255 - level, 1.0, 7.0)
    )
    gain *= ramp((-field[idx]), 0.05, 0.18)
    if monochrome:
        gain *= 0.86 * ramp(color.norm(hint), 7, 18) * ramp(color.norm(direct), 7, 17)
    else:
        gain *= ramp(shade, 0.55, 2.0) * ramp(np.maximum(war, shade), 1.6, 6.0)
    if not pale:
        gain *= ramp(np.minimum(20.0, val * 0.7) - sat, 0, 9) * ramp(shade, 1.5, 4.0)
    # Taper pigment on the fringe of the same original contour.
    gain *= np.where(h, 1.0, 0.72)
    delta = np.minimum(23.0, np.maximum(0.0, amount - sat)) * gain
    active = accept & (delta > 0.75)
    if active.sum() < max(24, 0.014 * h.sum()):
        return
    blend = np.clip(delta[active] / np.maximum(1.0, amount - sat[active]), 0, 1) * np.clip(
        (c - sat[active]) / max(c * 0.45, 1.0), 0.0, 1.0
    )
    target = unit(0.77 * center + 0.18 * u + 0.05 * v)
    dest = target[None, :] * (sat[active] + delta[active])[:, None]
    original = ink[active] + axis[None] * delta[active, None]
    new = original * (1.0 - blend[:, None]) + dest * blend[:, None]
    gap = level - ml.luma(raw[idx][None])[0].astype("f")
    dark = np.clip(gap * 0.25 + 0.75 * np.median(gap[ok]), 0.0, 76.0)
    headroom = np.clip((0.46 + 0.54 * np.maximum(0.0, ((level - 218) / 28.0))) * dark * 0.48, 0, 22)
    downward = np.rint(headroom[active] * gain[active] * ramp(255 - level[active], 1, 12))
    lit = np.repeat((level[active] - downward)[:, None], 3, 1).astype("u1")
    out = color.combine(lit, new)
    improved = color.norm(color.lab(out)[:, 1:]) - sat[active]
    allow = improved > 0.25
    if allow.sum() < max(20, 0.013 * h.sum()):
        return
    selected = (y[active][allow], x[active][allow])
    proof = dict(
        monochrome=bool(monochrome),
        c=round(c, 1),
        base=round(val, 1),
        cue=round(zmag, 1),
        evidence=int(allow.sum()),
        support="concordant" if same else "saturated",
        gain=round(float(improved[allow].mean()), 2),
    )
    return selected, out[allow], proof
