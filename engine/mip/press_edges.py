"""Retain every previously passing strong stroke under both source and Context tests.

Project only failed local Sobel stencils. At a rounding conflict restore the last
accepted luminance within the stencil. The light transfer can be declined while
keeping an independently verified chroma proposal.
"""

import cv2
import numpy as np
from . import moss_detail as md, moss_light as ml
from .press_light import exact


def geometry(gray, base, previous):
    x, y = md._sobel(gray)
    a, b = md._sobel(ml.luma(base))
    u, v = md._sobel(ml.luma(previous))
    energy = x * x + y * y
    hint = a * a + b * b
    prior = u * u + v * v
    directional = (
        (energy > 310.0**2) & (x * a + y * b > 0.65 * energy) & (x * u + y * v > 0.46 * energy)
    )
    byscan = (energy >= 76.0**2) & (prior >= 0.25 * energy)
    bybase = (hint >= 76.0**2) & (prior >= 0.25 * hint)
    return (
        x,
        y,
        np.where(directional, 0.46 * energy, -np.inf),
        0.25 * np.maximum(np.where(byscan, energy, 0), np.where(bybase, hint, 0)),
    )


def blocked(reference, y):
    x, r, directed, energy = reference
    a, b = md._sobel(y)
    return (a * x + b * r <= directed) | (a * a + b * b < energy)


def project(reference, old, target, lock, stop):
    x, y, directed, energy = reference
    beforex, beforey = md._sobel(old)
    frozen = lock.copy()
    # Keep the original text within and near a panel border and use regular Sobel stencils.
    result = target.copy()
    offsets = np.array([-1, 0, 1, -1, 1, -1, 0, 1], int)
    vertical = np.array([-1, -1, -1, 0, 0, 1, 1, 1], int)
    dx = np.float32([-1, 0, 1, -2, 2, -1, 0, 1])
    dy = np.float32([-1, -2, -1, 0, 0, 1, 2, 1])
    h, w = target.shape
    attempts = []
    for step in range(17):
        if stop():
            raise InterruptedError('Проверка контуров остановлена')
        sx, sy = md._sobel(result)
        low = sx * x + sy * y <= directed
        missing = (sx * sx + sy * sy) < energy
        sites = np.where(missing | low)
        if not sites[0].size:
            break
        attempts.append(len(sites[0]))
        if len(sites[0]) > 80000:
            return old.copy(), attempts
        yy, xx = sites
        # Restore local magnitude with the smallest luma perturbation in the current direction.
        tx, ty = sx[sites], sy[sites]
        a, b = beforex[sites], beforey[sites]
        mag = np.hypot(tx, ty)
        old_norm = np.maximum(1.0, np.hypot(a, b))
        tx /= np.maximum(1.0, mag)
        ty /= np.maximum(1.0, mag)
        angle = (a * tx + b * ty) / old_norm
        switch = angle < 0.96
        tx = np.where(switch, a / old_norm, tx)
        ty = np.where(switch, b / old_norm, ty)
        directed_here = low[sites]
        scale = np.maximum(1, np.hypot(x[sites], y[sites]))
        tx = np.where(directed_here, x[sites] / scale, tx)
        ty = np.where(directed_here, y[sites] / scale, ty)
        gap = (
            np.maximum(np.sqrt(energy[sites]), directed[sites] / scale)
            - tx * sx[sites]
            - ty * sy[sites]
        )
        spread = tx[:, None] * dx + ty[:, None] * dy
        # Match Sobel's BORDER_REFLECT_101 on all four sides.
        yy0 = np.abs(yy[:, None] + vertical)
        xx0 = np.abs(xx[:, None] + offsets)
        coords = (np.where(yy0 < h, yy0, max(0, h - 2)), np.where(xx0 < w, xx0, max(0, w - 2)))
        here = result[coords]
        allowed = (~frozen[coords]) & ((here < 255) | (spread < 0)) & ((here > 0) | (spread > 0))
        stencil = spread * allowed
        factor = np.maximum(0.4, (stencil * stencil).sum(axis=1))
        strength = 0.57 if step < 8 else 0.8
        increment = stencil * (strength * (gap + 4.5) / factor)[:, None]
        np.add.at(result, coords, increment)
        result[coords] = np.rint(result[coords].clip(0, 255))
    return result, attempts


def enforce(reference, old, target, stop):
    original = target.copy()
    occ = blocked(reference, target)
    count = int(occ.sum())
    if not count:
        return target, dict(initial=0, steps=[], rollback=False, n=0)
    trail = []
    for i in range(24):
        issue = cv2.dilate(occ.astype('uint8'), np.ones((3, 3), 'uint8')) > 0
        if stop():
            raise InterruptedError('Восстановление контуров остановлено')
        trail.append(int(occ.sum()))
        if i in (11, 15, 18, 21):
            radius = [6, 10, 14, 24][(11, 15, 18, 21).index(i)]
            issue = cv2.dilate(issue.astype('uint8'), np.ones((radius, radius), 'uint8')) > 0
        target[issue] = old[issue]
        occ = blocked(reference, target)
        if not occ.any():
            break
    if occ.any():
        target = old
    return target, dict(
        initial=count, steps=trail, rollback=bool(occ.any()), n=int((target != original).sum())
    )


def recover(gray, base, previous, ink, proposal, stop, *, interior=None):
    """All arguments are full-resolution. Repair rounding before panel validation."""
    reference = geometry(gray, base, previous)
    old = ml.luma(previous)
    new = ml.luma(proposal)
    if interior is not None and (interior.shape != gray.shape or interior.dtype != np.bool_):
        raise ValueError('Invalid solid fill mask')
    # Only the experimental direct print opts into lighting large dark fills.
    # Explicit locks are unconditional. All source stroke tests still apply.
    black = gray <= 32
    held = ink | (black if interior is None else black & ~interior)
    new[held] = old[held]
    projected, steps = project(reference, old, new, held, stop)
    value, log = enforce(reference, old, projected, stop)
    log.update(projected=steps, luma_updates=int((value != new).sum()))
    if steps and steps[0] > 80000:
        log.update(rollback=True)
    out = proposal.copy()
    out[held] = previous[held]
    adjust = (value != new) & ~held
    if adjust.any():
        xp = out[adjust].astype('f') - new[adjust][:, None]
        q = value[adjust][:, None]
        out[adjust] = exact(ml.gamut_map(q, xp[:, None]), q)[:, 0]
    if not np.array_equal(ml.luma(out), value) or blocked(reference, value).any():
        raise ValueError('Проверка новых ослабленных штрихов не пройдена')
    return out, log
