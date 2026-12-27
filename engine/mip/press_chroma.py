"""Light-preserving Lab pigment proposals and their joint edge constraints."""

import cv2
import numpy as np

from . import moss_light as ml, press_edges as pe, press_pigment as pg

VERSION = 'material-chroma-1'


def lab(x):
    return cv2.cvtColor((x.astype('f') / 255).reshape(1, -1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def compress(y, uv):
    # A pure scale along the hue ray throws away both colour coordinates
    # when only one channel is at the printable boundary. Let the remaining
    # two carry some of the chroma within a fixed angular budget.
    weight = np.array([0.299, 0.587, 0.114], 'f')
    y = y.reshape(-1, 1).astype('f')
    lo = uv.min(1, keepdims=True)
    hi = uv.max(1, keepdims=True)
    same = np.clip(np.minimum((255.0 - y) / np.maximum(1.0, hi), y / np.maximum(1.0, -lo)), 0, 1)
    straight = uv * same
    desired = y + uv
    mask = (same[:, 0] < 1.0) & (np.abs(uv).max(1) > 2.0)
    if mask.any():
        point = desired[mask]
        level = y[mask]
        # Find closest RGB after clipping at the same luma.
        free = np.ones_like(point, bool)
        corrected = point.copy()
        for _ in range(3):
            corrected = np.clip(corrected, 0.0, 255.0)
            free &= (corrected > 0) & (corrected < 255.0)
            diff = level - (corrected * weight).sum(1, keepdims=True)
            slope = weight * free
            corrected += slope * diff / np.maximum(0.001, (slope * weight).sum(1, keepdims=True))
        alt = np.clip(corrected, 0, 255) - level
        start = straight[mask]
        extra = alt - start
        mag = norm(start)
        budget = np.minimum(11.0, 0.43 * mag)
        amount = np.minimum(0.78, budget / np.maximum(0.01, norm(extra)))
        # Retain clean whites at the very top of the tonal range.
        amount *= np.clip((255.0 - level[:, 0]) / 11.0, 0, 1)
        straight[mask] += amount[:, None] * extra
    return np.uint8(np.rint(y + straight).clip(0, 255))


def combine(rgb, ab):
    # RGB with target chroma (Lab interpreted at an interior neutral
    # brightness), preserving the existing local luma exactly.
    L = np.full((ab.shape[0], 1), 67.0, 'f')
    values = np.column_stack([L, ab]).astype('f')
    clr = cv2.cvtColor(values[None], cv2.COLOR_LAB2RGB)[0] * 255.0
    tint = clr - np.sum(clr * np.array([[0.299, 0.587, 0.114]], 'f'), axis=1, keepdims=True)
    y = ml.luma(rgb[None])
    return pe.exact(compress(y, tint)[None], y)[0]


_EDGE_BATCH = 16384


def _reduce(g, front, pre, initial, target, rgb, weight, updated):
    pairs = [pg._soft_pairs(g, original, rgb, front) for original in (pre, initial)]
    a, b = [np.concatenate([pair[j] for pair in pairs]) for j in (0, 1)]
    if not len(a):
        return None
    contrast = rgb[a].astype('f') - rgb[b]
    sign = np.sign(contrast)
    start = sign * (pre[a].astype('f') - pre[b])
    if (start > 11.0).any():
        raise ValueError('Нет безопасного предыдущего перехода')
    left = np.maximum(0.0, sign * (rgb[a].astype('f') - pre[a]))
    right = np.maximum(0.0, -sign * (rgb[b].astype('f') - pre[b]))
    gap = np.abs(contrast)
    # Leave space for quantization and exact luma projection.
    deficit = np.where(gap >= 12.0, gap - np.maximum(8.0, np.minimum(11.0, start + 2.0)), 0.0)
    scale = 1.0 - np.minimum(1.0, deficit / np.maximum(1.0, left + right))
    ends = np.concatenate((a, b))
    keep = np.concatenate(
        [np.min(np.where(x > 0.0, scale, 1.0), axis=1) for x in (left, right)]
    )
    extent = np.abs(target[ends].astype('f') - pre[ends]).max(1)
    # Force progress even when round-to-even restores the same RGB.
    w = np.minimum(weight[ends] * keep, weight[ends] - 1.0 / np.maximum(1.0, extent))
    cut = (keep < 1.0) & (extent > 0) & (weight[ends] > 0.0)
    if not cut.any():
        return np.empty(0, np.intp)
    sites = ends[cut]
    np.minimum.at(updated, sites, np.maximum(0.0, w[cut]))
    return sites


def protect_edges(p, image, proposal, base, stop=lambda: False):
    """Retract only along each pixel's own proposed colour displacement.

    Check both the first print and the current proof in one projection.
    For a contested channel, split the deficit between endpoints that push
    the contrast outwards. A true ink edge never propagates this budget.
    """
    pg._poll(stop)
    g = p.g
    fault = pg._seams(g, image, proposal) | pg._seams(g, base, proposal)
    if not fault.any():
        return proposal
    pre = image.reshape(-1, 3)
    target = proposal.reshape(-1, 3)
    initial = base.reshape(-1, 3)
    level = ml.luma(image).ravel()
    weight = np.ones(g.size, 'f')
    out = proposal.copy(order='C')
    rgb = out.reshape(-1, 3)
    front = np.flatnonzero(fault)
    for _ in range(90):
        pg._poll(stop)
        if front.size <= _EDGE_BATCH:
            sites = _reduce(g, front, pre, initial, target, rgb, weight, weight)
            if sites is None:
                return out
            front = np.unique(sites)
        else:
            # One frozen snapshot for the entire sweep. Otherwise a pixel
            # shared between two chunks would be attenuated twice.
            updated = weight.copy()
            for offset in range(0, front.size, _EDGE_BATCH):
                pg._poll(stop)
                part = front[offset : offset + _EDGE_BATCH]
                _reduce(g, part, pre, initial, target, rgb, weight, updated)
            front = np.flatnonzero(updated < weight)
            weight = updated
        if not front.size:
            break
        for offset in range(0, front.size, _EDGE_BATCH):
            pg._poll(stop)
            part = front[offset : offset + _EDGE_BATCH]
            raw = pre[part] + (target[part].astype('f') - pre[part]) * weight[part, None]
            values = np.rint(raw).clip(0, 255).astype('u1')
            rgb[part] = pe.exact(values[None], level[part][None])[0]
    if pg._seams(g, image, out).any() or pg._seams(g, base, out).any():
        raise ValueError('Не удалось согласовать границы цветов')
    return out
