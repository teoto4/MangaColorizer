"""Neutralize a localized green halo only when two open eyes agree.

This separate check never promotes a centre to iris-colour evidence. Require
two matching detail maps, a small isolated pupil and surrounding printed ring
in each eye, then verify the same local error outside both rings. Apply last,
after all existing locks, so the finished brightness is preserved.
"""

from collections import defaultdict

import cv2
import numpy as np

from . import iris_regions, moss_light as ml, press_sclera, surface_tint
from .press_light import ramp


def _ring(g, a, b, lid):
    """Measure ink independently of colour. Exclude the whole iris and pupil."""
    y, x = np.indices(g.shape, dtype='f')
    s = min(g.shape)
    middle = (
        (x - (g.shape[1] - 1) / 2) ** 2 + (y - (g.shape[0] - 1) / 2) ** 2 < (0.18 * s) ** 2
    ) & (lid > 0.60)
    if not np.any(middle & (np.minimum(a, b) > 0.65)):
        return
    first, second, core = [
        press_sclera.grow((field > 0.41) & (lid > 0.31), middle, max(4, g.size * 0.003))
        for field in (a, b, (a + b) / 2)
    ]
    n = int(core.sum())
    if not 0.012 * g.size < n < 0.085 * g.size or np.median(lid[core]) < 0.70:
        return
    if min(first.sum(), second.sum()) < 0.45 * n:
        return
    if (first & second).sum() < 0.52 * (first | second).sum():
        return
    count, labels, stats, centres = cv2.connectedComponentsWithStats(np.uint8(g < 143))
    inside = np.bincount(labels[core], minlength=count)
    area = stats[:, 4]
    pupil = (inside > 0.025 * n) & (inside > 0.95 * area) & (area < 0.22 * n)
    pupil[0] = False
    if pupil.sum() != 1:
        return
    index = np.flatnonzero(pupil)[0]
    cx, cy = centres[index]
    radius = np.sqrt(n / np.pi)
    if np.min(g[labels == index]) > 79:
        return
    if np.hypot(cx - x[core].mean(), cy - y[core].mean()) > 0.44 * radius:
        return
    d = np.hypot(x - cx, y - cy)
    arc = (d > radius * 0.6) & (d < radius * 1.35) & (g < 166)
    sectors = np.arctan2(y[arc] - cy, x[arc] - cx) * (8 / np.pi)
    if len(np.unique(np.floor(sectors).astype('i') % 16)) < 9:
        return
    guard = arc | core | (d <= radius * 1.14) | first | second
    distance = cv2.distanceTransform(np.uint8(~guard), cv2.DIST_L2, 5)
    return n, distance


def _skin_cast(g, y, lid, distance, ink, ab, tint, skin, seeds, lock, n):
    """Only treat skin-like colour between two printed lids of a known affected eye."""
    if skin[0] < 1 or skin[1] < 6 or np.linalg.norm(skin) < 9:
        return
    # Close short horizontal gaps in the line screen. An isolated iris or dot
    # cannot serve as evidence of upper and lower lids.
    # The upper lash is dark; light screentone underneath must not masquerade
    # as a parallel line. Lower edges often survive only as faint dashes.
    lower = np.arange(g.shape[0])[:, None] > (g.shape[0] - 1) / 2
    wall = np.uint8((g < np.where(lower, 190, 118)) & (distance > 1))
    w = max(1, round(0.035 * min(g.shape)))
    wall = cv2.morphologyEx(wall, cv2.MORPH_CLOSE, np.ones((1, 2 * w + 1), 'uint8'))
    _, tags, stats, _ = cv2.connectedComponentsWithStats(wall)
    spans = stats[:, 2] > 0.14 * g.shape[1]
    spans[0] = False
    wall = spans[tags]
    inside = np.maximum.accumulate(wall, axis=0) & np.maximum.accumulate(wall[::-1], axis=0)[::-1]
    # The upper and lower lines themselves can be pale or discontinuous.
    boundary = cv2.dilate(np.uint8(wall), np.ones((5, 3), 'uint8')) > 0
    safe = inside & ~boundary & (g > 165) & (y > 140) & (ink > 1.4) & (distance > 1) & ~lock
    field = press_sclera.grow(safe & (lid > 0.26), seeds, max(5, 0.09 * n))
    similarity = (ab @ skin) / (np.linalg.norm(skin) * np.maximum(tint, 1))
    support = field & (similarity > 0.69) & (tint > 5) & (ab[:, :, 1] > 3)
    if (support & (lid > 0.50) & (tint > 9)).sum() < max(12, n * 0.2):
        return
    strength = ramp(lid, 0.26, 0.41) * ramp(distance, 1, 2.6) * ramp(ink, 1.4, 2.6)
    strength *= ramp(g.astype('f'), 165, 195) * ramp(y, 140, 180)
    strength *= ramp(similarity, 0.69, 0.86) * ramp(tint, 5, 10)
    return 0.92 * strength * support * (1 - ramp(y, 242, 248))


def _observe(page, image, site, maps):
    sample = press_sclera.scores(site, maps, page.g.shape)
    if sample is None:
        return
    box, (a, b, lid) = sample
    g, rgb = page.g[box], image[box]
    if min(g.shape) < 32 or max(g.shape) > 1.1 * min(g.shape):
        return
    ring = _ring(g, a, b, lid)
    if ring is None:
        return
    n, distance = ring
    y = ml.luma(rgb)
    ink = cv2.distanceTransform(np.uint8(g >= 165), cv2.DIST_L2, 5)
    bright = (g > 204) & (y > 167) & (distance > 1) & (ink > 1.4) & ~page.lock[box]
    paper = bright & (g > 219) & (y > 174) & (lid > 0.46)
    border = bright & (lid < 0.30)
    if border.sum() < max(32, g.size * 0.03) or paper.sum() < 1.5 * n:
        return
    ab = cv2.cvtColor(rgb.astype('f') / 255, cv2.COLOR_RGB2LAB)[:, :, 1:]
    tint = np.linalg.norm(ab, axis=2)
    green = (ab[:, :, 0] < -8) & (ab[:, :, 1] >= 0) & (tint > 11)
    seeds = paper & green
    if not max(12, n * 0.15) <= seeds.sum() <= 0.45 * paper.sum():
        return
    if np.median(g[seeds]) < 236 or green[border].mean() > 0.08:
        return
    tone = np.median(ab[seeds], axis=0)
    surrounding = np.median(ab[border], axis=0)
    if np.linalg.norm(tone - surrounding) < 12:
        return
    unit = tone / np.linalg.norm(tone)
    similarity = (ab @ unit) / np.maximum(tint, 1)
    possible = bright & (lid > 0.32) & (similarity > 0.70) & (tint > 5)
    support = press_sclera.grow(possible, seeds, max(6, n * 0.055))
    if (support & seeds).sum() < max(10, n * 0.12):
        return
    strength = ramp(lid, 0.32, 0.54) * ramp(distance, 1.0, 2.6) * ramp(ink, 1.4, 2.6)
    strength *= ramp(g.astype('f'), 204, 230) * ramp(y, 167, 193)
    strength *= ramp(similarity, 0.70, 0.90) * ramp(tint, 5, 11)
    strength *= support
    skin = _skin_cast(g, y, lid, distance, ink, ab, tint, surrounding, seeds, page.lock[box], n)
    if skin is not None:
        strength = np.maximum(strength, skin)
    # The registered window may cut through an open eye. Fade on every side
    # to avoid a rectangular join when the aperture extends beyond this crop.
    v, u = np.indices(g.shape, dtype='f')
    edge = np.minimum(np.minimum(u, g.shape[1] - 1 - u), np.minimum(v, g.shape[0] - 1 - v))
    strength *= ramp(edge, 1, max(3, 0.06 * min(g.shape)))
    alpha = strength * np.maximum(0, 1 - 3.75 / np.maximum(tint, 1))
    use = (alpha > 0.01) & (y < 248) & ~page.lock[box]
    if not use.any():
        return
    patch = rgb.copy()
    offset = (y[use, None] - rgb[use].astype('f')) * alpha[use, None]
    changed = surface_tint.transport(patch, y, use, offset)
    if not changed:
        return
    if not np.array_equal(ml.luma(patch), y) or not np.array_equal(rgb[~use], patch[~use]):
        raise ValueError('Нарушена защита при парной проверке глаз')
    cast = int(((skin > 0) & np.any(patch != rgb, axis=2)).sum()) if skin is not None else 0
    log = dict(
        id=site['id'],
        roi=[box[1].start, box[0].start, box[1].stop, box[0].stop],
        peak=round(site['peak'], 3),
        core=n,
        bright=int(seeds.sum()),
        pixels=changed,
        skin_cast=cast,
    )
    return box, patch, log, unit


def _intersects(a, b):
    return all(max(x.start, y.start) < min(x.stop, y.stop) for x, y in zip(a, b))


def clean(page, image, pairs, stop=lambda: False):
    """Optional final chroma-only pass. Return the input object on abstention."""
    groups = defaultdict(list)
    windows = []
    for site, fields in pairs:
        if stop():
            raise InterruptedError('Парная проверка глаз остановлена')
        sample = iris_regions.native(site, (), page.g.shape)
        if sample is not None:
            windows.append((site['id'], sample[0]))
        groups[site['id']].append((site, fields))
    out, events = image, []
    for key, group in groups.items():
        if stop():
            raise InterruptedError('Парная проверка глаз остановлена')
        if len(group) != 2:
            continue
        a, b = (s for s, _ in group)
        dx, dy = abs(a['x'] - b['x']), abs(a['y'] - b['y'])
        if a['rect'] != b['rect'] or not 34 < dx < 105 or dy > 0.50 * dx:
            continue
        first = _observe(page, image, *group[0])
        if first is None:
            continue
        second = _observe(page, image, *group[1])
        if second is None or np.dot(first[3], second[3]) < 0.93:
            continue
        if not 0.55 < first[2]['core'] / second[2]['core'] < 1.82:
            continue
        if _intersects(first[0], second[0]) or any(
            owner != key and (_intersects(first[0], box) or _intersects(second[0], box))
            for owner, box in windows
        ):
            continue
        if out is image:
            out = image.copy()
        for box, patch, log, _ in (first, second):
            out[box] = patch
            events.append(log)
    return out, events
