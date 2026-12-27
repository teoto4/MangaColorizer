"""Preserve local lighting while respecting a rectangular caption reserve.

A panel may overlap the scanner's text rectangle. Merely protecting the
rectangle creates a visible edge on a smooth wall. Bound the new RGB delta
outside such a crossing, never diffuse the actual colour or change any
protected pixel. Original artwork controls the cost of crossing a line.
"""

import cv2
import numpy as np


def cost(g, old):
    """Allowance for the added change at an edge of the source grid."""
    dx = cv2.absdiff(g[:-1], g[1:])
    co = cv2.absdiff(old[:-1], old[1:])
    gap = np.maximum.reduce(cv2.split(co))
    return np.maximum(dx, gap)


def seeds(g, old, new, text):
    marks = np.zeros_like(text)
    for axis in (0, 1):
        mask = text if axis == 0 else text.T
        y, x = np.nonzero(mask[:-1] != mask[1:])
        if not y.size:
            continue
        top = (y, x) if axis == 0 else (x, y)
        bot = (y + 1, x) if axis == 0 else (x, y + 1)
        ref = np.maximum(
            np.abs(g[top].astype('i2') - g[bot]),
            np.max(np.abs(old[top].astype('i2') - old[bot]), axis=1),
        )
        diff = np.max(np.abs(new[top].astype('i2') - new[bot]), axis=1)
        use = (ref < 20) & (diff - ref >= 4)
        if not use.any():
            continue
        a = mask[y, x]
        ys = y + (~a).astype(int)
        loc = (ys[use], x[use]) if axis == 0 else (x[use], ys[use])
        marks[loc] = True
    return marks


def gate_curve(g, old, seed, radius, stop):
    # Propagate through a flat area. Ink, edges and textures increase path length.
    # The queue is sparse even on a full page.
    h, w = g.shape
    dy = cost(g, old)
    dx = cost(g.T, old.transpose(1, 0, 2)).T
    cost_x = np.empty((h, w), np.uint8)
    cost_y = np.empty_like(cost_x)
    cost_x[:, :-1] = dx
    cost_x[:, -1] = 255
    cost_y[:-1, :] = dy
    cost_y[-1, :] = 255
    pitch = w
    d = np.full(h * w, np.inf, 'f')
    band = np.flatnonzero(seed)
    d[band] = 0
    cost_x = cost_x.ravel()
    cost_y = cost_y.ravel()
    price = 1.0 + np.maximum(0, (np.arange(256, dtype='f') - 2.0) * 0.43)
    for i in range(radius):
        if i % 4 == 0 and stop():
            raise InterruptedError('Остановлена проверка полей текста')
        add = []
        current = d[band]
        for cost_map, step in ((cost_x, 1), (cost_y, pitch), (cost_x, -1), (cost_y, -pitch)):
            source = band if step > 0 else band + step
            # Explicitly mask the outer border. Never wrap rows or index a negative neighbour.
            inside = source >= 0
            weight = cost_map[np.maximum(source, 0)]
            value = current + price[weight]
            feasible = inside & (weight < 255) & (value <= radius)
            if not feasible.any():
                continue
            at = band[feasible] + step
            score = value[feasible]
            use = d[at] > score
            if use.any():
                at = at[use]
                d[at] = score[use]
                add.append(at)
        if not add:
            break
        band = np.unique(np.concatenate(add))
    return d.reshape(g.shape)


def caption_margin(p, new, text, stop=lambda: False):
    if min(p.g.shape) < 3:
        return new, dict(anchors=0, changed=0)
    if (
        text.dtype != bool
        or p.g.shape != text.shape
        or new.shape != p.candidate.shape
        or new.dtype != np.uint8
    ):
        raise ValueError('Неверные данные для проверки полей текста')
    old = p.candidate
    src = seeds(p.g, old, new, text)
    if not src.any():
        return new, dict(anchors=0, changed=0)
    width = round(max(12, min(60, min(text.shape) * 0.032)))
    step = 2.3 * np.clip(1280.0 / min(text.shape), 0.78, 1.33)
    distance = gate_curve(p.g, old, src, width, stop)
    y, x = np.nonzero(np.isfinite(distance) & ~p.lock & ~text)
    old_c = old[y, x].astype('f')
    a = new[y, x].astype('f') - old_c
    norm = np.max(np.abs(a), axis=1)
    gap = distance[y, x]
    # At a flat boundary, grow at most step levels per pixel. Relax towards
    # the regular result before leaving the band to avoid a secondary edge.
    soft = np.clip((gap - 0.62 * width) / (0.38 * width), 0.0, 1.0)
    gain = np.clip(step * gap / np.maximum(norm, 1.0), 0.0, 1.0)
    gain += (1.0 - gain) * soft * soft * (3.0 - 2.0 * soft)
    result = new.copy()
    result[y, x] = np.rint(old_c + gain[:, None] * a).astype('uint8')
    count = int(np.sum(np.any(result[y, x] != new[y, x], axis=1)))
    return result, dict(anchors=int(src.sum()), changed=count)
