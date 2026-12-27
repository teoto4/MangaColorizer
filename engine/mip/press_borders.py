"""Carry a supported costume hue across small gaps inside original ink contours.

Only homogeneous interiors with a dominant vote can bridge a parser gap.
Cloth regions with a different owner or tone act as competing seeds.
"""

from collections import Counter
import cv2
import numpy as np
from . import moss_light as ml, surface_tint as st
from .press_light import ramp
from .press_swatches import safe_fabric, frame_ids


def independent(p):
    low, gate = 55, 23
    g = p.g
    soft = cv2.GaussianBlur(g, (0, 0), 0.78)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    valley = cv2.erode(soft, kernel)
    peak = cv2.dilate(soft, kernel)
    jump = peak - valley
    active = (valley > low) & (peak < 245) & (jump < gate) & ~p.lock
    strong = cv2.morphologyEx(np.uint8(active), cv2.MORPH_OPEN, kernel)
    n, ids, areas, _ = cv2.connectedComponentsWithStats(strong, connectivity=4)
    return ids, areas


def enclosed(p, ids, areas, votes, field):
    cells, stats = independent(p)
    anchors = np.zeros(int(ids.max()) + 1, 'i')
    for key, row in votes.items():
        anchors[key] = row['anchor']
    positive = anchors[ids] > 0
    total = stats[:, 4]
    support = np.bincount(cells[positive], minlength=len(stats))
    main = (support >= 0.68 * total) & (support > 77)
    main[0] = False
    enclosed = np.zeros_like(main, dtype='i')
    allowed = np.zeros_like(main, dtype=bool)
    for ix in np.flatnonzero(main):
        x, t, w, h, size = stats[ix]
        roi = np.s_[t : t + h, x : x + w]
        sel = cells[roi] == ix
        vals = ids[roi][sel]
        assigned = vals[anchors[vals] > 0]
        if len(set(anchors[assigned])) != 1:
            continue
        best = int(np.argmax(np.bincount(assigned)))
        tone = p.g[roi][sel]
        mid = float(np.median(tone))
        a, b = np.percentile(tone, [14, 86])
        if b - a > 35 or np.mean(np.abs(tone.astype('f') - mid) <= 9) < 0.58 or mid < 118:
            continue
        if np.mean((p.mat[roi][sel] == 10) | (p.prior[roi][sel] == 10)) < 0.8:
            continue
        enclosed[ix] = best
        allowed[ix] = True
    stable = allowed[cells]
    shunt = stable & ~positive
    extra = shunt.copy()
    if stable.any():
        # adjacent small ink islands with very similar printed tone, appearance and owner
        width = max(6, round(min(p.g.shape) / 88))
        columns = np.zeros((len(stats),), 'i')
        near = (
            cv2.dilate(
                np.uint8(stable),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1, 2 * width + 1)),
            )
            > 0
        )
        index = np.bincount(cells[near], minlength=len(stats))
        boundary = np.maximum(15, min(p.g.shape) ** 2 * 0.000011)
        probe = (
            (~allowed)
            & (index > 0.12 * total)
            & (total > boundary)
            & (total < min(p.g.shape) ** 2 * 0.0012)
        )
        lookup = {r['id']: r for r in areas}
        for ix in np.flatnonzero(probe):
            x, t, w, h, size = stats[ix]
            roi = np.s_[t : t + h, x : x + w]
            sel = cells[roi] == ix
            if np.mean((p.mat[roi][sel] == 10) | (p.prior[roi][sel] == 10)) < 0.65:
                continue
            if np.mean((p.mat[roi][sel] == 3) | (p.prior[roi][sel] == 3)) > 0.22:
                continue
            if np.mean(field[roi][sel] > 0.06) < 0.50:
                continue
            raw = p.g[roi][sel]
            tone = int(np.median(raw))
            lo, hi = np.percentile(raw, [14, 86])
            if hi - lo > 24 or tone < 130:
                continue
            owner = int(np.argmax(np.bincount(p.owners[roi][sel])))
            around = np.s_[max(0, t - width) : t + h + width, max(0, x - width) : x + w + width]
            d = Counter(enclosed[cells[around][stable[around]]])
            if not d:
                continue
            leaders = {anchors[q] for q in d if d[q] > 15}
            if len(leaders) != 1:
                continue
            k, _ = d.most_common(1)[0]
            r = lookup[k]
            if r['owner'] != owner or abs(r['tone'][1] - tone) > 6 or r['size'] < 1.6 * size:
                continue
            columns[ix] = k
        extra |= columns[cells] > 0
        enclosed += columns
    remap = ids.copy()
    remap[extra] = enclosed[cells[extra]]
    if extra.any():
        grown = (
            cv2.dilate(np.uint8(extra), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        )
        extra |= grown & stable
    return remap, extra, stable


def rooted(area, seeds):
    """Retain surfaces that can be reached without crossing a stroke or another owner."""
    count, ids = cv2.connectedComponents(area.astype('uint8'), connectivity=4)
    seen = np.bincount(ids[area & seeds], minlength=count) > 0
    seen[0] = False
    return seen[ids]


def anchored(area, ids, original):
    """Each separated component needs its own accepted evidence of this exact part."""
    result = np.zeros_like(area)
    y, x = np.nonzero(area)
    keys = ids[y, x]
    if len(keys) == 0:
        return result
    order = np.argsort(keys, kind='stable')
    values = keys[order]
    for indices in np.split(order, np.flatnonzero(values[1:] != values[:-1]) + 1):
        label = int(keys[indices[0]])
        xs, ys = x[indices], y[indices]
        crop = np.s_[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
        result[crop] |= rooted(area[crop] & (ids[crop] == label), original[crop] == label)
    return result


def colored(p, ids, areas, choice, img, field):
    """Shift only chroma and retain neutral or contested cloth areas."""
    if not choice:
        return img
    original = ids
    count = int(ids.max()) + 1
    ids, extra, inside = enclosed(p, ids, areas, choice, field)
    labels = np.zeros((count, 3), 'f')
    gain = np.zeros((count,), 'f')
    shade = np.zeros_like(labels)
    tone = np.zeros(count, 'f')
    negative = np.zeros(count, bool)
    holder = np.zeros(count, np.int32)
    frame = np.zeros(count, np.int32)
    keys, frames = frame_ids(p)
    for r in areas:
        k = r['id']
        if k not in choice:
            negative[k] = True
            continue
        owner = r['owner']
        if owner:
            if owner > len(p.portraits):
                continue
            expected = keys.get(p.portraits[owner - 1].get('frame'), 0)
        else:
            expected = r.get('frame', 0)
        if not expected:
            continue
        holder[k] = owner
        frame[k] = expected
        v = choice[k]
        labels[k] = v['goal']
        gain[k] = v['gain']
        shade[k] = r['pigment']
        tone[k] = r['tone'][1]
    good = (gain > 0)[ids]
    if not good.any():
        return img
    sel = ((p.mat == 10) | extra) & (p.g > 42) & safe_fabric(p)
    # Interpolate only inside the same evidence, never leaking into other confident parts.
    zt = np.where(negative[ids] | good, ids, 0)
    gap, groups = cv2.distanceTransformWithLabels(
        np.uint8(zt == 0), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    nearby = np.zeros(int(groups.max()) + 1, np.int32)
    nearby[groups[zt > 0]] = zt[zt > 0]
    ids = nearby[groups]
    pad = max(6, round(min(p.g.shape) / 93.0))
    sel &= (p.owners == holder[ids]) & (frame[ids] == frames)
    region = anchored(sel & (gain[ids] > 0) & (gap < pad), ids, original)
    if not region.any():
        return img
    edge = cv2.distanceTransform(sel.astype('uint8'), cv2.DIST_L2, 3)[region]
    sid = ids[region]
    y = ml.luma(img)
    ys = y[region]
    xs = p.g[region].astype('f')
    taper = ramp(ys, 36, 131) * (1.0 - ramp(ys, 212, 250) * 0.73)
    taper *= ramp(xs, 48.0, 120.0) * (1.0 - ramp(np.abs(tone[sid] - xs), 35.0, 94.0) * 0.54)
    taper *= ramp(edge, 0.1, 3.8) * (1 - ramp(gap[region], 2.0, pad))
    actor = ml.features(p.g.shape, p.portraits)[region]
    taper *= 1.0 - np.minimum(1.0, actor)
    unit = img[region].astype('f') - ys[:, None]
    delta = labels[sid] - shade[sid]
    amount = np.where(inside[region], 0.83, 0.46).astype('f')
    move = (delta + amount[:, None] * (shade[sid] - unit)) * gain[sid, None] * taper[:, None]
    out = img.copy()
    st.transport(out, y, region, move)
    return out
