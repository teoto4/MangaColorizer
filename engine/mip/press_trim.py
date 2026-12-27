"""Restore missed screen-tone strips of an already matched outfit.

A flat original plate can be interrupted by folds, seams, hair or a light
pinstripe. Require the same owner, garment, print tone, and compatible paint.
A different hue needs a second registered strip and the ink of the seam.
"""

from itertools import combinations

import cv2
import numpy as np

from . import moss_light as ml, press_edges as pe, press_garment as gar, press_light as pl
from . import press_pigment, press_thread as thread
from .press_chroma import compress, lab, norm, protect_edges
from .press_thread import cosine, direction

VERSION = 'trim-1'


def _stripe(a, b, label, gray, scale):
    """Probe the gap in the original along the normal, not a horizontal axis."""
    origin, major = a['center'], a['axis']
    normal = np.array([-major[1], major[0]])
    normal *= np.sign((b['center'] - origin) @ normal)
    ca, cb = [(q['xy'] - origin) @ major for q in (a, b)]
    low, high = max(ca.min(), cb.min()), min(ca.max(), cb.max())
    if high - low < max(0.095 * scale, 0.45 * min(np.ptp(ca), np.ptp(cb))):
        return False
    points = origin + np.linspace(low, high, 13)[:, None] * major
    distance = np.arange(-round(0.24 * scale), round(0.32 * scale))
    xy = np.rint(points[:, None, :] + distance[None, :, None] * normal).astype(int)
    x = xy[:, :, 0].clip(0, gray.shape[1] - 1)
    y = xy[:, :, 1].clip(0, gray.shape[0] - 1)
    votes = 0
    for field, tone in zip(label[y, x], gray[y, x]):
        left, right = np.flatnonzero(field == a['id']), np.flatnonzero(field == b['id'])
        if min(len(left), len(right)) < 2:
            continue
        path = tone[left[-1] + 1 : right[0]]
        if not 5 <= len(path) <= 0.15 * scale:
            continue
        white = np.flatnonzero(path >= 230)
        if len(white) < max(2, 0.32 * len(path)) or white[0] == 0 or white[-1] == len(path) - 1:
            continue
        if path[: white[0]].min() <= 125 and path[white[-1] + 1 :].min() <= 125:
            votes += 1
    return votes >= 6


def _parallel(a, b, color, scale):
    return (
        abs(a['axis'] @ b['axis']) >= 0.88
        and min(a['width'], b['width']) >= max(a['width'], b['width']) * 0.45
        and max(a['seed'], b['seed']) >= 0.5
        and norm(a['center'] - b['center']) <= 0.7 * scale
        and min(norm(a['ctx']), norm(b['ctx'])) >= 9
        and cosine(a['ctx'], b['ctx']) >= 0.72
        and max(cosine(a['raw'], color), cosine(b['raw'], color)) >= 0.88
        and min(cosine(a['raw'], color), cosine(b['raw'], color)) >= 0.35
    )


def fragments(good, seed, gray, context, original, center, height, scale, stop):
    """Connected ink interiors restricted to a single, already trusted person."""
    n, labels, info, _ = cv2.connectedComponentsWithStats(np.uint8(good), connectivity=8)
    keep, paired = np.zeros(n, bool), np.zeros(n, bool)
    ids = np.flatnonzero(info[1:, 4] >= 22) + 1
    if len(ids) > 160:
        return None
    bars = []
    for i in ids:
        gar._poll(stop)
        x, y, w, h, count = map(int, info[i])
        if count > 90000:
            continue
        v, u = np.where(labels[y : y + h, x : x + w] == i)
        yy, xx = v + y, u + x
        inside = int(seed[yy, xx].sum())
        ab = lab(original[yy, xx])[:, 1:]
        shade = np.median(ab, axis=0)
        agree = cosine(shade, center)
        if (
            count >= max(23, height**2 * 0.00052)
            and (inside >= 8 or count >= max(34, height**2 * 0.001) and agree >= 0.90)
            and agree >= 0.87
            and 0.42 < norm(shade) / max(1.0, norm(center)) < 1.7
            and np.median(norm(ab - shade)) <= 8
        ):
            keep[i] = True
        if count < max(40, scale**2 * 0.0012) or max(w, h) < 0.17 * scale:
            continue
        xy = np.column_stack((xx, yy))
        eigen, axis = np.linalg.eigh(np.cov(xy.T))
        width = np.sqrt(max(0.1, eigen[0]))
        if eigen[1] >= 7 * eigen[0] and 1 <= width <= 0.061 * scale:
            ctx = np.median(lab(context[yy, xx])[:, 1:], axis=0)
            bars.append(
                dict(
                    id=int(i),
                    seed=inside / count,
                    xy=xy,
                    width=width,
                    axis=axis[:, 1],
                    center=np.mean(xy, axis=0),
                    ctx=ctx,
                    raw=shade,
                )
            )
    seams = 0
    if len(bars) <= 32:
        for a, b in combinations(bars, 2):
            gar._poll(stop)
            if _parallel(a, b, center, scale) and (
                _stripe(a, b, labels, gray, scale) or _stripe(b, a, labels, gray, scale)
            ):
                paired[[a['id'], b['id']]] = True
                seams += 1
    return (keep & ~paired)[labels] & ~seed, paired[labels], seams


def _paint(old, source, target, mode, registered=None):
    """Adjust hue at each pixel's actual L*, retaining its original integer luma."""
    a = lab(old)
    uv = a[:, 1:]
    power = norm(uv)
    b = a.copy()
    if mode == 'rotate':
        alpha = np.arctan2(source[0] * target[1] - source[1] * target[0], float(source @ target))
        strength = pl.ramp(uv @ direction(source) / np.maximum(1.0, power), 0.67, 0.95)
        strength *= 1 - pl.ramp(norm(uv - source), 12.0, 22.0)
        strength *= pl.ramp(a[:, 0], 12.0, 33.0) * pl.ramp(power, 4.0, 11.0)
        delta = np.clip(alpha, -0.34, 0.34) * strength
        b[:, 1] = np.cos(delta) * uv[:, 0] - np.sin(delta) * uv[:, 1]
        b[:, 2] = np.sin(delta) * uv[:, 0] + np.cos(delta) * uv[:, 1]
    else:
        strength = pl.ramp(a[:, 0], 11.0, 33.0) * (1 - pl.ramp(a[:, 0], 82.0, 95.0))
        if mode == 'pair':
            strength *= pl.ramp(power, 2.0, 6.0)
            if registered is not None:
                align = uv @ direction(target) / np.maximum(1.0, power)
                strength[registered] *= 1 - pl.ramp(align[registered], 0.64, 0.88)
            change = np.clip(norm(target) - power, -5.0, 10.0) * 0.67
        else:
            strength *= pl.ramp(uv @ direction(source), -3.0, 5.0)
            strength *= 1 - pl.ramp(norm(uv - source), 12.0, 25.0)
            change = np.clip(norm(target) - power, 0.0, 10.0) * 0.72
        mix = (strength * 0.78)[:, None]
        shade = (1 - mix) * uv + mix * np.maximum(norm(target), power)[:, None] * direction(target)
        b[:, 1:] = (
            shade / np.maximum(0.01, norm(shade))[:, None] * (power + change * strength)[:, None]
        )
    # A geometric vote alone cannot justify an arbitrarily large pigment shift.
    shift = b[:, 1:] - uv
    b[:, 1:] = uv + shift * np.minimum(1.0, 28.0 / np.maximum(1.0, norm(shift)))[:, None]
    # Subtract both transforms to make a no-op an exact RGB fixed point.
    diff = cv2.cvtColor(b[None], cv2.COLOR_LAB2RGB)[0] - cv2.cvtColor(a[None], cv2.COLOR_LAB2RGB)[0]
    tint = old + diff * 255.0
    tint -= (tint @ np.array([0.299, 0.587, 0.114], 'f'))[:, None]
    y = ml.luma(old[None])
    result = pe.exact(compress(y, tint)[None], y)[0]
    return np.where((strength > 0.01)[:, None], result, old)


def _accents(p, box, sites, target, printed):
    """Do not erase a badge or accent seen in multiple source layers."""
    raw, context, precise = [
        lab(layer[box][sites])[:, 1:] for layer in (p.unaltered, p.context, p.precise)
    ]

    def similarity(x, y):
        return np.sum(x * y, axis=1) / np.maximum(1.0, norm(x) * norm(y))

    disputed = raw @ direction(target) < 0.7 * norm(raw)
    strong = (norm(raw) > 36) & (norm(context) > 30) & (similarity(raw, context) > 0.88)
    agreement = (
        (norm(raw) >= 13)
        & (norm(context) >= 14)
        & (norm(precise) >= 14)
        & (similarity(precise, context) > 0.94)
        & (similarity(raw, context) > 0.90)
        & (similarity(raw, precise) > 0.90)
    )
    previous = lab(printed[box][sites])[:, 1:]
    retained = (
        (norm(previous) > 15)
        & (previous @ direction(target) < 0.7 * norm(previous))
        & (norm(context) > 14)
        & (norm(precise) > 14)
        & (similarity(previous, context) > 0.91)
        & (similarity(previous, precise) > 0.91)
        & (similarity(context, precise) > 0.94)
    )
    return retained | (disputed & ((norm(raw) > 48) | strong | agreement))


def _trim(p, held, parts, printed, trial, record, aim, scale, stop):
    _, instances, safe, _ = parts
    i, owner = record['item'], record['owner']
    face = p.portraits[owner - 1]
    x, y, r, b = face['head']
    height = b - y
    radius = 1.32 * max(height, r - x)
    left, right = max(0, int((x + r) * 0.5 - radius)), int((x + r) * 0.5 + radius) + 1
    top, bottom = max(0, int(b - 0.60 * height)), int(b + 1.1 * height) + 1
    box = np.s_[top:bottom, left:right]
    seed = (instances == i) & (safe > 0) & ~held & (p.owners == owner)
    # Flooded object IDs may span the pale stripe next to a dark strip.
    # Limit the *original* seed too, not just the new connected components.
    seed &= (p.g >= record['paper'] - 16) & (p.g <= record['paper'] + 16)
    if not 300 <= seed.sum() <= 90000:
        return
    old = printed[seed]
    center = np.median(lab(old)[:, 1:], axis=0)
    raw = np.median(lab(p.unaltered[seed])[:, 1:], axis=0)
    if not 6 <= norm(center) <= 48 or cosine(center, raw) < 0.7:
        return
    target = center
    if aim:
        goal = np.asarray(aim['goal'], 'f')
        target = direction(0.77 * direction(goal) + 0.23 * direction(center)) * norm(center)
        if norm(target - center) > 11 or cosine(goal, center) < 0.61:
            return
        trial[seed] = _paint(old, center, target, 'rotate')
        target = np.median(lab(trial[seed])[:, 1:], axis=0)
    good = (
        (np.abs(p.g[box].astype('f') - record['paper']) <= 5)
        & ((instances[box] == 0) | (instances[box] == i))
        & (p.owners[box] == owner)
        & (p.strength[box] >= 153)
        & ~held[box]
        & (
            ((p.mat[box] == 10) & np.isin(p.prior[box], [0, 10]))
            | ((p.prior[box] == 10) & (p.mat[box] == 0))
        )
    )
    if good.size > 1200000 or not good.any():
        return
    cuts = fragments(
        good, seed[box], p.g[box], p.context[box], p.unaltered[box], raw, height, scale, stop
    )
    if cuts is None:
        return
    extension, pairs, seams = cuts
    sites = extension | pairs
    if sites.sum() > 90000:
        return
    protected = np.zeros_like(sites)
    if sites.any():
        protected[sites] = _accents(p, box, sites, target, printed)
        trial[box][protected] = printed[box][protected]
        extension &= ~protected
        pairs &= ~protected
    # Reconsider a previously supported pixel only when its hue still conflicts.
    for mask, mode in ((extension, 'extend'), (pairs, 'pair')):
        gar._poll(stop)
        if mask.any():
            trial[box][mask] = _paint(trial[box][mask], raw, target, mode, seed[box][mask])
    return dict(
        owner=owner,
        item=i,
        area=[left, top, min(right, p.g.shape[1]), min(bottom, p.g.shape[0])],
        supported=int(seed.sum()),
        extra=int(extension.sum()),
        pairs=seams,
        stripes=int(pairs.sum()),
        accents=int(protected.sum()),
        aim=aim,
        before=center.tolist(),
        goal=target.tolist(),
    )


def _agreement(p, base, trial, held, parts, entries, stop):
    """Check all measured views including vetoed ones. Never colour a vetoed view."""
    _, instances, safe, report = parts
    active = {r['item'] for r in entries}
    for group in report['groups']:
        if not active.intersection(group['instances']):
            continue
        centers = []
        if not 2 <= len(group['instances']) <= 16:
            return False
        for i in group['instances']:
            gar._poll(stop)
            area = (instances == i) & (safe == group['id']) & ~held & (p.g > 83)
            n = area.sum()
            if n > 90000:
                return False
            if n < 90:
                continue
            tone = p.g[area].astype('f')
            inside = np.abs(tone - np.median(tone)) < 18
            if inside.sum() < 60:
                continue
            old, new = base[area][inside], trial[area][inside]
            y = ml.luma(old[None])[0]
            low, high = np.quantile(y, [0.22, 0.78])
            middle = (y >= low) & (y <= high)
            if middle.sum() < 50:
                continue
            a, b = lab(old)[:, 1:], lab(new)[:, 1:]
            centers.append(np.stack([np.median(v, axis=0) for v in (a, b, a[middle], b[middle])]))
        if len(centers) < 2:
            return False
        distances = np.stack([norm(a - b) for a, b in combinations(centers, 2)])
        for metric in (distances.mean(0), distances.max(0)):
            if np.any(metric[1::2] > metric[::2] + 0.10):
                return False
        chroma = norm(np.stack(centers)).mean(0)
        if np.any(chroma[1::2] < chroma[::2] - 0.40):
            return False
    return True


def apply(p, image, held, parts, samples, state, identity, transfers, base, stop, *, earlier=None):
    observed = thread.observe(p, held, parts, samples, stop)
    record = dict(
        version=VERSION,
        status='no-evidence',
        thread=thread.VERSION,
        observed=observed,
        entries=[],
        changed=0,
    )
    active = {r['owner'] for r in transfers if r['role'] == 'contrast' and r['kind'] == 'support'}
    if not active or not observed:
        return image, record
    aims = thread.resolve(p, state, parts, identity, observed, active, stop)
    scales = {r['owner']: r['scale'] for r in parts[-1]['poses']}
    trial = image.copy()
    for row in observed:
        gar._poll(stop)
        owner = row['owner']
        if owner not in active and owner not in aims:
            continue
        note = _trim(p, held, parts, image, trial, row, aims.get(owner), scales[owner], stop)
        if note is None:
            record.update(status='ambiguous')
            return image, record
        record['entries'].append(note)
    if not record['entries']:
        return image, record
    result = protect_edges(p, image, trial, base, stop)
    if earlier is not None and press_pigment._seams(p.g, earlier, result).any():
        # A combined change may cross the threshold relative to the original
        # print although each intermediate shift alone was small. Contract
        # only our last shift. Never edit a point in the previous proof.
        result = protect_edges(p, image, result, earlier, stop)
        if press_pigment._seams(p.g, base, result).any():
            record.update(status='seam')
            return image, record
    diff = np.any(result != image, axis=2)
    if (diff & held).any() or (diff & (p.owners == 0)).any():
        raise ValueError('Не совпала область костюма')
    if diff.any() and not _agreement(p, image, result, held, parts, record['entries'], stop):
        record.update(status='disagreement')
        return image, record
    record.update(status='hypothesis' if diff.any() else 'unchanged', changed=int(diff.sum()))
    return result, record
