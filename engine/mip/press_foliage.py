"""Check a green underpainting against the original before restoring foliage.

No reference palette is involved. Keep the local lighting and allow a panel to
veto the entire change (e.g. snow, sunset or a computer monitor).
"""

import csv
import numpy as np
from PIL import Image
from . import moss_light as ml, surface_tint as st, visible_traits as vt
from .press_light import blur, ramp, chroma, nm, dots

TAGS = frozenset(
    (
        'forest',
        'tree',
        'grass',
        'on_grass',
        'foliage',
        'leaf',
        'bush',
        'outdoors',
        'park',
        'nature',
        'scenery',
        'indoors',
        'winter',
        'night',
        'snow',
        'bare_tree',
        'autumn',
        'sunset',
        'rain',
        'computer',
        'monitor',
    )
)


def observations(root, p, cache, stop):
    """Select possible vegetation by the Precise result, verify from grayscale only."""
    lamps = {q['panel']: q['light'] for q in p.reports['light']['rows']}
    r, g, b = p.precise.transpose(2, 0, 1).astype('int16')
    green = (g > r + 2) & (g > b + 6) & (p.mat == 0) & (p.prior == 0) & ~p.lock
    rows = []
    reader = None
    for panel in p.layout['panels']:
        if stop():
            raise InterruptedError('Проверка окружения остановлена')
        x, y, r, b = panel['rect']
        item = dict(id=panel['id'], box=panel['rect'], info={})
        rows.append(item)
        pocket = green[y:b, x:r]
        if (
            lamps.get(item['id']) == 'night'
            or min(pocket.shape) < 64
            or pocket.sum() < max(180, pocket.size * 0.005)
        ):
            continue
        if reader is None:
            reader = vt.Reader(root, cache)
            paths, _ = vt.verify(root, cache)
            with paths['labels'].open(encoding='utf-8-sig', newline='') as f:
                reader.index = {
                    q['name']: i for i, q in enumerate(csv.DictReader(f)) if q['name'] in TAGS
                }
        item['info'] = reader.observe(Image.fromarray(p.g[y:b, x:r]))
    return rows, reader.proof if reader else {}


def probability(row):
    f = row['info']

    def top(*names):
        return max(f.get(k, 0) for k in names)

    nature = top('forest', 'tree', 'grass', 'on_grass', 'foliage', 'leaf', 'bush')
    second = top('outdoors', 'park', 'nature', 'scenery')
    against = top(
        'indoors',
        'winter',
        'night',
        'snow',
        'bare_tree',
        'autumn',
        'sunset',
        'rain',
        'computer',
        'monitor',
    )
    if against > 0.3 and nature < 1.6 * against:
        return 0.0
    if nature > 0.55 and second > 0.25:
        return 1.0
    if nature > 0.3 and second > 0.20:
        return 0.84
    if nature > 0.26 and second > 0.46:
        return 0.76
    return 0.0


def nature(p, rows):
    zone = np.zeros(p.g.shape, 'f')
    lamps = {q['panel']: q['light'] for q in p.reports['light']['rows']}
    for row in sorted(
        rows, key=lambda a: -(a['box'][2] - a['box'][0]) * (a['box'][3] - a['box'][1])
    ):
        x, y, r, b = row['box']
        if lamps.get(row['id']) == 'night':
            zone[y:b, x:r] = 0.0
        else:
            zone[y:b, x:r] = probability(row)
    return zone


def garden(p, img, rows):
    canopy = nature(p, rows)
    if not np.any(canopy):
        return img
    a = ml.luma(p.precise)
    old = ml.luma(img)
    g = p.g
    rel = chroma(a, p.precise)
    uv = chroma(old, img)
    mag = nm(rel)
    size = max(5, round(min(g.shape) / 125))
    rgb = blur(rel, size)
    q = blur(uv, size)

    def emerald(x):
        # green should beat red, with a bias toward moss rather than cyan.
        return np.minimum(x[:, :, 1] - x[:, :, 0], x[:, :, 1] - x[:, :, 2])

    lead = emerald(rgb)
    strength = nm(rgb)
    k = ramp(lead, 1, 16) * ramp(strength, 13, 51)
    guard = (p.mat == 0) & (p.prior == 0) & (p.claims == 0) & (p.owners == 0)
    air = blur(guard.astype('f'), size)
    certainty = ramp(air, 0.53, 0.89)
    gate = ramp(emerald(rel), -0.5, 8) * ramp(mag, 4, 36)
    agree = dots(q, rgb) / np.maximum(nm(q) * strength, 1.0)
    mask = gate * ramp(agree, -0.72, 0.45)
    amount = 0.88
    source = 0.74 * rel + 0.26 * rgb
    target = source / np.maximum(1.0, nm(source)[:, :, None] / 62.0)
    weight = canopy * certainty * k * mask * ramp(g.astype('f'), 36, 107)
    k2 = blur(weight, 2)
    used = guard & ~p.lock & (g > 32) & (canopy > 0) & (k2 > 0.045)
    if not used.any():
        return img
    move = (target[used] - uv[used]) * (k2[used] * amount)[:, None]
    out = img.copy()
    st.transport(out, old, used, move)
    return out


def inspect(root, page, image, cache, stop):
    rows, proof = observations(root, page, cache, stop)
    out = garden(page, image, rows)
    return out, dict(
        observed=[v for v in rows if v['info']],
        proof=proof,
        panels=[r['id'] for r in rows if probability(r) > 0],
        changed=int(np.any(out != image, axis=2).sum()),
    )
