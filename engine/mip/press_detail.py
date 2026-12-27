"""Re-read one tiny figure at higher sampling density when face ownership is absent.

Two detectors must agree on geometry and two other portraits must supply the
same swatch. Never assign a cast identity from this crop. It is an independent,
local materials check for this page only.
"""

import cv2
import numpy as np
from PIL import Image
from . import moss_light as ml, surface_tint as st, surface_maps as sm
from .press_light import chroma, ramp, nm
from .press_swatches import similarity, length, angular, frame_ids, safe_fabric
from .press_borders import independent, rooted
from .runtime import digest


def iou(a, b):
    l, t, r, d = a
    x, y, u, v = b
    area = (r - l) * (d - t)
    part = max(0, min(r, u) - max(l, x)) * max(0, min(d, v) - max(t, y))
    return part / max(1, area + (u - x) * (v - y) - part)


def windows(p, areas, votes):
    if not votes:
        return []
    h, w = p.g.shape
    figures = p.reports['owners'].get('figures', [])
    keys, _ = frame_ids(p)
    pool = []
    for body in p.layout['bodies']:
        if body.get('faces') or body.get('overlay') or body.get('score', 0) < 0.71:
            continue
        box = body['rect']
        x, y, r, d = box
        if min(r - x, d - y) < 37 or (r - x) * (d - y) > h * w * 0.085:
            continue
        if not any(f['score'] >= 0.61 and iou(f['rect'], box) > 0.63 for f in figures):
            continue
        panels = [
            p0
            for p0 in p.layout['panels']
            if p0['rect'][0] <= (x + r) / 2 < p0['rect'][2]
            and p0['rect'][1] <= (y + d) / 2 < p0['rect'][3]
        ]
        if len(panels) != 1:
            continue
        bounds = panels[0]['rect']
        u = p.owners[y:d, x:r]
        if u.size == 0 or np.mean(u != 0) > 0.08:
            continue
        if np.mean((p.prior[y:d, x:r] == 3) | (p.mat[y:d, x:r] == 3)) < 0.035:
            continue
        a = {r['id']: r for r in areas}
        hits = []
        for b in areas:
            xx, yy = b['mid']
            if not (x <= xx < r and y <= yy < d and b['owner'] == 0 and b['id'] not in votes):
                continue
            if b.get('frame') != keys[panels[0]['id']]:
                continue
            if b['prior'] < 0.77 or b['use'] < 0.77 or b['uncertain'] > 18 or b['new'] < 24:
                continue
            for ref in set(q['anchor'] for q in votes.values()):
                link = []
                for k, j in votes.items():
                    if j['anchor'] != ref:
                        continue
                    head = a[k]
                    grey, shade, direction, towards = similarity(head, b)
                    if (
                        head['owner']
                        and grey <= 25
                        and shade <= 23
                        and direction >= 0.85
                        and towards >= 0.9
                    ):
                        link.append(head['owner'])
                if len(set(link)) >= 2:
                    hits.append((ref, b['id']))
        if len({k for k, _ in hits}) != 1:
            continue
        pad = round(max(r - x, d - y) * 0.34)
        crop = [
            max(bounds[0], x - pad, 0),
            max(bounds[1], y - pad, 0),
            min(w, bounds[2], r + pad),
            min(h, bounds[3], d + pad),
        ]
        if min(crop[2] - crop[0], crop[3] - crop[1]) < 64 or any(
            iou(k['body'], box) > 0 for k in pool
        ):
            continue
        pool.append(
            dict(
                body=box,
                crop=crop,
                anchor=hits[0][0],
                refs=[k for _, k in hits],
                frame=panels[0]['id'],
            )
        )
    return pool[:2]


def cloth_zoom(p, wnd, field, base, areas):
    l, t, r, b = wnd['crop']
    x, y, z, m = wnd['body']
    roi = np.s_[t:b, l:r]
    d = field[:, :, 3] - np.max(field[:, :, :3], axis=2)
    a = p.candidate[roi]
    ink = chroma(ml.luma(a), a)
    g = p.g[roi].astype('f')
    stats = {r['id']: r for r in areas}
    ref = max((stats[i] for i in wnd['refs']), key=lambda r: r['size'])
    leader = stats[wnd['anchor']]
    color = np.float32(ref['pigment'])
    confidence = d > 0.065
    # A tighter crop can confuse a cuff and hand. Require local confidence on most of the flat region.
    cells0, stat0 = independent(p)
    cells = cells0[roi]
    strengths = np.zeros(len(stat0), 'f')
    noise = strengths.copy()
    cover = np.zeros(cells.shape, bool)
    cover[max(0, y - t) : m - t, max(0, x - l) : z - l] = True
    lookup, field_ids = frame_ids(p)
    allowed = (
        cover
        & safe_fabric(p)[roi]
        & (p.owners[roi] == 0)
        & (field_ids[roi] == lookup.get(wnd['frame'], -1))
    )
    ids = np.bincount(cells[allowed & confidence], minlength=len(stat0))
    for i in np.flatnonzero((ids >= 14) & (ids >= 0.59 * stat0[:, 4])):
        mask = cells == i
        if i == 0:
            continue
        mid = np.median(ink[mask], axis=0)
        shade = float(np.median(g[mask]))
        diff = length(mid, color)
        direction = angular(mid, color)
        if direction < 0.64 or diff > 23 or abs(shade - ref['tone'][1]) > 49:
            noise[i] = 1
            continue
        if (p.owners[roi][mask] != 0).mean() > 0.04 or np.mean(p.lock[roi][mask]) > 0.12:
            continue
        if np.mean((p.mat[roi][mask] == 3) | (p.prior[roi][mask] == 3)) > 0.36:
            continue
        strengths[i] = 1
    onset = (strengths[cells] > 0) & allowed
    if onset.sum() < max(40, ref['size'] * 0.68) or np.mean(d[onset]) < 0.135:
        return base, dict(status='weak')
    y0 = ml.luma(base[roi])
    patch = base[roi].copy()
    near = cv2.distanceTransform((~onset).astype('uint8'), cv2.DIST_L2, 5)
    edge = cv2.distanceTransform(np.uint8(noise[cells] == 0), cv2.DIST_L2, 5)
    delta = nm(ink - color)
    alignment = (ink @ color) / np.maximum(1.0, nm(ink) * np.linalg.norm(color))
    good = (alignment > 0.49) & (delta < 25) & (d > 0.015) & (g > 52) & (g < 241)
    cut = (p.owners[roi] != 0) | p.lock[roi] | (p.prior[roi] == 3) | (p.mat[roi] == 3) | ~cover
    limit = max(5, round(0.063 * min(m - y, z - x)))
    reach = (near < limit) & (edge > near * 0.48) & ~cut
    # Crumpled regions may be very small and the nearest open surface may be the skirt.
    # Use a chromatic cue and the independent classification instead of spatial distance alone.
    hard = (p.owners[roi] != 0) | p.lock[roi] | ~cover
    pocket = good & (g > 78) & (d > 0.19) & (alignment > 0.78) & (delta < 16)
    visible = (g > 115) & (d > 0.28) & (alignment > 0.81) & (delta < 16)
    nearby = near < limit * 1.85
    aperture = (edge > 1.3) | (d > 0.29)
    spot = nearby & aperture & pocket
    spot &= ~hard & (~cut | visible)
    reach |= spot
    reach &= good | onset | ((d > 0.21) & (g > 85) & (alignment > 0.23) & (near < 4))
    panel = ~cut & onset
    reach &= panel | ((g > 50) & (d > 0.01))
    reach = rooted(reach & allowed, onset)
    if not reach.any():
        return base, dict(status='weak')
    # Use the same light-to-dark chroma direction as the recurring garment, attenuated in shadow.
    target = np.float32(leader['goal'])
    v = target - color
    gain = min(0.72, 34.0 / max(1.0, float(np.linalg.norm(v))))
    q = ramp(d, -0.14, 0.20) * 0.4 + 0.6
    q *= 1.0 - ramp(near, 2.0, 1.62 * limit) * 0.59
    q = np.maximum(q, np.minimum(0.94, ramp(d, 0.08, 0.51)) * ramp(alignment, 0.68, 0.85))
    taper = ramp(g, 36.0, 112.0) * ramp(y0, 33.0, 106.0) * (1 - ramp(y0, 203.0, 246.0) * 0.85)
    support = cv2.distanceTransform(np.uint8(reach), cv2.DIST_L2, 3)
    q *= taper * ramp(support, 0.08, 1.8)
    q *= 1.0 - ml.features(p.g.shape, p.portraits)[roi]
    unit = chroma(y0, patch)
    move = (v + (color - unit) * 0.48) * gain * q[:, :, None]
    changed = st.transport(patch, y0, reach, move[reach])
    out = base.copy()
    out[roi] = patch
    return out, dict(
        status='applied',
        changed=changed,
        eligible=int(reach.sum()),
        base=int(onset.sum()),
        seed=leader['id'],
        support=round(float(d[onset].mean()), 3),
        regions=int(strengths.sum()),
    )


def extra_fields(root, folder, page, windows, draft, revision, stop):
    """Re-run only the selected small views, using the same paired source files."""
    if not windows:
        return []
    folder.mkdir()
    tasks = []
    seen = set()
    enlarged = cv2.resize(draft, page.g.shape[::-1], interpolation=cv2.INTER_CUBIC)
    for i, q in enumerate(windows):
        l, t, r, b = q['crop']
        paths = []
        for key, arr in [('scan', page.g), ('draft', enlarged)]:
            path = folder / (str(i) + '-' + key + '.png')
            Image.fromarray(arr[t:b, l:r]).save(path, compress_level=2)
            paths.append(path)
        sample = sm.task_input(root, *paths)
        source = sample['scan']['sha256']
        if source in seen:
            raise ValueError('Повторяющийся фрагмент материала')
        seen.add(source)
        tasks.append(sample)
    del enlarged
    dest = folder / 'detail'
    info = sm.execute(root, dest, tasks, revision=revision, stop=stop)
    if info['profile'] != revision:
        raise ValueError('Изменился профиль материалов')
    data = []
    for i, window in enumerate(windows):
        l, t, r, b = window['crop']
        sample = tasks[i]
        for key in ('scan', 'draft'):
            path = folder / (str(i) + '-' + key + '.png')
            if digest(path) != sample[key]['sha256']:
                raise ValueError('Изменился фрагмент одежды')
        field = sm.read_field(dest, i, info, sample['scan']['sha256'])
        data.append(
            (
                cv2.resize(field, (r - l, b - t)),
                dict(
                    geometry=digest(dest / 'result.json'),
                    scan=sample['scan']['sha256'],
                    draft=sample['draft']['sha256'],
                ),
            )
        )
    return data


def apply(p, image, areas, visits, fields):
    if len(visits) != len(fields):
        raise ValueError('Нет данных о части фигур')
    out = image
    log = []
    for window, (field, proof) in zip(visits, fields):
        out, record = cloth_zoom(p, window, field, out, areas)
        log.append(dict(window=window, **proof, **record))
    return out, log
