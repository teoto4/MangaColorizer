"""Link compact fabric details using the original printed tone and face assignment.

One-way evidence from at least two separate earlier scans. A re-coloured view
never enters the pool. Previous outfits are not general character properties.
"""

import numpy as np
import cv2
from . import moss_light as ml, surface_tint
from .press_light import ramp
from .press_swatches import angular, frame_ids as _frames, safe_fabric
from .iris_review import _links


def evidence(state, revision):
    """The state can include this scan. Only prior untouched observations are valid."""
    if state is None or not revision:
        return ()
    rows = []
    for record, _, _ in state.samples:
        item = record.get('costume')
        if not item or item[0] != revision or record['offset'] >= state.offset:
            continue
        rows.extend(q for q in item[1] if q['id'] == record['id'] and q['source'] == record['page'])
    return tuple(rows)


def publish(state, page, rows, revision):
    """Prepare a fresh immutable transaction for palette_memory. No disk-backed palette."""
    if state is None or not revision:
        return state
    samples = []
    for record, vector, traits in state.samples:
        current = record.copy()
        if record['page'] == page:
            current.pop('costume', None)
            fresh = tuple(
                q for q in rows if q['id'] == record['id'] and q['source'] == page and reliable(q)
            )
            if fresh:
                current['costume'] = revision, fresh
        samples.append((current, vector, traits))
    return type(state)(state.offset, tuple(samples))


def bands(p, field, base, stop=None):
    g = p.g
    mask = (p.mat == 10) & (p.prior == 10) & (p.owners > 0) & safe_fabric(p)
    gate = mask & (field > 0.055) & (g > 75) & (g < 233)
    # A fold interrupts the region edge. Detect distinct printed levels for each body.
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    valley = cv2.erode(g, kernel)
    peak = cv2.dilate(g, kernel)
    quality = gate & ((peak - valley) < 31)
    records = []
    signs = np.zeros_like(g, 'int32')
    lights = {q['panel']: q['light'] for q in p.reports.get('light', {}).get('rows', [])}
    y = ml.luma(base)
    index, face_field = _frames(p)
    for i, face in enumerate(p.portraits):
        if stop is not None and stop():
            raise InterruptedError('Поиск деталей остановлен')
        left, upper, right, bottom = face['face']
        w = right - left
        h = bottom - upper
        if min(w, h) < 50 or min(face['head_score'], face['face_score']) < 0.52:
            continue
        if not face.get('frame') or lights.get(face['frame']) not in ('interior', 'daylight'):
            continue
        l = max(0, left - round(w * 1.25))
        r = min(g.shape[1], right + round(w * 1.25))
        t = max(0, bottom - round(h * 0.22))
        b = min(g.shape[0], bottom + round(h * 3.65))
        zone = np.s_[t:b, l:r]
        owned = p.owners[zone] == i + 1
        valid = quality[zone] & owned & (face_field[zone] == index.get(face['frame'], -1))
        hard = min(120, max(36, round(w * h * 0.002)))
        if valid.sum() < hard:
            continue
        values = g[zone].astype('i')
        hist = np.bincount(values[valid], minlength=256)
        bands = np.convolve(hist, np.ones(9), 'same')
        for _ in range(7):
            center = int(bands.argmax())
            if bands[center] < hard:
                break
            bands[max(0, center - 19) : center + 20] = 0
            gap = abs(values - center)
            core = (gap <= 6) & valid
            span = 2 * min(36, max(5, round(0.125 * min(w, h)))) + 1
            above = cv2.dilate(core.astype('uint8'), np.ones((span, span), 'uint8'))
            _, groups = cv2.connectedComponents(above)
            counts = np.bincount(groups[core])
            for label in np.flatnonzero((counts >= hard) & (counts <= 0.75 * w * h)):
                if not label:
                    continue
                canvas = core & (groups == label)
                count = int(counts[label])
                y0, x0 = np.nonzero(canvas)
                if min(np.ptp(x0), np.ptp(y0)) <= 3:
                    continue
                wx = (np.max(x0) - np.min(x0) + 1) / w
                hy = (np.max(y0) - np.min(y0) + 1) / h
                pos = [
                    abs(l + np.median(x0) - (left + right) * 0.5) / w,
                    (t + np.median(y0) - bottom) / h,
                ]
                if pos[0] > 1.31 or pos[1] < -0.1:
                    continue
                yy, xx = y0, x0
                step = max(1, count // 130)
                ix = (yy[::step] + t, xx[::step] + l)
                lum = y[ix]
                paint = base[ix].astype('f') - lum[:, None]
                shade = np.median(paint, axis=0)
                scatter = np.median(np.linalg.norm(paint - shade, axis=-1))
                alt = p.precise[ix].astype('f')
                alt -= np.sum(alt * np.float32([0.299, 0.587, 0.114]), axis=1, keepdims=True)
                tag = len(records) + 1
                rounded = lambda a: [round(float(q), 3) for q in a]
                rows = dict(
                    key=tag,
                    id=face['id'],
                    owner=int(i + 1),
                    frame=face['frame'],
                    source=face['page'],
                    light=lights[face['frame']],
                    center=[int(l + np.median(x0)), int(t + np.median(y0))],
                    position=rounded(pos),
                    scale=rounded([wx, hy]),
                    size=count,
                    coverage=round(float(count / (w * h)), 5),
                    tone=int(np.median(values[canvas])),
                    density=round(float(np.median(field[zone][canvas])), 3),
                    pigment=rounded(shade),
                    scatter=round(float(scatter), 2),
                    alternate=rounded(np.median(alt, axis=0)),
                )
                signs[zone][canvas] = tag
                records.append(rows)
    return signs, records


def metric(x, y):
    if x['id'] == y['id']:
        return 0.0
    t = abs(x['tone'] - y['tone'])
    s, z = np.abs(np.subtract(x['position'], y['position']))
    cov = max(x['coverage'], y['coverage']) / min(x['coverage'], y['coverage'])
    a, b = x['scale']
    u, v = y['scale']
    contour = min(a / u, u / a, b / v, v / b)
    if t > 11 or s > 0.51 or z > 0.62 or cov > 12 or contour < 0.25:
        return 0.0
    cost = t * 0.022 + s * 0.53 + z * 0.51 + np.log(cov) * 0.075 + 0.14 * (1 - contour)
    return 1 - float(cost)


def reliable(v):
    factor = np.linalg.norm(v['pigment'])
    return (
        54 < factor < 135
        and v['scatter'] < 19.5
        and v['scatter'] < factor * 0.29
        and v['density'] > 0.07
        and v['size'] >= 100
        and 0.004 <= v['coverage'] < 0.31
        and 95 <= v['tone'] <= 212
        and v['position'][0] < 1.05
        and v['position'][1] < 2.5
    )


def references(target, previous, peers):
    """A geometrically comparable and unambiguous colour vote per source page."""
    if (
        target['light'] not in ('daylight', 'interior')
        or target['size'] < 135
        or target['density'] < 0.06
        or target['scatter'] >= 14.0
        or target['coverage'] < 0.005
        or target['coverage'] > 0.24
        or not 93 <= target['tone'] <= 212
        or np.linalg.norm(target['pigment']) > 28
    ):
        return
    levels = {}
    for anchor in previous:
        if (
            anchor['light'] not in ('daylight', 'interior')
            or anchor['id'] not in peers
            or anchor['source'] == target['source']
            or not reliable(anchor)
        ):
            continue
        score = metric(target, anchor)
        if score < 0.49:
            continue
        levels.setdefault(anchor['source'], []).append((score, anchor))
    if len(levels) < 2:
        return
    top = []
    for marks in levels.values():
        x, r = max(marks, key=lambda a: a[0])
        if any(s > x - 0.1 and angular(r['pigment'], q['pigment']) < 0.88 for s, q in marks):
            return
        top.append((x, r))
    if max(t[0] for t in top) < 0.69:
        return
    if any(
        angular(u['pigment'], v['pigment']) < 0.96 or metric(u, v) < 0.43
        for _, u in top
        for _, v in top
        if u is not v
    ):
        return
    colors = [q['pigment'] for _, q in top]
    color = np.median(colors, axis=0)
    gain = np.linalg.norm(color)
    strength = min(gain * 0.935, 82.0)
    ref = color * strength / max(1.0, gain)
    return dict(
        goal=ref.tolist(),
        evidence=[
            dict(
                id=q['id'],
                source=q['source'],
                score=round(s, 3),
                tone=q['tone'],
                pigment=q['pigment'],
                center=q['center'],
            )
            for s, q in top
        ],
    )


def plan(page, rows, previous):
    if not rows or not previous:
        return {}
    links = _links(
        page.portraits, page.reports.get('trace', {}).get('memory', {}).get('groups', [])
    )
    pending = {}
    for r in rows:
        ref = references(r, previous, links.get(r['id'], []))
        if ref:
            pending[r['key']] = ref
    picks = {}
    for x in rows:
        k = x['key']
        if k not in pending:
            continue
        m = pending[k]
        others = [
            y
            for y in rows
            if y['key'] in pending
            and x['id'] != y['id']
            and x['frame'] != y['frame']
            and y['id'] in links[x['id']]
            and metric(x, y) > 0.62
            and angular(m['goal'], pending[y['key']]['goal']) > 0.96
        ]
        if not others or any(x['light'] != q['light'] for q in others):
            continue
        # The current alternative prediction should independently support the direction in one view.
        support = [
            r
            for r in [x, *others]
            if np.linalg.norm(r['alternate']) >= 33 and angular(r['alternate'], m['goal']) > 0.88
        ]
        # A conflicting saturated swatch is as strong as a reference only at
        # the same chroma floor required by reliable().
        if not support or any(
            np.linalg.norm(r['alternate']) >= 54 and angular(r['alternate'], m['goal']) < -0.25
            for r in [x, *others]
        ):
            continue
        if len({a['id'] for a in others}) != len(others):
            continue
        picks[k] = dict(m, peers=[y['key'] for y in others], support=[r['key'] for r in support])
    # A one-to-many match cannot be justified only from the unambiguous end.
    while picks:
        keep = {
            k: v
            for k, v in picks.items()
            if all(n in picks and k in picks[n]['peers'] for n in v['peers'])
        }
        if len(keep) == len(picks):
            break
        picks = keep
    return picks


def project(page, signs, rows, chosen, image, field):
    if not chosen:
        return image, []
    out = image.copy()
    y = ml.luma(image)
    index, face_field = _frames(page)
    allowed = safe_fabric(page)
    g = page.g
    occupied = np.zeros_like(page.lock)
    details = []
    for row in rows:
        i = row['key']
        if i not in chosen:
            continue
        seed = signs == i
        if not seed.any():
            continue
        goal = np.array(chosen[i]['goal'], 'f')
        owner = page.portraits[row['owner'] - 1]
        x, a, r, b = owner['face']
        scale = min(r - x, b - a)
        k = max(3, round(scale * 0.13))
        yy, xx = np.nonzero(seed)
        roi = np.s_[
            max(0, yy.min() - k) : int(yy.max()) + k + 1,
            max(0, xx.min() - k) : int(xx.max()) + k + 1,
        ]
        seed = seed[roi]
        # Discard detached tone fragments before growing any boundary. Grouping by tone alone can
        # mix a pleat and a shadow on an adjacent garment.
        # A single halftone dot is not an anchor, even if it matches the base tone.
        _, pieces = cv2.connectedComponents(seed.astype('uint8'), connectivity=8)
        support = np.bincount(pieces[seed], minlength=int(pieces.max()) + 1)
        seed = seed & (support[pieces] >= 3)
        if not seed.any():
            continue
        bridge = max(2, min(8, round(0.04 * scale)))
        joined = cv2.dilate(
            seed.astype('uint8'),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * bridge + 1,) * 2),
        )
        _, lobes = cv2.connectedComponents(joined, connectivity=8)
        sizes = np.bincount(lobes[seed])
        winner = sizes.argmax()
        if sizes[winner] < 0.90 * seed.sum():
            continue
        seed = seed & (lobes == winner)
        values = g[roi].astype('f')
        confident = (
            (face_field[roi] == index[row['frame']])
            & (page.owners[roi] == row['owner'])
            & (page.mat[roi] == 10)
            & (page.prior[roi] == 10)
            & (field[roi] > -0.02)
            & allowed[roi]
            & (values > 38)
        )
        # The source tone, black ink and incompatible material block growth.
        radius = cv2.distanceTransform((~seed).astype('uint8'), cv2.DIST_L2, 5)
        delta = np.abs(values - row['tone'])
        limit = max(4.0, min(13.0, 0.052 * scale))
        valid = confident & (radius < limit) & (delta < 32)
        _, lbl = cv2.connectedComponents(valid.astype('uint8'), connectivity=4)
        links = np.bincount(lbl[seed], minlength=int(lbl.max()) + 1) > 0
        links[0] = False
        region = links[lbl]
        fade = cv2.distanceTransform((~region).astype('uint8'), cv2.DIST_L2, 5)
        # A local edge extension may reach the adjoining antialias pixels only by a path
        # through the original fabric. Crossing the ink would colour the cast shadow.
        step = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        fringe = region.copy()
        for _ in range(2):
            fringe |= confident & (delta < 55) & (cv2.dilate(fringe.astype('uint8'), step) > 0)
        frequency = ramp(fade, 0.0, 3.5)
        nearby = confident & (fade <= 2.25)
        # A wide unprinted area beside the swatch is another surface, not a fold.
        paper = values > row['tone'] + 37
        open_white = (
            cv2.morphologyEx(
                paper.astype('uint8'),
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            )
            > 0
        )
        shine = nearby & paper & ~open_white
        # Bright ridges inside a pleat can separate the antialias ramp from the
        # darker side. Grow back through bright paper, but never through an ink line.
        inside = (
            cv2.morphologyEx(
                (fringe | shine).astype('uint8'),
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            )
            > 0
        )
        back = fringe | shine
        for _ in range(3):
            back |= inside & confident & ~open_white & (cv2.dilate(back.astype('uint8'), step) > 0)
        # Only the cast inside a *closed* pleat can be softened. Keep the low value
        # of the engraved dots in the shadow, and stay off the surrounding shirt.
        closed = np.zeros_like(seed, 'uint8')
        outlines, _ = cv2.findContours(
            inside.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(closed, outlines, -1, 1, -1)
        tucked = (
            (closed > 0) & ~back & confident & (fade < 0.08 * scale) & (values < row['tone'] + 18)
        )
        use = (back | tucked) & confident
        # Only keep antialiased ridges reachable without crossing protected ink.
        _, pieces = cv2.connectedComponents(use.astype('uint8'), connectivity=4)
        anchored = np.bincount(pieces[seed], minlength=int(pieces.max()) + 1) > 0
        anchored[0] = False
        use = anchored[pieces]
        if use.sum() > 6 * seed.sum() or (occupied[roi] & use).any():
            return image, []
        local = out[roi]
        shade = local.astype('f') - y[roi][:, :, None]
        weight = 0.95 * ramp(values, 38, 103) * ramp(y[roi], 22, 96) * (1 - ramp(y[roi], 217, 252))
        weight *= 1.0 - frequency
        weight *= 1.0 - 0.52 * ramp(delta, 21.0, 61.0)
        pigment = goal + (shade - np.float32(row['pigment'])) * 0.34
        # A white highlight can inherit a complementary cast. Take out its old
        # hue first, letting a trace of the new reflected colour remain.
        gleam = ramp(values, row['tone'] + 37, row['tone'] + 85)
        weight[shine] = 0.94 - 0.18 * frequency[shine]
        pigment[shine] = goal * (0.42 - 0.34 * gleam[shine, None])
        rim = back & ~fringe & ~shine
        pigment[rim] = goal * 0.46
        weight[rim] = 0.83 * ramp(values[rim], 44, 93)
        weight[tucked] = 0.84 * ramp(values[tucked], 40, 110)
        pigment[tucked] = goal * 0.30
        where = use & (weight > 0.02)
        before = local.copy()
        move = (pigment[where] - shade[where]) * weight[where, None]
        n = surface_tint.transport(local, y[roi], where, move)
        if n:
            if not np.array_equal(before[~where], local[~where]):
                raise ValueError('Цвет вышел за пределы детали')
            occupied[roi] |= where
            details.append(
                dict(
                    id=row['id'],
                    index=i,
                    changed=n,
                    center=row['center'],
                    tone=row['tone'],
                    **chosen[i],
                )
            )
    if not np.array_equal(ml.luma(out), y) or np.any(out[page.lock] != image[page.lock]):
        raise ValueError('Нарушена яркость деталей одежды')
    if len(details) != len(chosen):
        return image, []
    return out, details


def compare(page, margin, image, previous, excluded, stop=None):
    if margin is None or not page.portraits:
        return image, dict(status='insufficient', observed=[], changed=0)
    # Measure only the pre-palette image. A retouched view cannot replenish a colour.
    base = page.unaltered if page.unaltered is not None else page.candidate
    signs, rows = bands(page, margin, base, stop=stop)
    # Repeated colours are observed *before* projecting any new swatch. Reject a
    # source overlapping an earlier, independent wardrobe correction.
    invalid = set(np.unique(signs[excluded])) - {0}
    rows = [r for r in rows if r['key'] not in invalid]
    selected = plan(page, rows, previous)
    # Do not let a previous palette transfer create another independent vote.
    changed = set()
    if base is not page.candidate:
        moved = np.max(cv2.absdiff(base, page.candidate), axis=2) > 6
        changed = set(np.unique(signs[moved]))
        # A prior correction has priority over the optional accessory pass.
        if changed.intersection(selected):
            selected = {}
    out, changes = project(page, signs, rows, selected, image, margin)
    if np.any(image[excluded] != out[excluded]):
        out, changes = image, []
    return out, dict(
        status='hypothesis' if changes else 'abstained',
        regions=len(rows),
        observed=[
            r for r in rows if reliable(r) and r['key'] not in changed and r['key'] not in selected
        ],
        updates=changes,
        changed=int(sum(q['changed'] for q in changes)),
    )
