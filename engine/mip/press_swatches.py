"""Compare recurring clothes by owner, printed value and two independent renders.

This is a hypothesis within one page. No template colour, character name,
reference picture or training mark enters the decision. A single conflicting
patch, an unknown identity, or a complexion-like destination is not a seed.
"""

import cv2
import numpy as np
from . import moss_light as ml, portrait_context as pc


def frame_ids(page):
    """Use the smallest enclosing panel, including partially overlapping insets."""
    panels = page.layout.get('panels', [])
    index = {}
    field = np.zeros_like(page.g, np.int32)

    def area(p):
        x, y, r, b = p['rect']
        return (r - x) * (b - y)

    for value, p in enumerate(sorted(panels, key=area, reverse=True), start=1):
        x, y, r, b = p['rect']
        field[max(0, y) : b, max(0, x) : r] = value
        index[p['id']] = value
    return index, field


def safe_fabric(p):
    """No later expansion overrides a competing material, claim or weak owner."""
    active = ~p.lock & (p.claims == 0)
    for layer in (p.mat, p.prior):
        active &= (layer != 1) & (layer != 3) & (layer != 12)
    if p.strength is None:
        active &= p.owners == 0
    else:
        active &= (p.owners == 0) | (p.strength >= 153)
    return active


def labels(p):
    g = p.g
    base, prior = p.mat, p.prior
    valid = (base == 10) | (prior == 10)
    guard = ~safe_fabric(p)
    # Local ink trenches and discontinuities separate adjacent regions inside the same predicted label.
    soft = cv2.GaussianBlur(g, (0, 0), 0.78)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    valley = cv2.erode(soft, kernel)
    jump = cv2.dilate(soft, kernel) - valley
    gate = (valley > 77) & (jump < 23)
    active = np.uint8(gate & valid & ~guard)
    strong = cv2.morphologyEx(active, cv2.MORPH_OPEN, kernel)
    n, ids, areas, _ = cv2.connectedComponentsWithStats(strong)
    return ids, areas


def rgbxx(a):
    return np.rint(a).astype('int32').tolist()


def surfaces(p, field):
    """Use interior samples only, and reject regions dominated by skin or hair."""
    ids, areas = labels(p)
    keys, frames = frame_ids(p)
    y = ml.luma(p.candidate)
    a = ml.luma(p.precise)
    table = []
    for i, (l, t, w, h, size) in enumerate(areas):
        if i == 0 or size < min(p.g.shape) ** 2 * 0.00031:
            continue
        l, t, w, h, size = map(int, (l, t, w, h, size))
        valid = np.s_[t : t + h, l : l + w]
        m = ids[valid] == i
        samples = np.nonzero(m)
        yy, xx = samples[0] + t, samples[1] + l
        step = max(1, size // 2600)
        at = (yy[::step], xx[::step])
        actor = np.bincount(p.owners[at])
        index = int(np.argmax(actor))
        if index > len(p.portraits):
            continue
        who = p.owners[at] == index
        if index:
            frame = keys.get(p.portraits[index - 1].get('frame'), 0)
        else:
            frame = int(np.argmax(np.bincount(frames[at][who])))
        if not frame:
            continue
        same = who & (frames[at] == frame)
        if same.sum() < 0.59 * len(at[0]):
            continue
        at = (at[0][same], at[1][same])
        raw = p.g[at]
        prior = p.prior[at]
        cl = p.mat[at]
        support = field[at]
        readable = (a[at] < 249) & (y[at] > 60) & (y[at] < 248) & (raw > 90)
        count = int(readable.sum())
        if count < 79:
            continue
        old = (p.candidate[at].astype('f') - y[at][:, None])[readable]
        precise = (p.precise[at].astype('f') - a[at][:, None])[readable]

        def pigment(xx):
            c = np.median(xx, axis=0)
            n = np.linalg.norm(xx - c, axis=-1)
            return c, np.median(n), np.percentile(n, 81)

        first, scatter, fluct = pigment(old)
        aim, drop, error = pigment(precise)
        bright = np.percentile(raw, [14, 50, 86])
        centre = [int(np.median(at[1])), int(np.median(at[0]))]
        table.append(
            dict(
                id=int(i),
                bounds=[l, t, w, h],
                size=size,
                owner=index,
                frame=frame,
                votes=round(float(actor[index] / sum(actor)), 2),
                tone=rgbxx(bright),
                mid=centre,
                prior=round(float((prior == 10).mean()), 2),
                use=round(float((cl == 10).mean()), 2),
                confidence=round(float((support >= 0.06).mean()), 2),
                opposition=round(float((support < -0.14).mean()), 2),
                mad=round(float(scatter), 1),
                broad=round(float(fluct), 1),
                strength=round(float(np.linalg.norm(first)), 1),
                pigment=rgbxx(first),
                goal=rgbxx(aim),
                new=round(float(np.linalg.norm(aim)), 1),
                error=round(float(error), 1),
                uncertain=round(float(drop), 1),
            )
        )
    return ids, sorted(table, key=lambda z: -z['size'])


def cast(p):
    portraits = p.portraits
    keys = {r['id']: i + 1 for i, r in enumerate(portraits)}
    links = {i: {i} for i in keys.values()}
    for group in p.reports.get('trace', {}).get('memory', {}).get('groups', []):
        present = {keys[k] for k in group if k in keys}
        for i in present:
            links[i] = present
    return links


def angular(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1.0e-4))


def length(a, b):
    return float(np.linalg.norm(np.float32(a) - np.float32(b)))


def flesh(x):
    return x[0] > 11 and x[2] < -8 and x[0] < 50


def evidence(row):
    if row['votes'] < 0.62 or row['confidence'] < 0.53 or row['opposition'] > 0.24:
        return False
    if row['prior'] < 0.7 or row['use'] < 0.9 or row['new'] < 32:
        return False
    if row['uncertain'] > 14 or row['error'] > 31 or row['mad'] > 14 or row['broad'] > 31:
        return False
    if row['uncertain'] / row['new'] > 0.29:
        return False
    if row['tone'][1] > 228 or row['tone'][1] < 100:
        return False
    return True


def alternative(x):
    anchor = x['pigment']
    target = x['goal']
    skinlike = target[0] > 4 and target[2] < -0.48 * target[0]
    if skinlike:
        return False
    if flesh(anchor):
        return length(anchor, target) > 20
    return False


def micro(p, b, house, views):
    """A tiny face must resemble two views and be separated from rival portraits."""
    if (
        views is None
        or min(b['prior'], b['use']) < 0.92
        or b['confidence'] < 0.62
        or b['votes'] < 0.93
    ):
        return False
    d, signals = views
    key = b['owner'] - 1
    first = p.portraits[key]
    heads = [i - 1 for i in sorted(house) if p.portraits[i - 1]['frame'] != first['frame']]
    if (
        len(heads) < 2
        or first['frame'] is None
        or min(first['head_score'], first['face_score']) < 0.51
    ):
        return False

    def coverage(i):
        x, y, r, t = p.portraits[i]['head']
        return (r - x) * (t - y)

    if coverage(key) > max(coverage(i) for i in heads) * 0.30:
        return False
    ids = {e['index']: e['pixels'] for e in p.reports.get('owners', {}).get('rows', [])}
    if not b['size'] >= 0.14 * ids.get(key + 1, p.g.size):
        return False
    dist = np.sort(d[key, heads])
    rivals = [d[key, j] for j in range(len(signals)) if j != key and j + 1 not in house]
    if dist[0] > 0.108 or dist[1] > 0.145 or (rivals and min(rivals) < dist[0] + 0.026):
        return False
    strong = signals[key]
    test = (
        'eyepatch',
        'glasses',
        'facial_hair',
        'beard',
        'goatee',
        'bald',
        'pointy_ears',
        'stubble',
        'moustache',
        'necktie',
        'tie',
        'sunglasses',
    )
    for attr in test:
        a = strong.get(attr, 0)
        base = [signals[j].get(attr, 0) for j in heads]
        if a > 0.45 and max(base) < 0.10 or (a < 0.10 and min(base) > 0.58):
            return False
    common = [
        'short_hair',
        'long_hair',
        'very_long_hair',
        'twin_braids',
        'ponytail',
        'bald',
        'bowl_cut',
        'afro',
        'mohawk',
    ]
    if not any(
        strong.get(s, 0) > 0.55 and sum(signals[j].get(s, 0) > 0.45 for j in heads) >= 2
        for s in common
    ):
        return False
    second = [
        'blunt_bangs',
        'parted_bangs',
        'sidelocks',
        'shirt',
        'sweater',
        'jacket',
        'tank_top',
        'dress',
        'armor',
        'uniform',
        'glasses',
        'cloak',
        'hood',
    ]
    return any(
        strong.get(s, 0) > 0.31 and max(signals[j].get(s, 0) for j in heads) > 0.32 for s in second
    )


def similarity(a, b):
    return (
        abs(a['tone'][1] - b['tone'][1]),
        length(a['pigment'], b['pigment']),
        angular(a['pigment'], b['pigment']),
        angular(a['goal'], b['goal']),
    )


def swatches(p, regions, observations):
    """At least two matching costume views in separate frames before any transfer."""
    links = cast(p)
    views = None
    area = min(p.g.shape) ** 2
    anchors = [
        c
        for c in regions
        if evidence(c) and alternative(c) and c['size'] > area * 0.0031 and c['owner'] in links
    ]
    leaders = []
    for a in anchors:
        support = []
        for b in anchors:
            if a is b or b['owner'] not in links[a['owner']]:
                continue
            grey, shade, dir_, towards = similarity(a, b)
            if (
                grey <= 38
                and shade <= 20
                and dir_ >= 0.75
                and (towards >= 0.65 or grey <= 10 and towards > 0.18)
            ):
                support.append(b)
        if not any(
            p.portraits[a['owner'] - 1].get('frame')
            and p.portraits[b['owner'] - 1].get('frame')
            and p.portraits[a['owner'] - 1]['frame'] != p.portraits[b['owner'] - 1]['frame']
            for b in support
        ):
            continue
        if a['size'] < max(b['size'] for b in support):
            continue
        if a['size'] < area * 0.0059:
            continue
        leaders.append((a, support))
    selected = {}
    for b in regions:
        if not b['owner']:
            continue  # Unassigned figures require a separate re-read.
        if (
            b['prior'] < 0.59
            or b['use'] < 0.75
            or b['tone'][1] < 79
            or b['tone'][1] > 235
            or b['strength'] > 67
        ):
            continue
        ranking = []
        for leader, others in leaders:
            candidates = [leader, *others]
            group = links[leader['owner']]
            linked = b['owner'] in group
            uncertain = (b['confidence'] < 0.15 and b['opposition'] > 0.14) or b[
                'opposition'
            ] > 0.37
            best = 0.0
            for a in candidates:
                grey, shade, direction, towards = similarity(a, b)
                if direction < 0.58 or shade > 22:
                    continue
                if towards < 0.12 and b['new'] >= 26 and b['uncertain'] < 14:
                    continue
                aligned = towards > 0.64 and b['uncertain'] < 16
                if linked:
                    if grey > 44 or (not aligned and grey > 11):
                        continue
                    if uncertain:
                        if not (
                            b['size'] < 0.105 * leader['size']
                            and grey <= 9
                            and b['prior'] >= 0.91
                            and shade < 14
                            and b['tone'][1] > 151
                        ):
                            continue
                    coeff = 1.0
                else:
                    if b['owner']:
                        if views is None and observations is not None:
                            vectors, signals = observations[:2]
                            if (
                                len(vectors) == len(signals) == len(p.portraits)
                                and len(signals) >= 3
                            ):
                                distances = pc.affinity([], vectors)
                                if distances is not None:
                                    views = np.median(distances, axis=0), signals
                        if not micro(p, b, group, views):
                            continue
                    if b['owner'] and (
                        len(links.get(b['owner'], [b['owner']])) > 1
                        or b['size'] > 0.09 * leader['size']
                    ):
                        continue
                    if (
                        grey > 9
                        or shade > 16
                        or direction < 0.76
                        or b['prior'] < 0.85
                        or b['use'] < 0.88
                    ):
                        continue
                    if uncertain:
                        continue
                    if not aligned and grey > 5:
                        continue
                    coeff = 0.89
                best = max(best, coeff)
            if best > 0:
                ranking.append((leader, best))
        if len(ranking) != 1:
            continue
        a, same = ranking[0]
        desired = np.float32(a['goal'])
        initial = np.float32(a['pigment'])
        delta = desired - initial
        same *= min(0.74, 34.0 / max(float(np.linalg.norm(delta)), 1.0))
        selected[b['id']] = dict(anchor=a['id'], goal=desired.tolist(), gain=same)
    return selected
