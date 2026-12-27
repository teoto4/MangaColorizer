"""Garment hypotheses on the original scan, with no colour or history writes.

The artwork supplies boundaries. Two pre-existing material maps, Context and
the aligned draft are observations, never a new contour. An optional caller
can inspect the proposed masks without treating them as proof of identity.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from . import press_finish


VERSION = 'garment-cells-4'
ROLES = (
    'outer',
    'inner',
    'lower',
    'band',
    'contrast',
    'accent',
    'facing',
    'placket',
    'sleeve',
    'gap',
)


def _poll(stop):
    if stop():
        raise InterruptedError('Проверка деталей одежды остановлена')


def _r(value):
    return round(float(value), 3)


def _ellipse(rx, ry=None):
    if ry is None:
        ry = rx
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rx + 1, 2 * ry + 1))


def _validate(page, draft, guard):
    g = page.g
    if g.ndim != 2 or g.dtype != np.uint8 or not g.size:
        raise ValueError('Некорректный исходный рисунок')
    for layer in (page.context, draft):
        if layer.shape != g.shape + (3,) or layer.dtype != np.uint8:
            raise ValueError('Несовместимый цветной слой')
    if not press_finish.valid_claims(page.claims, g.shape):
        raise ValueError('Неверные метки принадлежности волос')
    for layer in (page.mat, page.prior, page.owners):
        if layer is None or layer.shape != g.shape or layer.dtype != np.uint8:
            raise ValueError('Несовместимая карта материалов или владельцев')
    if page.strength is not None and (
        page.strength.shape != g.shape or page.strength.dtype != np.uint8
    ):
        raise ValueError('Несовместимая карта уверенности')
    if page.lock is None or page.lock.shape != g.shape or page.lock.dtype != np.bool_:
        raise ValueError('Несовместимая маска блокировки')
    if guard is not None and (guard.shape != g.shape or guard.dtype != np.bool_):
        raise ValueError('Несовместимая маска защиты')
    if len(page.portraits) > 255 or page.owners.max() > len(page.portraits):
        raise ValueError('Нет портрета для указанного владельца')


def _ink(g, scale):
    blur = cv2.GaussianBlur(g, (0, 0), min(1.3, max(0.8, 0.9 * scale)))
    box = 2 * max(3, round(5 * scale)) + 1
    valley = cv2.subtract(cv2.blur(blur, (box, box)), blur)
    ink = np.uint8((blur < 62) | ((blur < 238) & (valley > 13)))
    return blur, ink


def _energy(blur, scale):
    def axis(x, y):
        slope = cv2.Sobel(blur, cv2.CV_32F, x, y)
        return cv2.GaussianBlur(slope * slope, (0, 0), scale)

    return axis(1, 0), axis(0, 1)


def _orient(blur, ink, scale):
    xx, yy = _energy(blur, max(1.6, scale * 2.15))
    horizontal = np.uint8((yy > 1.17 * xx) & (yy > 350) & (ink > 0))
    vertical = np.uint8((xx > 1.55 * yy) & (xx > 350) & (ink > 0))
    return horizontal, vertical


@dataclass
class _Pose:
    owner: int
    pid: str
    box: tuple
    h: float
    fx: float
    fy: float
    nx: float
    ny: float
    cx: float
    cloth: np.ndarray
    lower: float

    @property
    def roi(self):
        x, y, a, b = self.box
        return np.s_[y:b, x:a]


def _poses(page):
    bodies = {r['id']: r for r in page.layout.get('bodies', []) if r.get('id')}
    height, width = page.g.shape
    for i, face in enumerate(page.portraits, 1):
        left, top, right, bottom = map(int, face['face'])
        h = (bottom - top) * 0.65 + (right - left) * 0.35
        if h < 38 or left >= right or top >= bottom or not face.get('id'):
            continue
        body = bodies.get(face.get('body'))
        if body is not None:
            x, _, a, b = map(int, body['rect'])
        else:
            x, a, b = left - h * 1.1, right + h * 1.1, bottom + 3 * h
        x = max(0, int(x - h * 0.08))
        a = min(width, int(a + h * 0.08))
        y = max(0, int(max(top, bottom - 0.82 * h)))
        b = min(height, int(min(b + h * 0.05, bottom + 5.3 * h)))
        if min(a - x, b - y) < 0.30 * h:
            continue
        roi = np.s_[y:b, x:a]
        own = page.owners[roi] == i
        cloth = (page.mat[roi] == 10) | (page.prior[roi] == 10)
        cloth &= (page.owners[roi] == 0) | own
        fx, fy = (left + right) * 0.5 - x, bottom - y
        yy, xx = np.nonzero(cloth & own)
        if yy.size < max(360, h * h * 0.09):
            continue
        lower = np.percentile(yy, 97)
        middle = (yy > fy + 0.5 * h) & (yy < fy + 2.2 * h)
        cx = np.median(xx[middle]) if middle.sum() > 50 else np.median(xx)

        # Estimate the neck near the chin. A crossed hand can bias this
        # estimate, which must be corroborated by the geometry of a cell.
        ygrid, xgrid = np.ogrid[: b - y, : a - x]
        skin = own & (page.prior[roi] == 1) & (page.mat[roi] == 1)
        skin &= (abs(xgrid - fx) < 0.81 * h) & (ygrid > fy - 0.21 * h) & (ygrid < fy + 0.46 * h)
        sy, sx = np.nonzero(skin)
        if sy.size > max(25, h * h * 0.008):
            nx = np.median(sx[sy >= np.percentile(sy, 84)])
            ny = np.percentile(sy, 96)
        else:
            nx, ny = fx + 0.21 * (cx - fx), fy + 0.16 * h
        yield _Pose(i, face['id'], (x, y, a, b), h, fx, fy, nx, ny, cx, cloth, lower)


def _curves(horizontal, q):
    """Fit short, smooth arcs after bridging interruptions at line crossings."""
    h = q.h
    r = int(np.clip(round(0.017 * h), 1, 4))
    tracks = cv2.dilate(horizontal, _ellipse(r + 1, max(1, r - 1)))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(tracks, connectivity=8)
    for i in np.flatnonzero(stats[:, 2] >= h * 0.29):
        l, t, w, a, _ = map(int, stats[i])
        if i == 0 or t < q.fy - 0.22 * h or t > q.fy + 3.45 * h:
            continue
        roi = np.s_[t : t + a, l : l + w]
        ym, xm = np.nonzero((labels[roi] == i) & (horizontal[roi] > 0))
        unique, inv = np.unique(xm, return_inverse=True)
        if unique.size < h * 0.22:
            continue
        y = np.bincount(inv, weights=ym) / np.bincount(inv) + t
        x = unique + l
        mid = (x[0] + x[-1]) * 0.5
        u = (x - mid) / h
        coeff = np.polyfit(u, y / h, 2)
        err = np.mean(np.abs(y / h - np.polyval(coeff, u)))
        if abs(coeff[1]) <= 0.86 and abs(coeff[0]) <= 1.4 and err <= 0.046:
            yield x, y, mid, coeff, err


def _waists(g, horizontal, vertical, q):
    h = q.h
    if q.lower < q.fy + 0.87 * h:
        return []
    choices = []
    rows, cols = g.shape
    vertical = cv2.dilate(vertical, _ellipse(max(1, round(0.013 * h))))

    def sample(field, x, y):
        yy = np.clip(np.int32(np.rint(y)), 0, rows - 1)
        xx = np.clip(np.int32(x), 0, cols - 1)
        return field[yy, xx]

    for x, y, mid, coeff, err in _curves(horizontal, q):
        length = len(x) / h
        dy = (y.mean() - q.fy) / h
        dx = (mid - q.cx) / h
        if not 0.67 < dy < 3.12 or length < 0.30 or abs(dx) > 1.25 or y.mean() + h * 0.18 >= rows:
            continue
        up = np.mean([sample(q.cloth, x, y - h * d) for d in (0.07, 0.16, 0.29)], axis=0)
        down = np.mean([sample(q.cloth, x, y + h * d) for d in (0.08, 0.18, 0.32)], axis=0)
        valid = (up >= 0.33) & (down >= 0.33)
        if valid.mean() < 0.58:
            continue
        offsets = (0.06, 0.11, 0.21, 0.27)
        above = np.median([sample(g, x, y - h * d) for d in offsets], axis=0)
        below = np.median([sample(g, x, y + h * d) for d in offsets], axis=0)
        diff = (below - above)[valid]
        tonal = np.median(diff)

        # Parallel stroke and longitudinal folds below the candidate.
        support = []
        for d in range(-max(6, round(0.215 * h)), round(0.215 * h) + 1):
            if abs(d) >= max(5, 0.048 * h):
                support.append((np.mean(sample(horizontal, x, y + d)), d))
        twin, delta = max(support, default=(0.0, 0.0))
        comb = np.zeros(len(x), 'f')
        for d in (0.12, 0.17, 0.22, 0.28, 0.35, 0.42):
            comb += sample(vertical, x, y + h * d)
        features = dict(
            length=_r(length),
            dy=_r(dy),
            dx=_r(dx),
            err=_r(err),
            coverage=_r(valid.mean()),
            tone=_r(tonal),
            stable=_r(np.mean(np.sign(tonal) * diff >= 24.0)),
            twin=_r(twin),
            delta=int(delta),
            pleat=_r((comb >= 2.0).mean()),
        )
        choices.append(
            dict(
                x0=int(x[0]),
                x1=int(x[-1]),
                center=[int(mid), round(float(np.mean(y)))],
                coeff=[float(k) for k in coeff],
                features=features,
            )
        )
    return choices


@dataclass
class _Geometry:
    labels: np.ndarray
    full: np.ndarray
    count: int


def _cores(ink, scale):
    """Separate partially open areas at narrow necks in the distance field.

    Examine the whole scan before considering any pose or panel. Never turn
    the boundary of a detection box into an artificial ink stroke. Keep the
    finer parent and coarser survival fraction for auditing each proposal.
    """
    distance = cv2.distanceTransform(1 - ink, cv2.DIST_L2, 5)
    radius = float(np.clip(round(2.7 * scale), 2, 4))
    n, ids, stats, _ = cv2.connectedComponentsWithStats(np.uint8(distance > radius), connectivity=4)
    small = cv2.connectedComponents(np.uint8(distance > radius * 0.53), connectivity=4)[1]
    core_area = np.bincount(ids.ravel())
    coarse = np.bincount(ids[distance > radius * 1.67], minlength=n)
    near, nearest = cv2.distanceTransformWithLabels(
        np.uint8(ids == 0), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    table = np.r_[0, ids[ids != 0]]
    if len(table) == 1:
        full = np.zeros_like(ids)
    else:
        full = table[nearest]
        full[(near > radius * 1.94) | (ink != 0)] = 0
    return _Geometry(ids, full, n), distance, stats, small, coarse / np.maximum(core_area, 1)


def _chromas(rgb):
    rgb = rgb.astype('i2')
    return np.median(rgb[:, [0, 2]] - rgb[:, 1, None], axis=0).tolist()


def _owner(owners, poses, x, y):
    owner = int(owners[1:].argmax() + 1)
    if owners[owner] < len(x) * 0.25:
        # Loose hems may be only partly owned. A rival silhouette vetoes
        # extrapolation. This fallback never creates safe unowned pixels.
        cx, cy = np.median(x), np.median(y)
        witness = [
            q.owner for q in poses.values() if q.box[0] < cx < q.box[2] and q.box[1] < cy < q.box[3]
        ]
        if len(witness) != 1 or owners[1:].sum() - owners[owner] > len(x) * 0.08:
            return 0
        owner = witness[0]
    own = owners[owner] if owner < len(owners) else 0
    rival = 1 - (owners[0] + own) / len(x)
    return owner if rival <= 0.12 and owner in poses else 0


def _read_cells(p, draft, poses, ink, scale, stop):
    geo, distance, stats, small, stable = _cores(ink, scale)
    tissue = (p.mat == 10) | (p.prior == 10)
    covered = np.bincount(geo.labels[tissue], minlength=geo.count)
    eligible = (stats[:, 4] >= 16) & (covered >= 12) & (covered >= stats[:, 4] * 0.19)
    eligible[0] = False
    cells = []
    for step, i in enumerate(np.flatnonzero(eligible)):
        if not step % 64:
            _poll(stop)
        l, t, w, height, count = map(int, stats[i])
        if min(w, height) < 2 or count < 0.055 * w * height:
            continue
        ym, xm = np.nonzero(geo.labels[t : t + height, l : l + w] == i)
        stride = max(1, count // 2500)
        x, y = xm[::stride] + l, ym[::stride] + t
        at = (y, x)
        owner = _owner(np.bincount(p.owners[at], minlength=2), poses, x, y)
        if not owner:
            continue
        q = poses[owner]
        h = q.h
        if count < 0.001 * h * h:
            continue
        x0, y0, x1, y1 = q.box
        if not (x0 <= np.median(x) < x1 and y0 <= np.median(y) < y1):
            continue
        cx, cy = np.median(x - x0), np.median(y - y0)
        depth = (cy - q.fy) / h
        if depth < -0.4 or depth > 4.75:
            continue
        _, first = np.unique(x, return_index=True)
        tx, ty = x[first], y[first]
        sky = []
        for shift in (0.07, 0.13, 0.21):
            above = (np.maximum(0, ty - round(h * shift)), tx)
            sky.append((p.mat[above] == 1) & (p.prior[above] == 1) & (p.owners[above] == owner))
        touches = np.mean(sky, axis=0) > 0.49
        m, r = p.mat[at], p.prior[at]
        raw = draft[at]
        lo = raw.min(axis=1)
        blank = (lo > 247) & (raw.max(axis=1) - lo < 7)
        slim = min(w, height) < 5 or count < 0.004 * h * h or count < 48 or covered[i] < 28
        cells.append(
            dict(
                id=int(i),
                owner=owner,
                box=[l, t, l + w, t + height],
                center=[round(float(cx + x0)), round(float(cy + y0))],
                area=count,
                slim=bool(slim),
                scale=_r(count / h**2),
                radius=_r(float(distance[at].max()) / h),
                parent=int(small[y[0], x[0]]),
                survival=_r(stable[i]),
                w=_r(w / h),
                h=_r(height / h),
                u=_r((cx - q.nx) / h),
                v=_r(depth),
                dx=_r((cx - q.fx) / h),
                vmin=_r((y.min() - y0 - q.fy) / h),
                vmax=_r((y.max() - y0 - q.fy) / h),
                touch=_r(touches.sum() / h),
                assigned=_r(((m == 10) | (r == 10)).mean()),
                both=_r(((m == 10) & (r == 10)).mean()),
                hair=_r(((m == 3) & (r == 3)).mean()),
                skin=_r(((m == 1) & (r == 1)).mean()),
                own=_r((p.owners[at] == owner).mean()),
                blank=_r(blank.mean()),
                tone=float(np.median(p.g[at])),
                range=np.percentile(p.g[at], [12, 88]).tolist(),
                context=_chromas(p.context[at]),
                draft=_chromas(raw),
            )
        )
    return geo, cells


def _conflict(a, b):
    """Use the printed frame and head overlap veto of actor_memory.conflict."""
    if a.get('frame') and a['frame'] == b.get('frame'):
        return True
    if a.get('body') and a['body'] == b.get('body'):
        return True
    x, y, r, s = a.get('head') or a['face']
    l, t, u, v = b.get('head') or b['face']
    overlap = max(0, min(r, u) - max(x, l)) * max(0, min(s, v) - max(y, t))
    return overlap > 0.16 * min((r - x) * (s - y), (u - l) * (v - t))


def _link_groups(page, poses):
    """Only original portrait links can propose an association.

    A conflicting pair splits the entire proposed chain. Matching clothing,
    colour, proximity or two links through an intermediary cannot override it.
    """
    memory = (page.reports.get('trace') or {}).get('memory') or {}
    chains = (memory.get('groups') or []) if memory.get('identity') == 'portrait-groups-1' else []
    chains = [row for row in chains if isinstance(row, (list, tuple))]
    ids = [row.get('id') for row in page.portraits]
    shared = {}
    for owner, q in poses.items():
        links = [i for i, chain in enumerate(chains) if q.pid in chain]
        certain = len(links) == 1 and ids.count(q.pid) == 1 and chains[links[0]].count(q.pid) == 1
        key = ('trace', links[0]) if certain else ('single', owner)
        shared.setdefault(key, []).append(owner)
    result = []
    for owners in shared.values():
        conflict = any(
            _conflict(page.portraits[i - 1], page.portraits[j - 1])
            for n, i in enumerate(owners)
            for j in owners[:n]
        )
        result.extend([[i] for i in owners] if conflict else [owners])
    return result


def _weighted_middle(rows, key):
    vals = sorted((r[key], r['area']) for r in rows)
    at = sum(cnt for _, cnt in vals) * 0.5
    for v, n in vals:
        at -= n
        if at <= 0:
            return v
    return 0.0


def _eligible(c):
    if c['slim'] or c['hair'] > 0.32 or c['blank'] > 0.69 or c['radius'] < 0.022:
        return False
    if c['survival'] < 0.12 or c['assigned'] < 0.27 or (c['own'] < 0.22 and c['both'] < 0.7):
        return False
    # Similar skin votes in both colour observations are evidence against
    # untrusted islands (fingers, hands and bags).
    a, b = c['context']
    u, v = c['draft']
    if a > 13 and b < -15 and u > 16 and v < -14 and c['both'] < 0.6:
        return False
    if b < -17 and c['both'] < 0.22:
        return False
    return c['skin'] <= 0.27 or (c['radius'] >= 0.08 and b >= 1)


def _confidence_seam(item, h):
    f = item['features']
    if not (
        0.83 <= f['dy'] <= 2.85
        and f['length'] >= 0.55
        and f['pleat'] >= 0.16
        and f['twin'] >= 0.21
        and abs(f['delta']) >= 0.057 * h
        and abs(f['dx']) < 1.04
    ):
        return 0.0
    return float(
        0.55 * min(1.35, f['length'])
        + 0.88 * f['twin']
        + 0.37 * f['pleat']
        + 0.24 * f['coverage']
        - 0.93 * f['err']
        - 0.19 * abs(f['dx'])
    )


def _select_seams(owners, poses, curves, rows):
    # A single double stroke can be a cuff or trim. On flat white surfaces
    # require a second view with compatible depth and distance between lines.
    flat, candidates = {}, {}
    for i in owners:
        candidates[i] = []
        total = sum(c['area'] for c in rows[i])
        bright = sum(c['area'] for c in rows[i] if c['tone'] >= 238)
        flat[i] = bright / max(1, total)
        if flat[i] < 0.8:
            continue
        for item in curves[i]:
            h = poses[i].h
            f = item['features']
            confidence = _confidence_seam(item, h)
            if confidence < 0.78:
                continue
            depth = f['dy'] + min(0, f['delta']) / h
            spacing = abs(f['delta']) / h
            candidates[i].append((confidence, item, depth, spacing))
    picked = {}
    for i in owners:
        best = 0.0
        for confidence, item, d, s in candidates[i]:
            votes = [
                j
                for j in owners
                if i != j
                and any(abs(d - e) < 0.35 and abs(s - t) < 0.096 for _, _, e, t in candidates[j])
            ]
            score = confidence + 0.17 * len(votes)
            if votes and score > best:
                best = score
                picked[i] = dict(
                    item,
                    votes=votes,
                    score=_r(score),
                    evidence='Повторная поперечная граница, параллельный штрих и продольные складки',
                )
    return picked, flat


def _neck_seed(rows):
    possible = []
    for c in rows:
        if not (
            0.26 < c['v'] < 1.08
            and abs(c['dx']) < 0.86
            and abs(c['u']) < 0.91
            and c['touch'] > 0.079
            and c['scale'] > 0.032
            and c['radius'] > 0.071
            and c['own'] > 0.51
            and c['tone'] > 226
        ):
            continue
        score = (
            0.74 * min(c['touch'] / 0.3, 1)
            + 0.45 * min(c['scale'] / 0.115, 1)
            + 0.25 * min(c['radius'] / 0.13, 1)
            + 0.25 * c['assigned']
            + 0.24 * c['own']
            - 0.36 * abs(c['u'])
            - 0.76 * abs(c['v'] - 0.59)
        )
        possible.append((score, c))
    return max(possible, key=lambda t: t[0], default=(0, None))


def _colour(c):
    return np.array([*c['context'], 0.48 * c['draft'][0], 0.48 * c['draft'][1]], dtype='f')


def _neck_consensus(owners, rows, flat):
    seeds = {}
    for i in owners:
        if flat[i] < 0.8:
            continue
        score, seed = _neck_seed(rows[i])
        if score < 0.9 or seed is None:
            continue
        lateral = [
            c
            for c in rows[i]
            if c['id'] != seed['id']
            and -0.28 < c['v'] < 1.37
            and c['scale'] > 0.04
            and abs(c['dx'] - seed['dx']) > 0.34
            and c['assigned'] > 0.49
            and c['tone'] > 226
        ]
        if lateral:
            side = np.median([_colour(c) for c in lateral], axis=0)
            seeds[i] = (seed, _colour(seed), side, score)
    if len(seeds) < 2:
        return {}
    consensus = np.median([mid - side for _, mid, side, _ in seeds.values()], axis=0)
    gap = np.linalg.norm(consensus)
    if gap < 9 or np.linalg.norm(consensus[:2]) < 5:
        return {}
    aligned = [
        i
        for i, (_, center, side, _) in seeds.items()
        if np.dot(center - side, consensus) / gap > 4.5
    ]
    if len(aligned) < 2:
        return {}
    out = {}
    for i in aligned:
        seed, center, side, score = seeds[i]
        out[i] = dict(
            cell=seed['id'],
            dx=seed['dx'],
            v=seed['v'],
            center=center.tolist(),
            side=side.tolist(),
            score=_r(score),
            gap=_r(gap),
            votes=[j for j in aligned if j != i],
            evidence='Контакт под шеей и повторяемое отличие от боковых частей',
        )
    return out


def _cell_pos(c, field):
    x, y, a, b = c['box']
    iy, ix = np.nonzero(field[y:b, x:a] == c['id'])
    return iy + y, ix + x


def _below(x, cut, h):
    left, right = cut['x0'], cut['x1']
    mid = 0.5 * (left + right)
    u = (x - mid) / h
    a, b, c = cut['coeff']
    # Outside the observed span use the terminal tangent, never an evolving
    # quadratic. This estimate can select an existing cell but cannot cut it.
    v = np.clip(u, -0.5 * (right - left) / h, 0.5 * (right - left) / h)
    f = (a * v + b) * v + c + (u - v) * np.clip(2 * a * v + b, -0.66, 0.66)
    return f * h + min(0, cut['features']['delta'])


def _seam_support(c, q, cut, ids):
    y, x = _cell_pos(c, ids)
    x, y = x - q.box[0], y - q.box[1]
    track = _below(x, cut, q.h)
    side = np.sign(cut['center'][0] - q.nx)
    u = side * (x - cut['center'][0]) / q.h
    span = 0.5 * (cut['x1'] - cut['x0']) / q.h
    inside = (u > -span - 0.27) & (u < span + 0.77)
    d = y - track
    below = (d >= -0.025 * q.h) & inside
    band = below & (d < abs(cut['features']['delta']) + 0.015 * q.h)
    return _r(below.mean()), _r(band.mean())


def _facing(c, neck, full, q):
    """Test actual contact across the next stroke under the neck patch."""
    if not (
        neck['v'] + 0.08 < c['v'] < neck['v'] + 1.0
        and abs(c['dx'] - neck['dx']) < 0.48
        and c['scale'] > 0.018
        and c['radius'] > 0.05
    ):
        return False
    yy, xx = _cell_pos(c, full)
    x, pos = np.unique(xx, return_index=True)
    y = yy[pos]
    touches = np.zeros_like(y, bool)
    for dz in (0.042, 0.08, 0.14, 0.21):
        touches |= full[np.maximum(0, y - round(q.h * dz)), x] == neck['cell']
    shoulder = np.sum(touches) / q.h
    if shoulder < 0.083:
        return False
    proto, lateral = np.array(neck['center']), np.array(neck['side'])
    own = _colour(c)
    margin = np.linalg.norm(own - lateral) - np.linalg.norm(own - proto)
    delta = np.linalg.norm(own[:2] - lateral[:2]) - np.linalg.norm(own[:2] - proto[:2])
    c.update(contact=_r(shoulder), distance_margin=_r(margin), context_margin=_r(delta))
    return max(margin, delta) > -1.6 and (abs(c['dx'] - neck['dx']) < 0.34 or shoulder > 0.21)


def _classify_flat(cells, q, cut, neck, geo):
    for c in cells:
        if cut:
            below, band = _seam_support(c, q, cut, geo.labels)
            c.update(below=below, band=band)
            if below > 0.71 and c['v'] > 0.83:
                if band > 0.66 and c['h'] < 0.51:
                    c.update(role='band', reason='Узкая полоса между поперечными штрихами')
                elif c['assigned'] > 0.61 and c['blank'] < 0.5:
                    c.update(role='lower', reason='Ниже подтверждённой поперечной границы')
                continue
        if neck and c['id'] == neck['cell']:
            c.update(role='inner', reason='Под горловиной, подтверждено повторением в других позах')
            continue
        if neck and _facing(c, neck, geo.full, q):
            c.update(
                role='facing',
                reason='После второй дуги под горловиной. Назначение требует проверки',
            )
            continue
        if c['context'][0] > 14 and c['context'][1] < 1 and c['both'] < 0.66:
            continue
        weak = c['skin'] > 0.32 and c['radius'] > 0.135 and c['context'][1] > 1
        if (c['assigned'] > 0.59 or weak) and c['tone'] > 235 and (c['v'] < 2.7 or cut is None):
            c.update(role='outer', reason='Соседние и боковые детали верхнего слоя')


def _base_ref(cells):
    """Estimate the dominant upper tone, discounting narrow neck trim."""
    upper = [
        c
        for c in cells
        if -0.25 <= c['v'] <= 1.68
        and c['scale'] >= 0.012
        and c['skin'] < 0.18
        and c['assigned'] >= 0.67
        and c['own'] > 0.31
        and c['blank'] < 0.47
    ]
    if not upper:
        return None
    bins = [sum(c['area'] for c in upper if abs(c['tone'] - u) <= 18) for u in range(60, 257, 6)]
    center = 60 + 6 * int(np.argmax(bins))
    bright = [c for c in upper if c['tone'] >= 243]
    if sum(c['area'] for c in bright) > 0.20 * sum(c['area'] for c in upper):
        center = 251
    main = [c for c in upper if abs(c['tone'] - center) <= 22]
    if not main:
        return None
    core = sorted(main, key=lambda c: -c['area'])[:4]
    # The unweighted median of two samples lies halfway to a minor badge
    # or tie, which can make a shadow on the shirt look like a new fabric.
    if len(core) == 2 and core[0]['area'] > 10 * core[1]['area'] and core[1]['w'] < 0.42:
        core = core[:1]
    return dict(
        tone=_weighted_middle(main, 'tone'),
        context=np.median([c['context'] for c in core], axis=0).tolist(),
        draft=np.median([c['draft'] for c in core], axis=0).tolist(),
        anchors=[c['id'] for c in core],
    )


def _reconcile_tones(owner_rows, refs, owners, eligible):
    """Look for a wide view of the same subject when only trim is visible."""
    for i in owners:
        own = refs[i]
        # A broad, well-observed torso cannot be a collar-only crop.
        if own and any(c['w'] > 0.6 and c['scale'] > 0.1 and c['v'] > 0.45 for c in eligible[i]):
            continue
        upper = [
            c
            for c in owner_rows[i]
            if -0.27 < c['v'] < 0.68
            and not c['slim']
            and c['assigned'] > 0.58
            and c['own'] > 0.54
            and c['skin'] < 0.3
            and c['range'][1] - c['range'][0] < 22
        ]
        if not upper:
            continue
        proposals = []
        for j in owners:
            ref = refs[j]
            if j == i or not ref or 'paired' in ref or ref['tone'] < 230:
                continue
            if own and abs(own['tone'] - ref['tone']) < 35:
                continue
            for sample in eligible[j]:
                if not (
                    -0.27 < sample['v'] < 0.96
                    and sample['scale'] > 0.013
                    and ref['tone'] - sample['tone'] >= 39
                    and sample['range'][1] - sample['range'][0] < 28
                ):
                    continue
                votes = [
                    c
                    for c in upper
                    if abs(c['tone'] - sample['tone']) < 10
                    and np.linalg.norm(np.subtract(c['draft'], sample['draft'])) < 24
                    and np.linalg.norm(np.subtract(c['context'], sample['context'])) < 58
                ]
                if votes:
                    proposals.append((sum(c['area'] for c in votes), j, ref))
        if proposals:
            _, j, ref = max(proposals, key=lambda t: t[0])
            refs[i] = dict(ref, paired=j)


def _classify_toned(cells, ref):
    if ref is None:
        return
    base = ref['tone']
    context = np.array(ref['context'])
    draft = np.array(ref['draft'])
    for c in cells:
        if c['assigned'] < 0.5 or c['blank'] > 0.56:
            continue
        dr = np.linalg.norm(np.array(c['draft']) - draft)
        dc = np.linalg.norm(np.array(c['context']) - context)
        gap = abs(c['tone'] - base)
        chromatic = dc > 20 or dr > 27
        c.update(delta_tone=_r(gap), delta_context=_r(dc), delta_draft=_r(dr))
        if c['skin'] > 0.23 and not (gap >= 36 and chromatic):
            continue
        if c['context'][1] < -24 and c['draft'][1] < -16 and c['both'] < 0.37:
            continue
        if c['both'] < 0.33 and c['v'] > 1.46 and not (gap > 36 and chromatic or gap > 72):
            continue
        low = c['v'] >= 1.63 and c['vmin'] > 1.02 and c['vmax'] > 1.84
        if gap >= 37 and (chromatic or gap > 61 or (low and c['scale'] > 0.1)):
            if low:
                c.update(role='lower', reason='Другой печатный тон внизу фигуры')
            elif c['v'] < 1.53 and c['vmin'] < 1.22:
                c.update(role='contrast', reason='Контрастная деталь на верхней части одежды')
        elif (
            dr > 48
            and c['tone'] > 233
            and c['w'] < 0.46
            and c['h'] > max(0.19, c['w'] * 1.12)
            and abs(c['dx']) < 0.71
            and 0.48 < c['v'] < 1.91
            and c['both'] > 0.5
        ):
            c.update(
                role='accent', reason='Узкий центральный элемент с отдельным цветовым сигналом'
            )
        elif gap <= 32 and c['own'] >= 0.25 and c['assigned'] > 0.58:
            if dr > 45 and dc > 31:
                continue
            if c['v'] > 2.65 and (c['both'] < 0.64 or gap > 16):
                continue
            c.update(role='outer', reason='Близкий печатный тон крупных участков одной фигуры')


def _shadows(cells, ref):
    """Suppress false splits from halftones or folds of the same colour."""
    context, draft = np.array(ref['context']), np.array(ref['draft'])
    for c in cells:
        if c['slim'] or c['assigned'] < 0.48 or c['blank'] > 0.46 or c['own'] < 0.47:
            continue
        if c['hair'] > 0.26 or c['skin'] > 0.46:
            continue
        dc = np.linalg.norm(np.array(c['context']) - context)
        dr = np.linalg.norm(np.array(c['draft']) - draft)
        spread = c['range'][1] - c['range'][0]
        gap = abs(c['tone'] - ref['tone'])
        if (
            c['both'] > 0.65
            and c['skin'] < 0.1
            and c['v'] < 3.65
            and c.get('role') in ('lower', 'contrast', None)
        ):
            if spread > 0.83 * gap and spread > 45 and dr < 25 and dc < 45:
                c.update(
                    role='outer', reason='Сильный разброс тона внутри детали с тем же оттенком'
                )
            elif spread > 9 and gap < 62 and dr < 18 and dc < 24:
                c.update(role='outer', reason='Тень при сохранении обоих цветовых признаков')
        if (
            not c.get('role')
            and c['assigned'] > 0.535
            and c['own'] > 0.7
            and c['scale'] > 0.08
            and c['radius'] > 0.092
            and gap < 12
            and dc < 14
            and dr < 24
            and c['v'] < 2.35
            and c['context'][1] > -13
            and c['draft'][1] > -18
            and c['blank'] < 0.28
        ):
            c.update(role='outer', reason='Крупная область основного тона, оба наблюдения согласны')


def _accent(p, q, ref, cells, geo):
    """Look for a narrow bright detail hanging from a dark collar."""
    cuffs = [
        c
        for c in cells
        if c.get('role') == 'contrast' and c['v'] < 0.83 and c['tone'] < ref['tone'] - 36
    ]
    if not cuffs:
        return
    tone = _weighted_middle(cuffs, 'tone')
    wide = [
        c
        for c in cells
        if c.get('role') == 'outer'
        and c['w'] > 0.35
        and c['scale'] > 0.07
        and c['v'] < 1.72
        and c['tone'] > 237
    ]
    for c in cells:
        if c['slim'] or c.get('role') not in ('outer', 'accent'):
            continue
        if not (
            c['w'] < 0.42
            and 0.15 < c['h'] < 1.51
            and 0.42 < c['v'] < 1.92
            and abs(c['dx']) < 0.77
            and c['tone'] >= 236
        ):
            continue
        yy, xx = _cell_pos(c, geo.full)
        cols, pos = np.unique(xx, return_index=True)
        roof = yy[pos]
        samples = []
        for d in (0.033, 0.068, 0.11, 0.155, 0.20, 0.27):
            samples.append(p.g[np.maximum(0, roof - round(d * q.h)), cols].astype('f'))
        near = np.mean(np.min(np.abs(np.stack(samples) - tone), axis=0) < 12)
        others = [w for w in wide if w['id'] != c['id']]
        if not others:
            continue
        ref_draft = np.median([w['draft'] for w in others], axis=0)
        sep = np.linalg.norm(np.subtract(c['draft'], ref_draft))
        if (
            c['h'] > 1.47 * c['w']
            and near > 0.44
            and sep > 32
            and c['vmin'] > 0.39
            and c['assigned'] > 0.7
        ):
            c.update(
                role='accent',
                reason='Узкий элемент под контрастным воротом между полочками',
                upper_contact=_r(near),
                side_gap=_r(sep),
            )


def _forward(weights):
    """Dynamic programming for a continuous stroke ending in each column."""
    costs = np.float32([0.29, 0.061, 0, 0.061, 0.29])[:, None]
    previous = weights[0]
    route = np.zeros(weights.shape, np.int8)
    padded = np.full(weights.shape[1] + 4, -1e5, np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(padded, 5).T
    for i in range(1, len(weights)):
        padded[2:-2] = previous
        options = windows - costs
        route[i] = np.argmax(options, axis=0) - 2
        previous = options.max(axis=0) + weights[i]
    return previous, route


def _trace(route, x):
    shots = [x]
    for i in range(len(route) - 1, 0, -1):
        x += int(route[i, x])
        shots.append(x)
    return shots


def _seam_paths(g, q, cut):
    """Search the original strokes on both sides of the measured arc."""
    h = q.h
    scale = float(np.clip(h / 130, 0.7, 1.3))
    blur, ink = _ink(g, scale)
    _, minor = _orient(blur, ink, scale)
    xx, yy = _energy(blur, 2.1)
    steep = np.uint8(xx > 0.25 * yy) * ink
    signal = np.float32(0.21 * minor + 0.68 * steep + 0.11 * ink)
    wall_signal = np.float32((0.25 + 0.75 * np.clip(xx / (xx + 0.40 * yy + 100), 0, 1)) * ink)
    x = np.arange(g.shape[1], dtype='f')
    mid = np.float32(_below(x, cut, h))
    top = round(0.40 * h)
    bottom = round(0.26 * h)
    ygrid = mid[None, :] + np.arange(-top, bottom + 1, dtype='f')[:, None]
    strip = cv2.remap(signal, np.broadcast_to(x, ygrid.shape), ygrid, cv2.INTER_LINEAR)
    up, up_path = _forward(strip[: top + 1])
    dn, dn_path = _forward(strip[top:][::-1])
    a, b = up / (top + 1), dn / (bottom + 1)
    near = np.mean(strip[top - 2 : top + 3], axis=0)
    scores = 0.46 * np.minimum(a, b) + 0.20 * (a + b) + 0.14 * near
    nms = cv2.dilate(scores[None, :], np.ones((1, max(5, round(0.055 * h))), 'u1'))[0]
    peaks = np.flatnonzero(
        (scores == nms) & (a > 0.67) & (b > 0.61) & (scores > 0.66) & (near > 0.15)
    )
    observed = []
    for j in peaks:
        u1 = _trace(up_path, int(j))
        u2 = _trace(dn_path, int(j))
        xs = np.array(u1[::-1] + u2[1:])
        ys = np.rint(mid[xs] + np.arange(-top, bottom + 1)).astype(int)
        observed.append(dict(x=int(j), scores=float(scores[j]), xs=xs, ys=ys, top=top))
    return observed, wall_signal


def _strip_labels(pair, full, h):
    """Sample cells within the narrow strip between two observed paths."""
    left, right = pair
    ids = {}
    for name, p0, p1 in [('above', -0.38, -0.16), ('belt', -0.09, 0.06)]:
        a = left['top'] + round(p0 * h)
        b = left['top'] + round(p1 * h)
        xx = np.stack([left['xs'][a:b], right['xs'][a:b]], axis=1)
        yy = np.stack([left['ys'][a:b], right['ys'][a:b]], axis=1)
        for tag, w in [('mid', 0.5), ('left', -0.32), ('right', 1.32)]:
            x = np.clip(np.int32(np.rint(xx[:, 0] * (1 - w) + xx[:, 1] * w)), 0, full.shape[1] - 1)
            y = np.clip(np.int32(np.rint(yy[:, 0] * (1 - w) + yy[:, 1] * w)), 0, full.shape[0] - 1)
            vals = np.bincount(full[y, x], minlength=1)
            vals[0] = 0
            ids[name + '_' + tag] = int(vals.argmax())
    return ids


def _pairs(paths, q, cut, center, full):
    h = q.h
    side = 1 if cut['center'][0] > center else -1
    for i, left in enumerate(paths):
        for right in paths[i + 1 :]:
            width = (right['x'] - left['x']) / h
            if width >= 0.39:
                break
            if width <= 0.054:
                continue
            u = (0.5 * (right['x'] + left['x']) - center) * side / h
            if u < -0.075 or u > 0.89:
                continue
            widths = (right['xs'] - left['xs']) / h
            up, down = widths[: left['top']], widths[left['top'] :]
            if np.mean(up > 0.04) < 0.8 or np.mean(down > 0.035) < 0.75:
                continue
            if np.median(up) > 0.45 or np.median(down) > 0.5:
                continue
            codes = _strip_labels((left, right), full, h)
            if codes['above_mid']:
                yield left, right, codes


def _boundary_vote(ids, cells, neck, q):
    """Record the contact across the lower arc beneath the neck."""
    field = ids[q.roi]
    y, x = np.nonzero(field == neck['cell'])
    floor = np.full(field.shape[1], -1000, np.int32)
    np.maximum.at(floor, x, y)
    for lower in cells:
        if lower.get('role') != 'facing':
            continue
        y, x = np.nonzero(field == lower['id'])
        cols, pos = np.unique(x, return_index=True)
        gap = y[pos] - floor[cols]
        close = (gap > 0) & (gap < q.h * 0.13)
        if not np.any(close):
            continue
        xx = cols[close]
        yy = (floor[xx] + y[pos][close]) * 0.5
        span = np.ptp(xx) / q.h
        ratio = len(xx) / np.maximum(1, np.ptp(xx) + 1)
        lower.update(rim_span=_r(span), rim_coverage=_r(ratio))
        if span > 0.07 and ratio > 0.45:
            step = max(1, len(xx) // 16)
            lower['rim'] = np.int32(np.c_[xx[::step] + q.box[0], yy[::step] + q.box[1]]).tolist()


def _path_points(path, q):
    step = max(1, len(path['xs']) // 18)
    return np.int32(np.c_[path['xs'][::step] + q.box[0], path['ys'][::step] + q.box[1]]).tolist()


def _trace_front(q, cut, neck, geo, cells, paths):
    _boundary_vote(geo.full, cells, neck, q)
    h = q.h
    x, y = q.box[:2]
    pool = {c['id']: c for c in cells}
    anchor = pool[neck['cell']]
    center = anchor['center'][0] - x
    side = 1 if cut['center'][0] > center else -1
    ins = 'above_left' if side > 0 else 'above_right'
    out = 'above_right' if side > 0 else 'above_left'
    proposals = []
    for left, right, labels in _pairs(paths, q, cut, center, geo.full[q.roi]):
        current = pool.get(labels['above_mid'])
        inside = pool.get(labels[ins])
        outside = pool.get(labels[out])
        if not current or not inside or not outside:
            continue
        if current['id'] in (inside['id'], outside['id'], neck['cell']):
            continue
        if current['assigned'] < 0.27 or current['hair'] > 0.20 or current['blank'] > 0.29:
            continue
        if inside.get('role') != 'facing' or outside.get('role') != 'outer':
            continue
        width = (right['x'] - left['x']) / h
        score = min(left['scores'], right['scores']) - 0.36 * width
        if labels['above_mid'] == labels['belt_mid']:
            score += 0.16
        proposals.append((score, left, right, labels))
    if not proposals:
        return []
    score, left, right, codes = max(proposals, key=lambda t: t[0])
    if score < 0.65:
        return []
    same = [
        t for t in proposals if t[3]['above_mid'] == codes['above_mid'] and t[0] >= score - 0.33
    ]

    def mark(cell, evidence):
        cell.update(
            role='placket',
            reason=evidence,
            seam_pair=[int(left['x'] + x), int(right['x'] + x)],
        )

    above = pool[codes['above_mid']]
    mark(above, 'Два контура вдоль боковой кромки, общие с верхней деталью')
    for c in cells:
        if c['id'] == above['id'] or c['area'] < 50 or c.get('role') in ('inner', 'facing'):
            continue
        if c['v'] >= above['v'] - 0.16 or c['v'] < anchor['v'] - 0.43 or c['w'] > 0.45:
            continue
        if (
            abs(c['dx'] - above['dx']) > 0.34
            or c['skin'] > 0.32
            or c['hair'] > 0.18
            or c['assigned'] < 0.57
        ):
            continue
        yy, xx = _cell_pos(c, geo.full)
        cols, pos = np.unique(xx[::-1], return_index=True)
        base = yy[::-1][pos]
        hit = np.zeros_like(cols, bool)
        for dist in (0.046, 0.09, 0.13):
            rows = np.minimum(geo.full.shape[0] - 1, base + round(h * dist))
            hit |= geo.full[rows, cols] == above['id']
        if hit.sum() > 0.077 * h and hit.mean() > 0.36 and c['h'] / 0.95 > c['w']:
            mark(c, 'Прямое продолжение кромки выше пересечения')
    # A true lower pleat generally starts at this line. Do not join it to
    # the hanging edge without two side walls and a visible terminal tip.
    for c in cells:
        if c['id'] == above['id'] or c.get('role') in ('inner', 'facing', 'placket'):
            continue
        if (
            c['v'] < above['v']
            or c['w'] > 0.285
            or c['scale'] > 0.065
            or c['skin'] > 0.29
            or c['hair'] > 0.22
        ):
            continue
        if c['assigned'] < 0.48 or c['blank'] > 0.47 or c['own'] < 0.38:
            continue
        yy, xx = _cell_pos(c, geo.full)
        xx, yy = xx - x, yy - y
        d = yy - _below(xx, cut, h)
        if not len(d) or np.median(d) < -0.09 * h or np.median(d) > 0.53 * h:
            continue
        if d.min() > 0.295 * h or d.max() > 0.93 * h:
            continue
        if yy.max() > q.lower - 0.018 * h and c['w'] > 0.077:
            continue
        support = []
        for _, first, last, _ in same:
            at = np.clip(np.int32(np.rint(d)) + first['top'], 0, len(first['xs']) - 1)
            lo, hi = first['xs'][at], last['xs'][at]
            extension = np.clip(d - 0.25 * h, 0, 0.37 * h) * 0.34
            valid = (xx >= lo - extension - 0.015 * h) & (xx <= hi + extension + 0.015 * h)
            support.append(valid.mean())
        if max(support, default=0) < 0.58:
            continue
        c['path_support'] = _r(max(support))
        mark(c, 'Продолжающиеся стороны верхней кромки за поясом')
    return [
        dict(
            above=above['id'],
            left=_path_points(left, q),
            right=_path_points(right, q),
            strength=_r(score),
            linked=[c['id'] for c in cells if c.get('role') == 'placket'],
            reason='Две продольные линии пересекают пояс, с внутренней стороны видна деталь под воротом',
        )
    ]


def _walls(signal, q, paths, stop):
    """Trace each strong crossing far above and below the transverse seam."""
    h = q.h
    result = []
    for path in paths:
        _poll(stop)
        x = path['x']
        y = int(path['ys'][path['top']])
        u = max(0, y - round(0.76 * h))
        v = min(signal.shape[0], round(q.lower + 0.05 * h), y + round(1.22 * h))
        if v - y < 0.22 * h or y - u < 0.34 * h:
            continue
        lo = max(0, x - round(0.81 * h))
        hi = min(signal.shape[1], x + round(0.81 * h))
        up, up_path = _forward(signal[u : y + 1, lo:hi])
        dn, dn_path = _forward(signal[y:v, lo:hi][::-1])
        hit_up = float(up[x - lo] / (y - u + 1))
        hit_dn = float(dn[x - lo] / (v - y))
        if min(hit_up, hit_dn) < 0.49:
            continue
        x1 = _trace(up_path, int(x - lo))
        x2 = _trace(dn_path, int(x - lo))
        xx = np.array(x1[::-1] + x2[1:]) + lo
        yy = np.arange(u, v)
        coeff = np.polyfit((yy - y) / h, (xx - x) / h, 2)
        err = float(np.mean(abs(np.polyval(coeff, (yy - y) / h) - (xx - x) / h)))
        support = 0.38 * hit_up + 0.38 * hit_dn + 0.24 * path['scores'] - 1.42 * err
        result.append(dict(x=x, xs=xx, ys=yy, score=support))
    return result


def _side_votes(cells, wall, q, side, geo):
    coords = []
    for c in cells:
        if c.get('role') != 'lower':
            continue
        yy, xx = _cell_pos(c, geo.labels)
        row = np.clip(yy - q.box[1] - wall['ys'][0], 0, len(wall['xs']) - 1)
        relative = side * (xx - q.box[0] - wall['xs'][row])
        coords.append((c, float((relative < 0).mean())))
    return coords


def _descriptor(rows):
    return np.average([c['context'] for c in rows], axis=0, weights=[c['area'] for c in rows])


def _measure_side(q, cut, neck, geo, cells, walls):
    anchor = next(c for c in cells if c['id'] == neck['cell'])
    base = anchor['center'][0] - q.box[0]
    h = q.h
    side = 1 if cut['center'][0] > base else -1
    end = cut['x1'] if side > 0 else cut['x0']
    ordered = sorted(walls, key=lambda w: w['x'] * side)
    placket = next((c for c in cells if c.get('role') == 'placket'), None)
    fixed = (placket['seam_pair'][1 if side > 0 else 0] - q.box[0]) if placket else None
    votes = {}

    def evidence(wall):
        if wall['x'] not in votes:
            votes[wall['x']] = _side_votes(cells, wall, q, side, geo)
        return votes[wall['x']]

    choices = []
    for i, outer in enumerate(ordered):
        edge = (outer['x'] - end) * side / h
        if not -0.49 < edge < 0.50 or (outer['x'] - base) * side / h < 0.54:
            continue
        coords = evidence(outer)
        exterior = [c for c, t in coords if t < 0.24]
        exterior_area = sum(c['scale'] for c in exterior)
        if exterior_area < 0.055:
            continue
        for inner in ordered[:i]:
            width = (outer['x'] - inner['x']) * side / h
            if not 0.36 < width < 1.38 or (inner['x'] - base) * side / h < -0.1:
                continue
            if fixed is not None and abs(inner['x'] - fixed) > 0.117 * h:
                continue
            xi = evidence(inner)
            central = [c for (c, t), (_, v) in zip(coords, xi) if t > 0.7 and v < 0.31]
            area = sum(c['scale'] for c in central)
            if area < 0.058:
                continue
            delta = _descriptor(exterior) - _descriptor(central)
            reward = min(1.0, np.linalg.norm(delta) / 24)
            score = (
                outer['score']
                + 0.53 * inner['score']
                + 0.30 * reward
                + 0.24 * min(0.42, area, exterior_area)
                - 0.22 * abs(edge)
                - (0.30 * abs(inner['x'] - fixed) / h if fixed is not None else 0)
            )
            choices.append(
                dict(
                    score=float(score),
                    inner=inner,
                    outer=outer,
                    width=width,
                    central=central,
                    side=exterior,
                    delta=delta,
                    gap=[c for c, t in xi if t > 0.71],
                )
            )
    return sorted(choices, key=lambda z: -z['score'])


def _continued_sleeves(local, poses, specs):
    """Separate whole cells only after two independently observed crossings.

    The sleeve width is measured in units of face height. Its median and
    direction of contrast must repeat across views of the same subject.
    """
    observed = [options[0] for options in local.values() if options and options[0]['score'] > 1.3]
    if len(observed) < 2:
        return
    width = np.median([item['width'] for item in observed])
    delta = np.median([item['delta'] for item in observed], axis=0)
    magnitude = np.linalg.norm(delta)
    if magnitude < 9:
        return
    linked = {}
    for owner, options in local.items():
        trusted = [
            row
            for row in options
            if row['score'] >= 1.24
            and abs(row['width'] - width) < 0.18
            and np.dot(row['delta'], delta) / magnitude > 5
        ]
        if trusted:
            linked[owner] = max(trusted, key=lambda z: z['score'] - abs(z['width'] - width) * 0.75)
    if len(linked) < 2:
        return
    for owner, row in linked.items():
        q = poses[owner]
        for c in row['central']:
            c.update(
                role='sleeve',
                reason='Два шва видны над и под поясом. Ширина и цветовой переход повторяются',
            )
        for c in row['side']:
            c.update(role='lower', reason='С внешней стороны продолжающегося рукава')
        for c in row['gap']:
            c.update(
                role='gap', reason='Промежуток между кромкой и рукавом. Материал требует проверки'
            )
        specs[owner]['sleeve'] = dict(
            inside=_path_points(row['inner'], q),
            outside=_path_points(row['outer'], q),
            width=_r(row['width']),
            median_width=_r(width),
            evidence=_r(row['score']),
            contrast=[_r(t) for t in row['delta']],
            votes=[j for j in linked if j != owner],
            below=[c['id'] for c in row['central']],
            flank=[c['id'] for c in row['side']],
            opening=[c['id'] for c in row['gap']],
        )


def _describe(q, cut, neck, ref):
    return dict(
        owner=q.owner,
        portrait=q.pid,
        box=list(q.box),
        scale=_r(q.h),
        anchor=[_r(q.nx + q.box[0]), _r(q.ny + q.box[1])],
        cut=cut,
        neck=neck,
        reference=ref,
    )


def _same_object(candidate, old):
    if candidate['role'] != old['role'] or abs(candidate['tone'] - old['tone']) > 36:
        return False
    a, b = candidate['context'], old['context']
    x, y = candidate['draft'], old['draft']
    if np.linalg.norm(np.subtract(a, b)) > 42 and np.linalg.norm(np.subtract(x, y)) > 48:
        return False
    if (
        candidate['role'] in ('contrast', 'accent')
        and abs(candidate['depth'] - old['depth']) > 1.15
    ):
        return False
    return True


def _summarize(items, part_id, person, owner, role):
    return dict(
        id=part_id,
        identity=person,
        owner=owner,
        role=role,
        cells=[c['id'] for c in items],
        area=sum(c['area'] for c in items),
        tone=_weighted_middle(items, 'tone'),
        depth=_weighted_middle(items, 'v'),
        context=np.median([c['context'] for c in items], axis=0).tolist(),
        draft=np.median([c['draft'] for c in items], axis=0).tolist(),
    )


def _catalogue(poses, geo, cells, chains):
    parts, groups, by_key = [], [], {}
    lut = np.zeros(geo.count, dtype=np.uint16)
    for c in cells:
        if c.get('role'):
            by_key.setdefault((c['owner'], c['role']), []).append(c)
    for chain in chains:
        for role in ROLES:
            bucket = []
            for owner in chain:
                items = by_key.get((owner, role), [])
                if not items or sum(c['scale'] for c in items) < 0.009:
                    continue
                part = _summarize(items, len(parts) + 1, chain, owner, role)
                parts.append(part)
                lut[part['cells']] = part['id']
                # Compare against every assigned instance. A good match to
                # a single intermediary cannot merge incompatible extremes.
                group = next(
                    (
                        g
                        for g in bucket
                        if all(_same_object(part, parts[j - 1]) for j in g['instances'])
                    ),
                    None,
                )
                if group is None:
                    group = dict(
                        id=len(groups) + 1,
                        role=role,
                        instances=[],
                        owners=[],
                        portraits=[],
                        criteria=[
                            'Портрет или ранее связанная цепочка портретов',
                            'Совпадающая роль по исходным контурам',
                            'Согласованный печатный тон без сильного конфликта двух подсказок',
                        ],
                    )
                    bucket.append(group)
                    groups.append(group)
                group['instances'].append(part['id'])
                group['owners'].append(owner)
                group['portraits'].append(poses[owner].pid)
                part['group'] = group['id']
    return lut, parts, groups


def _filtered(p, guard):
    if p.strength is None:
        return np.zeros(p.g.shape, dtype=bool)
    safe = (~p.lock) & (p.claims == 0) & (p.g > 65) & ((p.prior == 10) | (p.mat == 10))
    if guard is not None:
        safe &= ~guard
    safe &= ((p.prior == 10) | (p.prior == 0)) & ((p.mat == 10) | (p.mat == 0))
    safe &= (p.owners != 0) & (p.strength >= 153)
    return safe


def _assemble(p, poses, geo, cells, chains, guard):
    lut, parts, groups = _catalogue(poses, geo, cells, chains)
    person_ids = np.array([0] + [r['owner'] for r in parts], dtype='u1')
    group_ids = np.array([0] + [r['group'] for r in parts], dtype='u2')
    instances = lut[geo.full]
    touching = (p.owners != 0) & (p.owners != person_ids[instances])
    instances[touching] = 0
    mask = group_ids[instances]
    safe = _filtered(p, guard)
    strict = np.where(safe, mask, np.uint16(0))
    for records, field in ((parts, instances), (groups, mask)):
        counts = np.bincount(field.ravel(), minlength=len(records) + 1)
        safe_counts = np.bincount(field[safe], minlength=len(records) + 1)
        for r in records:
            r['pixels'] = int(counts[r['id']])
            r['safe_pixels'] = int(safe_counts[r['id']])
    for c in cells:
        c['part'] = int(lut[c['id']])
        c['group'] = int(group_ids[c['part']])
    return mask, instances, strict, parts, groups


def _classify_chain(p, owners, poses, waists, raw, rows, geo, stop):
    cuts, flat = _select_seams(owners, poses, waists, rows)
    necks = _neck_consensus(owners, rows, flat)
    refs = {i: _base_ref(rows[i]) for i in owners}
    _reconcile_tones(raw, refs, owners, rows)
    specs, sides = {}, {}
    for i in owners:
        _poll(stop)
        q, cut, neck, ref = poses[i], cuts.get(i), necks.get(i), refs[i]
        specs[i] = _describe(q, cut, neck, ref)
        if neck or cut:
            _classify_flat(rows[i], q, cut, neck, geo)
            specs[i]['traces'] = []
            if neck and cut:
                paths, signal = _seam_paths(p.g[q.roi], q, cut)
                specs[i]['traces'] = _trace_front(q, cut, neck, geo, raw[i], paths)
                walls = _walls(signal, q, paths, stop)
                sides[i] = _measure_side(q, cut, neck, geo, raw[i], walls)
        elif ref is not None:
            _classify_toned(rows[i], ref)
            _shadows(raw[i], ref)
            _accent(p, q, ref, raw[i], geo)
    _continued_sleeves(sides, poses, specs)
    return specs.values()


def maps(page, draft, guard=None, stop=lambda: False):
    """Return three uint16 masks and a JSON-compatible proposal report.

    Supply the existing page object, a pre-aligned RGB uint8 draft and an
    optional boolean exclusion mask, all at the original scan resolution.
    The method does not change inputs, stored identities, colours or global
    thread settings. A true stop() raises InterruptedError without results.

    Zero denotes abstention. The first map indexes report['groups'], the
    second indexes report['instances'], and the third is a filtered subset
    of the first with the same IDs. IDs start at 1, are local to this run
    and need not be stable across pages or even repeated detections. Resolve
    roles from the report. None of these maps authorizes a colour transfer.
    """
    _poll(stop)
    _validate(page, draft, guard)
    poses = {q.owner: q for q in _poses(page)}
    report = dict(
        version=VERSION,
        status='no_evidence',
        shape=list(page.g.shape),
        source=page.reports.get('source'),
        groups=[],
        instances=[],
        poses=[],
        cells=[],
    )
    if not poses or page.g.min() == page.g.max():
        blank = np.zeros(page.g.shape, dtype=np.uint16)
        return blank, blank.copy(), blank.copy(), report
    scale = float(np.clip(min(page.g.shape) / 1280, 0.67, 1.52))
    blur, ink = _ink(page.g, scale)
    waists = {}
    for owner, q in poses.items():
        _poll(stop)
        major, minor = _orient(blur[q.roi], ink[q.roi], scale)
        waists[owner] = _waists(page.g[q.roi], major, minor, q)
    _poll(stop)
    geo, cells = _read_cells(page, draft, poses, ink, scale, stop)
    chains = _link_groups(page, poses)
    raw = {i: [] for i in poses}
    for c in cells:
        raw[c['owner']].append(c)
    rows = {i: [c for c in raw[i] if _eligible(c)] for i in poses}
    why = []
    for owners in chains:
        _poll(stop)
        why.extend(_classify_chain(page, owners, poses, waists, raw, rows, geo, stop))
    _poll(stop)
    mask, instances, strict, parts, groups = _assemble(page, poses, geo, cells, chains, guard)
    report.update(
        status='hypothesis' if groups else 'no_evidence',
        groups=groups,
        instances=parts,
        poses=why,
        cells=cells,
    )
    _poll(stop)
    return mask, instances, strict, report


def _profile_vetoes(page, owner):
    """Check that the face, body, enclosing panel and owner record agree."""
    face = page.portraits[owner - 1]
    frame, pid = face.get('frame'), face.get('id')
    if not frame or face.get('overlay'):
        yield 'unknown_or_overlay_frame'
    elif sum(row.get('id') == frame for row in page.layout.get('panels', [])) != 1:
        yield 'unknown_or_overlay_frame'
    if face.get('page') != page.reports.get('source'):
        yield 'stale_portrait'
    head = face.get('head')
    if not head or len(head) != 4 or min(head[2] - head[0], head[3] - head[1]) < 76:
        yield 'small_or_missing_head'
    if any(not 0.72 <= (face.get(key) or 0.0) <= 1.0 for key in ('face_score', 'head_score')):
        yield 'weak_portrait'
    bodies = [
        b for b in page.layout.get('bodies', []) if b.get('id') and b['id'] == face.get('body')
    ]
    if (
        len(bodies) != 1
        or bodies[0].get('faces') != [pid]
        or bodies[0].get('overlay')
        or not 0.60 <= (bodies[0].get('score') or 0.0) <= 1.0
    ):
        yield 'ambiguous_body'
    profiles = page.reports.get('owners') or {}
    rows = profiles.get('rows') or []
    if len(rows) != len(page.portraits):
        yield 'missing_owner_profile'
        return
    row = rows[owner - 1]
    if (
        row.get('index') != owner
        or row.get('portrait') != pid
        or row.get('frame') != frame
        or row.get('overlay')
        or not 0.50 <= (row.get('quality') or 0.0) <= 1.0
    ):
        yield 'weak_or_stale_owner'
    ix = row.get('figure')
    figures = profiles.get('figures') or []
    if (
        type(ix) is not int
        or not 0 <= ix < len(figures)
        or not 0.60 <= (figures[ix].get('score') or 0.0) <= 1.0
        or sum(r.get('figure') == ix for r in rows) != 1
    ):
        yield 'ambiguous_figure'
        return
    if len(bodies) == 1:
        a, b, x, y = figures[ix]['rect']
        u, v, r, s = bodies[0]['rect']
        overlap = max(0, min(x, r) - max(a, u)) * max(0, min(y, s) - max(b, v))
        union = max(1, (x - a) * (y - b) + (r - u) * (s - v) - overlap)
        if overlap / union < 0.5:
            yield 'body_figure_disagreement'


def _direct_vetoes(page, chain, a, b, portraits):
    """Require a direct face match with a gap to any competing identity."""
    if portraits is None:
        return ['missing_portrait_cost']
    ids = [row['id'] for row in page.portraits]
    if portraits.get('source') != page.reports.get('source') or portraits.get('ids') != ids:
        return ['stale_portrait_cost']
    try:
        matrix = np.asarray(portraits.get('cost'), dtype=np.float64)
    except (ValueError, TypeError):
        return ['bad_portrait_cost']
    if (
        matrix.shape != (len(ids), len(ids))
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix, matrix.T, atol=1e-5)
    ):
        return ['bad_portrait_cost']
    i, j = a - 1, b - 1
    cost = matrix[i, j]
    if cost > 0.11:
        return ['weak_direct_match']
    members = [k for k, pid in enumerate(ids) if pid in chain]
    if matrix[np.ix_(members, members)].max() > 0.20:
        return ['conflicting_chain']
    rivals = [k for k, pid in enumerate(ids) if pid not in chain]
    if rivals and matrix[np.ix_([i, j], rivals)].min() < cost + 0.026:
        return ['competing_portrait']
    return []


def pair_vetoes(page, report, group_id, owner_a, owner_b, *, portraits=None):
    """Return reasons to reject a proposed association across two frames.

    Optional portraits is a dict with source, ids in page.portraits order
    and a symmetric direct portrait cost matrix in actor_memory.cost units.
    The caller must compute it from original faces, independently of garment
    masks and colour. Missing evidence always vetoes reuse. Thresholds here
    are conservative screening heuristics, not calibrated probabilities.

    This checks a freshly returned report, never a persisted authorization.
    An empty list still requires independent checks of costume, lighting,
    a second donor, actual protected pixels and the proposed pigment.
    """
    if (
        report.get('version') != VERSION
        or not report.get('source')
        or report.get('source') != page.reports.get('source')
        or report.get('shape') != list(page.g.shape)
    ):
        return ['stale_report']
    pair = (owner_a, owner_b)
    if owner_a == owner_b or any(not 1 <= i <= len(page.portraits) for i in pair):
        return ['invalid_owner_pair']
    group = next((g for g in report['groups'] if g['id'] == group_id), None)
    if not group or any(group['owners'].count(i) != 1 for i in pair):
        return ['not_a_group_pair']
    faces = [page.portraits[i - 1] for i in pair]
    ids = [face['id'] for face in faces]
    if [group['portraits'][group['owners'].index(i)] for i in pair] != ids:
        return ['stale_owner']
    memory = (page.reports.get('trace') or {}).get('memory') or {}
    chains = memory.get('groups') or []
    active = [g for g in chains if isinstance(g, (list, tuple)) and any(pid in g for pid in ids)]
    if (
        memory.get('identity') != 'portrait-groups-1'
        or len(active) != 1
        or any(active[0].count(pid) != 1 for pid in ids)
    ):
        return ['missing_or_ambiguous_chain']
    chain = active[0]
    present = [f for f in page.portraits if f.get('id') in chain]
    vetoes = []
    if len({f['id'] for f in present}) != len(present) or any(
        _conflict(f, other) for n, f in enumerate(present) for other in present[:n]
    ):
        vetoes.append('conflicting_chain')
    if group['role'] in ('band', 'facing', 'placket', 'gap'):
        vetoes.append('unresolved_detail')
    for i in pair:
        vetoes.extend(_profile_vetoes(page, i))
        matched = [
            r
            for r in report['instances']
            if r['owner'] == i
            and r['group'] == group_id
            and r['id'] in group['instances']
            and r['role'] == group['role']
        ]
        if len(matched) != 1:
            vetoes.append('ambiguous_instance')
        elif page.strength is None or matched[0]['safe_pixels'] < max(
            79, 0.59 * matched[0]['pixels']
        ):
            vetoes.append('insufficient_support')
    vetoes.extend(_direct_vetoes(page, chain, owner_a, owner_b, portraits))
    return list(dict.fromkeys(vetoes))
