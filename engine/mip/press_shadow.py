"""Recover a complementary cast in wide, contiguous skin shadows.

The scan, two label fields and two colour hypotheses must all support a region.
Lighting is not a material. Even a strong night cue alone cannot turn every
piece of coloured cloth into skin. This pass never copies a spatial texture.
"""

import cv2
import numpy as np
from . import moss_light as ml, skin_conflicts as sc, surface_warmth as sw, surface_tint

from .press_finish import text_mask

VERSION = 'press-shadow-2.9'


def _poll(stop):
    if stop():
        raise InterruptedError('Остановлена проверка полутонов')


def _ramp(v, a, b):
    t = np.clip((v - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _bias(a):
    return a[..., 0].astype('f') - a[..., 2]


def _labels(p):
    h, w = p.g.shape
    return sc._panels((h, w), p.layout['panels'], (w, h))


def _targets(p, image, field, frame, night, protected, scale, stop):
    # Connected-component seeds have a stricter material test than the shoulder
    # and shadow checks. Do not select a garment from a colour vote alone.
    g = p.g
    safe = (g > 115) & (p.mat == 1) & (p.prior == 1) & ~protected
    size = g.size
    minimum = max(2800, round(0.007 * size))
    if np.count_nonzero(safe) < minimum:
        return None, []
    blurred = sw._blur(safe.astype('f'), 3.0 * scale) > 0.57
    # Blur provides *density*, not permission to vote through a thin wall.
    # Split touches of different named actors before counting any weak pixels.
    core = blurred & ~protected & (g > 91) & ((p.mat == 1) | (p.prior == 1))
    owner = p.owners
    for axis in (0, 1):
        ids = np.swapaxes(owner, 0, axis)
        region = np.swapaxes(core, 0, axis)
        across = (ids[:-1] != ids[1:]) & (ids[:-1] != 0) & (ids[1:] != 0)
        region[:-1][across] = False
        region[1:][across] = False
    _, ids, stats, _ = cv2.connectedComponentsWithStats(core.astype('uint8'), connectivity=4)
    area = stats[:, 4]
    area[0] = 0
    out = []
    for i in np.flatnonzero(area > minimum):
        _poll(stop)
        x, y, w, h = map(int, stats[i, :4])
        box = np.s_[y : y + h, x : x + w]
        use = (ids[box] == i) & safe[box]
        count = int(use.sum())
        if count < 0.72 * minimum:
            continue
        # The same pixel cannot belong to two cells or to several profiles.
        k = frame[box][use]
        if k.min() == 0 or k.min() != k.max():
            continue
        own = p.owners[box][use]
        assigned = np.bincount(own.astype('i4'))
        assigned[0] = 0
        identity = int(np.argmax(assigned))
        if identity and (assigned.sum() - assigned[identity]) > 0.08 * count:
            continue
        use &= (p.owners[box] == 0) | (p.owners[box] == identity)
        count = int(use.sum())
        if count < 0.72 * minimum:
            continue
        evidence = field[box][use]
        first = round(float((evidence > 0.12).mean()), 4)
        second = round(float((evidence > 0.33).mean()), 4)
        if first <= 0.24 or second <= 0.045:
            continue
        alt = _bias(p.precise[box][use])
        ctx = _bias(p.context[box][use])
        warm = round(float(((alt >= 22) & (ctx >= 10)).mean()), 4)
        if warm <= 0.78:
            continue
        old = _bias(image[box][use])
        light, _, gold = cv2.split(sw._lab(image[box]))
        weak = (
            ((old < -3) | (gold[use] < -4))
            & (alt >= 29)
            & (ctx >= 19)
            & (light[use] > 15)
            & (light[use] < 91)
        )
        failures = int(weak.sum())
        if failures <= max(1200, 0.12 * count):
            continue
        anchor = round(float((evidence[weak] > 0.12).mean()), 4)
        if anchor <= 0.10 and not (
            first >= 0.45
            and second >= 0.17
            and anchor > 0.07
            and warm >= 0.96
            and failures >= 0.25 * count
        ):
            continue
        check = old < 9
        if not check.any():
            continue
        bright = round(float((g[box][use][check] >= 194).mean()), 4)
        if bright < 0.34:
            continue
        out.append(
            dict(
                id=int(i),
                rect=[x, y, x + w, y + h],
                owner=identity,
                panel=int(k[0]),
                area=count,
                weak=failures,
                bright=bright,
                support=first,
                confident=second,
                sample=anchor,
                warm=warm,
                cold=round(float(night[box][use].mean()), 4),
            )
        )
    return ids, out


def _enclosure(c, scale):
    """Check for supported surface on opposite sides, including open shadows."""
    h, w = c.shape
    width = int(np.clip(round(min(h, w) * 0.22), 64 * scale, 164 * scale))

    def rays(v):
        unit = max(2, round(10 * scale))
        q = cv2.boxFilter(v.astype('f'), -1, (unit + 1, unit + 1), borderType=cv2.BORDER_CONSTANT)
        hits = (q > 0.68).astype('uint8')
        a = cv2.dilate(
            hits,
            np.ones((1, width + 1), 'uint8'),
            anchor=(0, 0),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        b = cv2.dilate(
            hits,
            np.ones((1, width + 1), 'uint8'),
            anchor=(width, 0),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        return a + b

    lr = rays(c)
    ud = rays(c.T).T
    radius = max(4, round(width * 0.57))
    around = cv2.boxFilter(
        c.astype('f'), -1, (2 * radius + 1, 2 * radius + 1), borderType=cv2.BORDER_CONSTANT
    )
    return ((lr + ud >= 3) & (around > 0.085)) | (((lr == 2) | (ud == 2)) & (around > 0.284))


def _average(values, valid, radius):
    field = valid.astype('f')
    return sw._blur(values * field, radius) / np.maximum(0.05, sw._blur(field, radius))


def _reachable(valid, origin):
    n, regions = cv2.connectedComponents(valid.astype('uint8'), connectivity=4)
    take = np.zeros(n, bool)
    take[regions[origin]] = True
    take[0] = False
    return take[regions]


def _seams(x, k, weak=False):
    """Mark sustained steps between flat bands along one scan axis."""
    edge = np.zeros_like(x)
    if x.shape[1] <= 3 * k:
        return edge
    a = cv2.absdiff(x[:, k:], x[:, :-k])
    threshold, tolerance, run = (1, 0, 5) if weak else (7, 3, 7)
    edge[:, 2 * k : -k] = (
        (a[:, k:-k] >= threshold) & (a[:, : -2 * k] <= tolerance) & (a[:, 2 * k :] <= tolerance)
    )
    return cv2.erode(
        edge, np.ones((run, 1), 'uint8'), borderType=cv2.BORDER_CONSTANT, borderValue=0
    )


def _tiles(g, unknown):
    """Hold flat-to-flat steps meeting at a four-way junction on the scan.

    A straight rule or one corner alone does not establish a block grid.
    The wider safety margin only applies to unlabelled pixels. An explicit
    lock remains necessary for atypical grids and resampled artwork.
    """
    if min(g.shape) < 10:
        return np.zeros_like(g, bool)

    def junction(k):
        return _seams(g, k) & _seams(g.T, k).T

    hold = junction(1) | junction(3)
    if not hold.any():
        return np.zeros_like(g, bool)
    shield = cv2.dilate(hold, np.ones((37, 37), 'uint8')) != 0
    shield |= unknown & (cv2.dilate(hold, np.ones((75, 75), 'uint8')) != 0)
    return shield


def _periods(g, inside):
    h, w = g.shape

    # More than one step along at least one axis. A single corner or
    # an isolated line does not make a repeated grid.
    def profile(cols):
        sl = np.swapaxes(inside, 0, 1) if cols else inside
        z = np.swapaxes(g, 0, 1) if cols else g
        step = cv2.absdiff(z[1:], z[:-1]).astype('f')
        step = np.minimum(step, 50.0)
        step[~(sl[1:] & sl[:-1])] = 0
        return np.sum(step * step, axis=1)

    if min(h, w) < 11:
        return 0, 0
    a, b = profile(1), profile(0)
    if min(a.sum(), b.sum()) < 8:
        return 0, 0
    a /= a.sum()
    b /= b.sum()
    best = (0, 0)
    for k in range(4, min(40, min(h, w) * 2 // 3) + 1):
        m = np.bincount(np.arange(len(a)) % k, weights=a)
        n = np.bincount(np.arange(len(b)) % k, weights=b)
        if max(m.max() - a.max(), n.max() - b.max()) < 0.025:
            continue
        score = min(m.max(), n.max())
        best = max(best, (round(float(score), 3), k))
    return best


def _conflicting_grid(g, first, second, margin, frame=None, owners=None):
    """Keep regular screen patterns on weak or contradictory material labels.

    Require the same pitch on both axes with at least half the directional
    step energy in one phase. A few straight lines in hatching are insufficient.
    """
    disagreement = (first == 1) & (second == 1) & (margin < 0.0)
    if np.count_nonzero(disagreement) < 60:
        return np.zeros_like(g, bool)
    # Split *before* size and period tests. A neighbour can both create and
    # hide a weak grid if its area is counted as part of this object's area.
    if frame is None or owners is None:
        return _grid_in_region(g, disagreement, g.size)
    y, x = np.nonzero(disagreement)
    width = int(frame.max()) + 1
    key = owners[y, x].astype(np.int64) * width + frame[y, x]
    ids, sizes = np.unique(key, return_counts=True)
    hit = np.zeros_like(g, bool)
    for code in ids[sizes >= 60]:
        here = key == code
        yy, xx = y[here], x[here]
        top, left = int(yy.min()), int(xx.min())
        roi = np.s_[top : int(yy.max()) + 1, left : int(xx.max()) + 1]
        local = np.zeros_like(g[roi], bool)
        local[yy - top, xx - left] = True
        hit[roi] |= _grid_in_region(g[roi], local, g.size)
    return hit


def _grid_in_region(g, disagreement, pixels):
    n, ids, stats, _ = cv2.connectedComponentsWithStats(
        disagreement.astype('uint8'), connectivity=4
    )
    size = stats[:, 4]
    size[0] = 0
    potential = (
        (size >= 60)
        & (size < max(5000, round(0.06 * pixels)))
        & (size >= 0.25 * stats[:, 2] * stats[:, 3])
    )
    held = np.zeros(n, bool)
    for i in np.flatnonzero(potential):
        x, y, w, h = map(int, stats[i, :4])
        if min(w, h) < 11:
            continue
        region = np.s_[y : y + h, x : x + w]
        score, _ = _periods(g[region], ids[region] == i)
        held[i] = score >= 0.50
    return held[ids]


def _closed_gaps(rim, exclude):
    """A diagonal escape or a competing actor inside the ring invalidates a gap."""
    n, labels = cv2.connectedComponents((~rim).astype('uint8'), connectivity=8)
    reject = np.zeros(n, bool)
    reject[0] = True
    reject[labels[0]] = True
    reject[labels[-1]] = True
    reject[labels[:, 0]] = True
    reject[labels[:, -1]] = True
    reject[labels[exclude]] = True
    return ~reject[labels]


def _gap_evidence(mono, holes, vote, orig, candidate):
    """Reject outlined objects and holes lacking their own evidence of a cool cast."""
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    contact = holes & (cv2.dilate(vote.astype('uint8'), kernel) > 0)
    n, labels = cv2.connectedComponents(holes.astype('uint8'), connectivity=4)
    outline = cv2.morphologyEx(mono, cv2.MORPH_GRADIENT, kernel) >= 9
    total = np.bincount(labels[contact], minlength=n)
    raised = np.bincount(labels[contact & outline], minlength=n)
    active = np.bincount(labels[candidate], minlength=n) > 0
    veto = active & (total >= 24) & (raised > 0.60 * total)
    area = np.bincount(labels[holes], minlength=n)
    # A weakly stepped grid may escape the page-level contrast threshold.
    # Require flat plateaus and sustained steps on both axes. With similar
    # levels in two adjacent tiles, the steps need not cross at one pixel.
    step = cv2.morphologyEx(mono, cv2.MORPH_GRADIENT, np.ones((3, 3), 'uint8'))
    uniform = np.bincount(labels[holes & (step == 0)], minlength=n)

    def enough(steps):
        return np.bincount(labels[holes & (steps != 0)], minlength=n) >= 5

    tiled = enough(_seams(mono, 1, True)) & enough(_seams(mono.T, 1, True).T)
    veto |= active & tiled & (uniform > 0.15 * area)
    cold = np.bincount(labels[holes & (orig < -4)], minlength=n)
    deep = (total >= 12) & (cold > 0.4 * area)
    return veto[labels], deep[labels]


def _interior(trust, soft, vote, both, spread, sample, orig, color, mono, sources, exclude, scale):
    """Only raise trust inside connected, enclosed, already eligible gaps.

    The short colour average becomes unsupported in larger gaps. Use the
    existing long-range estimate, still computed from labelled votes only.
    No unlabelled pixel may become a donor or seed another component.
    """
    unknown = spread & ~vote
    gap = unknown & (trust < 1.0) & (sample > -0.22) & (orig < 22) & (color > 36)
    if not gap.any():
        return 0, 0
    donors = vote & (color > 36)
    holes = _closed_gaps(donors & both, exclude)
    gap &= holes
    if not gap.any():
        return 0, 0
    denied, cool = _gap_evidence(mono, holes & unknown, vote, orig, gap)
    skipped = int(np.count_nonzero(denied & (trust > 0)))
    trust[denied] = 0.0
    gap &= cool & ~denied
    for layer in sources:
        red, green, blue = cv2.split(layer)
        gap &= (red > green) & (green > blue)
    if not gap.any():
        return 0, skipped
    span = 2 * max(1, round(32 * scale)) + 1
    density = cv2.boxFilter(donors.astype('f'), -1, (span, span), borderType=cv2.BORDER_CONSTANT)
    floor = (
        _ramp(density[gap], 0.06, 0.18)
        * _ramp(soft[gap], 32.0, 58.0)
        * _ramp(color[gap], 36.0, 64.0)
        * _ramp(sample[gap], -0.22, -0.14)
        * _ramp(-orig[gap], -22.0, -6.0)
    )
    count = int((floor > trust[gap]).sum())
    trust[gap] = np.maximum(trust[gap], floor)
    return count, skipped


def _questionable(p, base, field, hard, frame, rows, stop):
    """Treat a very weak, isolated secondary label as unknown, never as a seed.

    The material field is inferred over a coarse grid. On an unbroken surface,
    a near tie can create tiny islands with surprisingly hard colour edges.
    A prior object, an owner, an outline, a sufficiently different colour, or
    one strong vote is a veto for the entire island. We leave both maps intact.
    """
    g = p.g
    allow = np.zeros_like(g, bool)
    candidates = (p.mat == 10) & (p.prior == 0)
    if not candidates.any():
        return allow
    both = (p.mat == 1) & (p.prior == 1)
    exclude = hard | (p.owners != 0)
    closed = _closed_gaps(both, exclude & ((g > 52) | (p.owners != 0) | (p.claims != 0)))
    trial = candidates & closed
    if not trial.any():
        return allow
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidates.astype('uint8'), connectivity=8
    )
    denied = (
        np.bincount(
            labels[candidates & (~closed | (field <= -0.12) | (field > 0.001))], minlength=n
        )
        > 0
    )
    size = stats[:, 4]
    size[0] = 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for i in np.flatnonzero(~denied & (size >= 20) & (size < 0.002 * g.size)):
        _poll(stop)
        x, y, w, h, area = map(int, stats[i])
        if max(w, h) > min(g.shape) * 0.075 or area < 0.24 * w * h:
            continue
        row = next(
            (
                r
                for r in rows
                if r['rect'][0] < x
                and r['rect'][1] < y
                and r['rect'][2] > x + w
                and r['rect'][3] > y + h
                and r['area'] > 100 * area
            ),
            None,
        )
        if row is None:
            continue
        z = np.s_[max(0, y - 4) : y + h + 4, max(0, x - 4) : x + w + 4]
        inner = labels[z] == i
        around = cv2.dilate(inner.astype('uint8'), k) > 0
        if np.any(exclude[z][around]) or np.any(frame[z][around] != row['panel']):
            continue
        if np.any((p.prior[z][around] > 1) | ~np.isin(p.mat[z][around], (0, 1, 10))):
            continue
        vals = field[z][inner]
        if np.ptp(vals) < 0.018 or np.median(vals) < -0.065:
            continue
        # Both views must agree on warm colour across the putative seam.
        origin = _bias(base[z])
        if np.mean(origin[inner] < -5) < 0.8:
            continue
        supports = True
        for src in (p.precise, p.context):
            rgb = src[z][around]
            warm = _bias(rgb)
            if (
                np.percentile(warm, 10) < 52
                or np.median(warm) < 72
                or np.mean((rgb[:, 0] > rgb[:, 1]) & (rgb[:, 1] > rgb[:, 2])) < 0.93
            ):
                supports = False
                break
        if not supports:
            continue
        gray = g[z]
        if np.min(gray[inner]) < 83:
            continue
        # Compare derivatives across the proposed boundary, not the texture inside it.
        smooth = cv2.GaussianBlur(gray, (5, 5), 0.9).astype('i2')
        jumps = []
        for axis in (0, 1):
            edge = np.diff(inner, axis=axis)
            jumps.append(np.abs(np.diff(smooth, axis=axis))[edge])
        steps = np.concatenate(jumps)
        if not steps.size or np.median(steps) > 5 or np.mean(steps >= 10) > 0.22:
            continue
        allow[z][inner] = True
        row['weak_islands'] = row.get('weak_islands', 0) + int(area)
    return allow


def _propose(p, base, y, field, frame, ids, q, guard, scale):
    l, t, r, d = q['rect']
    roi = np.s_[max(0, t - 24) : d + 24, max(0, l - 24) : r + 24]
    mono = p.g[roi]
    sample = field[roi]
    z = y[roi].astype('f')
    orig = _bias(base[roi])
    alt = _bias(p.precise[roi])
    other = _bias(p.context[roi])
    first = p.mat[roi]
    second = p.prior[roi]
    owners = p.owners[roi]
    label = ids[roi]
    allowed = (
        ~guard[roi]
        & (frame[roi] == q['panel'])
        & ((owners == 0) | (owners == q['owner']))
        & ((label == 0) | (label == q['id']))
    )
    both = (first == 1) & (second == 1)
    valid = (first == 1) | (second == 1)
    c = (label == q['id']) & allowed & both
    # A bright island cannot nominate itself or the unknown sea around it.
    allowed = _reachable(allowed & (mono > 82) & (valid | (sample > -0.29)), c)
    # A gap is eligible only inside the same panel and away from explicit clothes,
    # hair, foreground objects, speaker text and a competing actor.
    sides = _enclosure(c, scale)
    agreement = (alt > 20) & (other > 14)
    plausible = sw._blur((agreement & allowed).astype('f'), 4.0 * scale) > 0.67
    evidence = (sample > -0.18) | valid
    support = sw._blur((evidence & allowed).astype('f'), 5.0 * scale) > 0.55
    fill = sides & allowed & plausible & support & (owners == 0) & (sample > -0.29)
    envelope = sw._blur((c | fill).astype('f'), scale * 7.5)
    spread = (c | fill | ((envelope > 0.06) & (label == 0))) & allowed & (valid | fill)
    spread = _reachable(spread, c)
    if not spread.any():
        return roi, None
    broad = np.where(both | fill, _ramp(envelope, 0.04, 0.48), _ramp(envelope, 0.10, 0.65) * 0.85)
    var = sw._blur(((sample > 0.03) & spread).astype('f'), scale * 20.0)
    corroboration = np.minimum(alt, other)
    # The paper still visible next to a sleeve must not warm it up.
    vote = spread & valid
    trust = _ramp(_average(corroboration, vote, 2.0 * scale), 5.0, 32.0)
    soft = _average(np.clip(corroboration, 0.0, 89.0), vote, 13.0 * scale)
    exclude = (
        ((owners != 0) & (owners != q['owner'])) | (frame[roi] != q['panel']) | (p.claims[roi] != 0)
    )
    enclosed, skipped = _interior(
        trust,
        soft,
        vote,
        both,
        spread,
        sample,
        orig,
        corroboration,
        mono,
        (p.precise[roi], p.context[roi]),
        exclude,
        scale,
    )
    if enclosed or skipped:
        q.update(raised_trust=enclosed, outlined_veto=skipped)
    target = np.clip(soft * (0.63 if q['cold'] > 0.45 else 0.75), 23.0, 56.0)
    strength = 0.64 + 0.36 * _ramp(var, 0.0, 0.35)
    weight = (
        strength
        * broad
        * trust
        * _ramp(z, 52.0, 129.0)
        * _ramp(255.0 - z, 2.0, 35.0)
        * _ramp(mono.astype('f'), 48.0, 110.0)
    )
    maximum = np.minimum(61.0, 0.79 * np.maximum(target - orig, 0))
    dep = maximum * weight * _ramp(target - orig, 1.0, 22.0) * 1.14
    # Never paint a contradictory point merely because neighbouring skin was warm.
    valid_color = (corroboration > 4.0) & (sample > -0.42) & (orig < 40) & (orig > -78)
    # Soft exit when the semantic boundary crosses flat, unbroken paper.
    point = spread & valid_color & (z < 246.0)
    flat_hole = (~point) & (mono > 129)
    if flat_hole.any():
        distance = cv2.distanceTransform((~flat_hole).astype('uint8'), cv2.DIST_L2, 3)
        dep *= _ramp(distance, 0.0, max(7.0, scale * 8.0))
    stable = point & (dep > 1.3)
    if not stable.any():
        return roi, None
    q.update(proposal=int(stable.sum()), interior=int(np.sum(stable & fill & ~both)))
    return roi, np.where(stable, dep, 0.0).astype('f')


def _illumination(p, frame):
    panels = p.layout.get('panels', [])
    light = p.reports.get('light') or {}
    rows = light.get('rows', [])
    if not panels or not rows or light.get('status') == 'unavailable':
        return None
    keys = [q['id'] for q in panels]
    if len(keys) != len(set(keys)):
        return None
    lookup = {r['panel']: r.get('light') for r in rows}
    if len(lookup) != len(rows) or any(k not in lookup for k in keys):
        return None

    def area(r):
        x, y, t, b = r['rect']
        return (t - x) * (b - y)

    order = sorted(panels, key=area, reverse=True)
    # Match skin_conflicts._panels in overlapped and equal-area boxes.
    return np.array([False] + [lookup[r['id']] == 'night' for r in order])[frame]


def _domains(page, frame, selected, pad):
    """Yield the neighbourhood of each affected (panel, owner) separately."""
    y, x = np.nonzero(selected)
    if not y.size:
        return
    width = int(frame.max()) + 1
    key = page.owners[y, x].astype(np.int64) * width + frame[y, x]
    for code in np.unique(key):
        hit = key == code
        yy, xx = y[hit], x[hit]
        owner, panel = divmod(int(code), width)
        roi = np.s_[
            max(0, int(yy.min()) - pad) : int(yy.max()) + pad + 1,
            max(0, int(xx.min()) - pad) : int(xx.max()) + pad + 1,
        ]
        yield roi, (page.owners[roi] == owner) & (frame[roi] == panel)


def _distance(domain, seed, radius):
    """Four-neighbour distance. No jump over a thin conflicting owner."""
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    step = np.where(domain & seed, 0, radius + 1).astype('uint8')
    for _ in range(radius):
        nxt = cv2.erode(step, cross)
        extend = (nxt + 1 < step) & domain
        if not extend.any():
            break
        step[extend] = nxt[extend] + 1
    return step


def _facets(page, base, field, frame, blocked, zone, stop):
    """Keep clusters of individually unsupported cool planes out of a broad tint.

    Two hard labels may come from the same spatially smoothed field. Look
    back inside the scan outlines of the *unmodified* donor. A few negative
    pixels inside valid skin or a single crease cannot veto an entire arm.
    """
    g = page.g
    none = np.zeros_like(g, bool)
    other = page.unaltered
    if other is None or other.shape != base.shape or other.dtype != np.uint8:
        return none, []
    _poll(stop)
    cold = _bias(other)
    dark = _bias(base)
    eligible = (cold < -4) & (dark < 0) & ~blocked
    # Cut contacts before erosion. Rejecting a merged core afterwards
    # could silently remove protection from one actor when another moves.
    for axis in (0, 1):
        field_ids = np.swapaxes(page.owners, 0, axis)
        panels = np.swapaxes(frame, 0, axis)
        edge = (field_ids[1:] != field_ids[:-1]) | (panels[1:] != panels[:-1])
        part = np.swapaxes(eligible, 0, axis)
        part[1:][edge] = False
        part[:-1][edge] = False
    if np.count_nonzero(zone & eligible) < 88:
        return none, []
    span = min(g.shape)
    r = max(2, min(6, round(0.0035 * span)))
    cross = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    original = g.astype('f')
    edge = (g < 88) | ((g < 177) & (cv2.blur(original, (11, 11)) - original >= 34))
    wall = cv2.morphologyEx(edge.astype('uint8'), cv2.MORPH_CLOSE, cross, iterations=2)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    core = cv2.erode((eligible & (wall == 0)).astype('uint8'), disk)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=4)
    if n <= 2:
        return none, []
    hits = np.bincount(labels[zone], minlength=n)
    sizes = stats[:, 4]
    sizes[0] = 0
    entry = max(100, round(g.size * 0.00047))
    low = []
    for i in np.flatnonzero((sizes >= entry) & (sizes < g.size * 0.036) & (hits > sizes * 0.44)):
        _poll(stop)
        x, y, w, h, area = map(int, stats[i])
        if min(w, h) < 4 * r or area < 0.24 * w * h:
            continue
        box = np.s_[y : y + h, x : x + w]
        m = labels[box] == i
        a = field[box][m]
        observed = (a > 0.12).mean()
        if observed > 0.18 or np.median(a) > 0.046 or (cold[box][m] < -9).mean() < 0.80:
            continue
        # A patch of crosshatching must not vote against the surface below it.
        flat = (cv2.morphologyEx(g[box], cv2.MORPH_GRADIENT, cross)[m] < 8).mean()
        if flat < 0.7:
            continue
        pane = frame[box][m]
        if pane.min() != pane.max() or pane.min() <= 0:
            continue
        actors = np.unique(page.owners[box][m])
        if len(actors) != 1:
            continue
        low.append(
            dict(
                index=int(i),
                area=area,
                rect=[x, y, x + w, y + h],
                panel=int(pane[0]),
                owner=int(actors[0]),
                support=round(float(observed), 4),
            )
        )
    if len(low) < 2:
        return none, []
    # Require proximity between separate cores measured inside the same panel.
    keep = np.zeros(n, bool)
    for row in low:
        _poll(stop)
        allowed = [
            s['index']
            for s in low
            if s != row and s['panel'] == row['panel'] and s['owner'] == row['owner']
        ]
        if not allowed:
            continue
        x, y, a, b = row['rect']
        pad = r * 8
        roi = np.s_[max(0, y - pad) : b + pad, max(0, x - pad) : a + pad]
        clip = labels[roi]
        local = (page.owners[roi] == row['owner']) & (frame[roi] == row['panel'])
        distance = _distance(local, clip == row['index'], pad)
        adjacent = np.isin(clip, allowed) & (distance <= pad)
        if adjacent.any():
            keep[row['index']] = True
    if not keep.any():
        return none, []
    # Reach from the conservative interiors only into contiguous cool pixels.
    # Limit the spread along an uncertain contact even in an open drawing.
    narrow = (~blocked) & (cold < 4) & (dark < 4) & (g > 75) & (field < 0.31)
    seeds = keep[labels]
    reject = seeds.copy()
    for roi, region in _domains(page, frame, seeds, 5 * r):
        _poll(stop)
        inside = region & (narrow[roi] | seeds[roi])
        reject[roi] |= _distance(inside, seeds[roi], 5 * r) <= 5 * r
    return reject, [r for r in low if keep[r['index']]]


def tone(page, image, margin, locked, stop=lambda: False):
    """Neutralise evidence-backed colour casts. Returns a new RGB layer and audit."""
    _poll(stop)
    p = page
    report = dict(version=VERSION, status='no_evidence', changed=0, groups=[])
    g = p.g
    if (
        g.ndim != 2
        or g.dtype != np.uint8
        or not g.size
        or locked.shape != g.shape
        or locked.dtype != np.bool_
        or p.lock.dtype != np.bool_
        or any(
            x.shape != g.shape + (3,) or x.dtype != np.uint8 for x in (image, p.context, p.precise)
        )
        or any(x.shape != g.shape for x in (p.lock, p.mat, p.prior, p.claims, p.owners))
    ):
        raise ValueError('Несовместимые слои проверки полутонов')
    if margin is None or not p.layout.get('panels'):
        report['status'] = 'unavailable'
        return image.copy(), report
    # This is the difference of summed feature levels, not a probability.
    if (
        margin.shape != g.shape
        or not np.issubdtype(margin.dtype, np.floating)
        or not np.isfinite(margin).all()
    ):
        raise ValueError('Некорректная уверенность карты кожи')
    frame = _labels(p)
    night = _illumination(p, frame)
    if night is None:
        report['status'] = 'no_light'
        return image.copy(), report
    scale = float(np.clip(min(g.shape) / 1280, 0.60, 1.8))
    hard = (
        locked
        | p.lock
        | text_mask(p)
        | _tiles(g, (p.mat == 0) & (p.prior == 0))
        | _conflicting_grid(g, p.mat, p.prior, margin, frame, p.owners)
        | (g <= 52)
        | (p.claims != 0)
        | ~np.isin(p.mat, (0, 1, 10))
        | ~np.isin(p.prior, (0, 1))
        | sc._boundaries(frame)
        | (margin <= -0.42)
    )
    _poll(stop)
    guard = hard | (p.mat == 10)
    labels, rows = _targets(p, image, margin, frame, night, guard, scale, stop)
    if not rows:
        return image.copy(), report
    guard &= ~_questionable(p, image, margin, hard, frame, rows, stop)
    luminous = ml.luma(image)
    weight = np.zeros(g.shape, 'f')
    owner = np.full(g.shape, -1, 'i4')
    for row in rows:
        _poll(stop)
        roi, proposal = _propose(p, image, luminous, margin, frame, labels, row, guard, scale)
        if proposal is None:
            continue
        # The same skin region may have two nearby seeds on either side of a crease.
        # Combine proposals, rejecting conflicts between people, and transport once.
        old = owner[roi]
        mask = proposal > 0.0
        crossed = mask & (old != -1) & (old != row['owner'])
        old[mask & (old == -1)] = row['owner']
        old[crossed] = -2
        np.maximum(weight[roi], proposal, out=weight[roi])
        report['groups'].append(row)
    use = (weight > 0) & ~guard & (owner >= 0)
    out = image.copy()
    if not use.any():
        return out, report
    _poll(stop)
    veto, planes = _facets(p, image, margin, frame, guard, use, stop)
    if planes:
        report.update(facets=planes, withheld=int((use & veto).sum()))
        falloff = max(6.0, scale * 10.0)
        pad = int(np.ceil(falloff))
        for roi, region in _domains(p, frame, veto, pad):
            _poll(stop)
            taper = _distance(region, veto[roi], pad).astype('f')
            weight[roi] *= _ramp(taper, 0.0, falloff)
        use &= weight > 1.3
        if not use.any():
            return out, report
    correction = weight[use, None] * np.array([0.56, -0.058, -0.44], 'f')
    # A straight line from blue to warm can pass right through grey.
    # Preserve some chroma on that arc, while moving only in the red
    # direction supported by both independent warm readings.
    start = image[use].astype('f')
    proposed = start + correction
    cold = _ramp(-_bias(start), 2.0, 24.0)
    strong = _ramp(weight[use], 5.0, 28.0)
    amount = _ramp(np.ptp(start, 1) - np.ptp(proposed, 1), 2.0, 15.0)
    neutral = 1.0 - _ramp(np.ptp(proposed, 1), 10.0, 31.0)
    witness = np.minimum(_bias(p.context[use]), _bias(p.precise[use]))
    encourage = _ramp(witness, 12.0, 47.0) * strong * neutral
    # Bend via a rose half-tone. Retain the sign of red-blue ordering
    # and keep the original luma and cool reflected light.
    arc = np.zeros_like(g, 'f')
    arc[use] = cold * amount * encourage
    # The reflected tint of an adjacent figure cannot supply our highlight.
    sigma = 2.4 * scale
    tint = np.zeros_like(arc)
    for roi, region in _domains(p, frame, arc > 0, int(np.ceil(4 * sigma)) + 1):
        _poll(stop)
        projected = sw._blur(arc[roi] * region, sigma)
        tint[roi][region] = projected[region]
    extra = tint[use] * strong
    correction += extra[:, None] * np.array([6.3, -4.43, 6.3], 'f')
    report['cool_light'] = int((extra > 0.16).sum())
    count = surface_tint.transport(out, luminous, use, correction)
    _poll(stop)
    if not np.array_equal(ml.luma(out), luminous) or not np.array_equal(out[guard], image[guard]):
        raise ValueError('Не сохранились яркость или запрещённая область')
    report.update(status='applied' if count else 'no_evidence', changed=int(count))
    return out, report
