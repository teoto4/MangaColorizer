"""Cross-frame colour for the same garment on the same actor.

Each mask has a registered scan owner and a veto from the independent face,
body, lighting and ink checks. A bright colour is an estimate, never a new
identity or a persistent palette. The garment and skin passes are isolated.
"""

import cv2
import numpy as np

from . import (
    moss_light as ml,
    press_garment as gar,
    press_ensemble,
    press_edges as pe,
    press_light as pl,
)
from .press_chroma import lab, norm, combine, protect_edges

VERSION = 'costume-2'


def vector(x):
    return x / max(1.0, norm(x))


def cos(x, y):
    return float(np.dot(vector(x), vector(y)))


def two(v):
    return np.round(v.astype('f8'), 2).tolist()


def samples(p, im, instances, safe, report, held, stop):
    rows = {}
    for row in report['instances']:
        gar._poll(stop)
        i = row['id']
        role = row['role']
        if role not in ('contrast', 'outer', 'lower', 'accent'):
            continue
        if row['safe_pixels'] < 82:
            continue
        band = (instances == i) & (safe > 0) & (p.owners == row['owner']) & ~held
        good = band & (p.g > 83)
        core = cv2.erode(np.uint8(good), np.ones((3, 3), 'u1')) > 0
        if core.sum() < 69:
            continue
        tone = np.median(p.g[core])
        spread = np.median(np.abs(p.g[core] - tone))
        fit = core & (np.abs(p.g - tone) <= max(15.0, min(40.0, spread * 2.7)))
        if fit.sum() < max(59.0, 0.43 * core.sum()):
            continue
        centers = []
        ranges = []
        for layer in (p.precise, p.context, p.unaltered, im):
            ab = lab(layer[fit])[:, 1:]
            mu = np.median(ab, 0)
            centers.append(mu)
            ranges.append(float(np.median(norm(ab - mu))))
        q, r, m, u = centers
        if norm(u) > 46 or norm(m) > 62:
            continue
        if max(ranges[2:]) > 12:
            continue
        if role == 'outer' and tone > 232 and norm(q) < 6.0 and norm(r) < 6.0:
            continue
        if (
            role in ('outer', 'contrast')
            and tone > 195
            and ((m[0] > 2 and m[1] > 2) or norm(u) < 6.0)
        ):
            continue
        rows[i] = dict(
            role=role,
            g=row['group'],
            i=i,
            n=int(fit.sum()),
            tone=tone,
            centers=np.stack(centers),
            spreads=ranges,
            owner=row['owner'],
        )
    return rows


def coherent(r, peers):
    """Correct a whole supported group or abstain on a disputed view.

    Use the original estimates to check colour strength. Their different
    illuminants must not rotate just one view toward a local cast. A
    coherent MOSS hue in the garment midtones is the directional witness.
    """
    group = sorted([r, *peers], key=lambda q: q['owner'])
    _, ctx, paint, current = np.stack([q['centers'] for q in group], axis=1)
    unit = vector(np.median(np.array([paint, current]), axis=(0, 1)))
    if np.min(norm(paint)) < 6 or np.min(norm(current)) < 6:
        return
    if (
        np.min((paint @ unit) / norm(paint)) < 0.91
        or np.min((current @ unit) / norm(current)) < 0.91
    ):
        return
    if min(q['tone'] for q in group) < 74 or max(q['tone'] for q in group) > 229:
        return
    if np.ptp([q['tone'] for q in group]) >= 22:
        return
    # More than half the poses must have an aligned witness. Do not
    # let a strongly disagreeing view veto its own correction only.
    strength = ctx @ unit
    agree = (strength > 0.72 * norm(ctx)) & (strength > 11.0)
    if np.count_nonzero(agree) <= len(group) / 2 or np.any(strength < 3.0):
        return
    level = np.median(norm(current))
    boost = np.median(strength[agree]) - level
    if boost <= 4.5:
        return
    amount = min(0.41 * boost, 0.50 * level, 8.0)
    central = unit * (level + amount)
    before = np.median(current, 0)
    # Retain part of the predicted illumination variation. If it would
    # desaturate a well coloured view, do not claim a match for the rest.
    targets = central + 0.28 * (current - before)
    if np.any(norm(targets) < norm(current) - 0.75) or np.any(norm(targets - current) > 12.0):
        return
    index = next(i for i, s in enumerate(group) if s['owner'] == r['owner'])
    return 'joint', targets[index] - current[index]


def direct_clique(p, report, g, peers, identity):
    """No information about one member reaches a rival through a chain."""
    if len(peers) < 2 or len(peers) > 11:
        return False
    for i, b in enumerate(peers):
        for other in peers[:i]:
            if (
                abs(b['tone'] - other['tone']) >= 22
                or cos(b['centers'][2], other['centers'][2]) < 0.57
            ):
                return False
            if gar.pair_vetoes(p, report, g, b['owner'], other['owner'], portraits=identity):
                return False
    return True


def aimed(r, peers):
    q, c, m, u = r['centers']
    basis = [r] + peers
    if len(peers) < 1:
        return
    table = np.stack([x['centers'] for x in basis])
    q0, c0, m0, u0 = np.median(table, 0)
    # A registered base colour can be valid even when it disappeared in the
    # art pass. Require repeated evidence in both earlier views of each garment.
    if (
        r['role'] == 'outer'
        and 86.0 <= r['tone'] <= 212.0
        and len(peers) >= 1
        and norm(m) < 11
        and norm(u) < 11.5
        and norm(c) >= 20
        and norm(q) >= 12
        and cos(m, u) > 0.53
        and cos(c, q) > 0.87
        and cos(c, u) > 0.2
    ):
        matches = []
        for peer in peers:
            a, b, x, y = peer['centers']
            if (
                norm(b) >= 20
                and norm(a) >= 12
                and cos(a, b) > 0.87
                and cos(c, b) > 0.91
                and norm(x) < 11.0
                and norm(y) < 11.5
                and cos(b, y) > 0.2
                and max(peer['spreads'][1], r['spreads'][1]) < 12.5
            ):
                matches.append(peer)
        if matches:
            chosen = [r] + matches
            target = np.median(
                [0.33 * q['centers'][0] + 0.67 * q['centers'][1] for q in chosen], axis=0
            )
            if norm(target) > 2.35 * max(norm(u), norm(m)):
                shift = (0.74 * target + 0.26 * m) - u
                return 'registered', shift * min(0.87, 20.0 / max(1.0, norm(shift)))
    # Require agreement within a material independently in aligned paint and finish.
    if norm(m0) < 6 or norm(u0) < 4 or min(cos(m0, m), cos(m0, u)) < 0.70:
        return
    goal = m0
    kind = 'retrieve'
    if (
        r['tone'] < 230
        and min(norm(c), norm(c0)) >= 11
        and cos(c0, m0) > 0.69
        and cos(m, c) > 0.64
        and cos(c0, c) > 0.68
        and cos(q0, c0) > 0.30
    ):
        if norm(c0) <= norm(u) + 2 and norm(m0) <= norm(u) + 3:
            return
        goal = 0.48 * c0 + 0.32 * m0 + 0.20 * u0
        kind = 'support'
    if norm(goal) < norm(u) + 2.5 or norm(goal) < 10.0:
        return
    if kind == 'retrieve' and (norm(m) < norm(u) + 4.0 or cos(m, m0) < 0.89):
        return
    if r['role'] == 'accent' and norm(m0) > 20 and cos(m, m0) > 0.94:
        goal = 0.66 * m0 + 0.34 * m
    if cos(goal, u) < 0.81:
        return
    change = goal - u
    return kind, change * min(0.91, 13.0 / max(0.1, norm(change)))


def extend_region(p, initial, free, c, owner):
    # Require agreement of registered fabric and silhouette across internal
    # printed folds. Freeze hands and objects with competing material evidence.
    valid = (
        free
        & (p.owners == owner)
        & (p.mat == 10)
        & (p.prior == 10)
        & (p.g > 42)
        & (p.strength >= 153)
        & (p.claims == 0)
    )
    head = p.portraits[owner - 1]['head']
    radius = int(np.clip(0.34 * min(head[2] - head[0], head[3] - head[1]), 18, 102))
    near = cv2.distanceTransform(np.uint8(~initial), cv2.DIST_L2, 3) < radius
    possible = near & valid
    if not np.any(possible & ~initial):
        return initial
    context = lab(p.context[possible])[:, 1:]
    precise = lab(p.precise[possible])[:, 1:]
    target = vector(c[1])
    a = context @ target
    b = precise @ target
    same = (a >= 8.0) & (b >= 3.0) & (a > 0.66 * norm(context)) & (b > 0.46 * norm(precise))
    bright = (norm(context) < 14.0) & (norm(precise) < 12.0) & (a >= 0) & (b > -3.0)
    field = initial.copy()
    field[possible] |= same | bright
    n, cc = cv2.connectedComponents(np.uint8(field), connectivity=4)
    # Disconnected flecks beyond a very narrow ink stroke need a strong
    # match in both earlier views. Do not copy their chroma to neighbours.
    okay = (np.bincount(cc[initial], minlength=n) > 0)[cc]
    backup = np.zeros_like(initial)
    backup[possible] = same & (a > 13.0) & (b > 8.0)
    bridge = cv2.dilate(np.uint8(okay), np.ones((9, 9), 'u1')) > 0
    approved = backup & bridge
    n, cl = cv2.connectedComponents(np.uint8(backup), connectivity=4)
    return okay | (np.bincount(cl[approved], minlength=n) >= 5)[cl]


def ordinary(p, im, held, parts, identity, stop, *, rows=None):
    z, instances, safe, report = parts
    if rows is None:
        rows = samples(p, im, instances, safe, report, held, stop)
    out = im.copy()
    logs = []
    for i, r in rows.items():
        gar._poll(stop)
        g = r['g']
        c = r['centers']
        owner = r['owner']
        use = []
        for j, b in rows.items():
            if j == i or b['g'] != g or abs(b['tone'] - r['tone']) >= 22:
                continue
            if cos(b['centers'][2], c[2]) < 0.57:
                continue
            if not press_ensemble.compatible(p, [owner, b['owner']]):
                continue
            if gar.pair_vetoes(p, report, g, owner, b['owner'], portraits=identity):
                continue
            use.append(b)
        aligned = (
            r['role'] in ('outer', 'contrast')
            and len(use) >= 2
            and len(use) + 1 == sum(v['g'] == g for v in rows.values())
            and direct_clique(p, report, g, use, identity)
        )
        if aligned:
            result = coherent(r, use)
            if result is None and r['role'] == 'outer':
                # A neutral art pass has no usable hue. Keep the two-view
                # registration path only if every member requests it.
                chain = [r, *use]
                votes = [
                    aimed(row, [q for q in chain if q is not row]) for row in chain
                ]
                if all(v and v[0] == 'registered' for v in votes):
                    result = votes[0]
        else:
            result = aimed(r, use)
        if result is None:
            continue
        kind, amount = result
        region = ~held & (safe == g) & (instances == i) & (p.g > 65) & (p.owners == owner)
        if kind == 'registered':
            region = extend_region(p, region, ~held & ((z == g) | (z == 0)), c, owner)
        if not region.any():
            continue
        ab = lab(im[region])
        raw = lab(p.unaltered[region])
        ref = c[3]
        # Disallow a dark crease from absorbing a bright field and keep real signals.
        soft = pl.ramp((ab[:, 1:] * vector(ref)).sum(1), -2.0, 5.0)
        soft *= pl.ramp((raw[:, 1:] * vector(c[2])).sum(1), 0.0, 7.0)
        soft *= 1.0 - pl.ramp(norm(ab[:, 1:] - ref), 10.0, 25.0)
        soft *= pl.ramp(ab[:, 0], 11.0, 38.0)
        target = ab[:, 1:] + amount
        if kind == 'registered':
            evidence = lab(p.context[region])[:, 1:]
            prec = lab(p.precise[region])[:, 1:]
            direction = vector(c[1])
            match = evidence @ direction
            past = prec @ direction
            ok = pl.ramp(match, -1.0, 13.0) * pl.ramp(past, -6.0, 8.0)
            ok *= 1.0 - pl.ramp(norm(evidence - match[:, None] * direction), 16.0, 35.0)
            ok *= pl.ramp(ab[:, 0], 13.0, 46.0)
            signal = np.zeros_like(p.g, 'f')
            signal[region] = ok
            local = cv2.GaussianBlur(signal, (13, 13), 2.4)
            support = cv2.GaussianBlur(np.float32(region), (13, 13), 2.4)
            soft = np.minimum(
                0.62 * ok + 0.38 * (local[region] / np.maximum(0.05, support[region])),
                pl.ramp(match, -6.0, 5.0),
            )
            # A clip-white highlight inside a coloured surface is still light.
            bright = pl.ramp(ab[:, 0], 65.0, 87.0) * (1.0 - pl.ramp(norm(evidence), 8.0, 16.0))
            bright *= pl.ramp(past, -7.0, 1.0) * pl.ramp(match, -5.0, 1.0)
            soft = np.maximum(soft, bright * 0.65)
            # Neutralize the extraneous warm cast only with local evidence.
            stray = ab[:, 1:] - ref
            excess = stray * np.maximum(0.0, 1.0 - 8.0 / np.maximum(1.0, norm(stray)))[:, None]
            confirmed = pl.ramp(past, 5.0, 14.0) * pl.ramp(match, 11.0, 23.0)
            target -= excess * confirmed[:, None]
        if not np.any(soft > 0.4):
            continue
        eligible = soft > 0.01
        if not eligible.any():
            continue
        # The existing RGB is an exact fixed point when support is zero.
        old = im[region]
        aim = combine(old[eligible], target[eligible])
        before = old[eligible].astype('f')
        mix = before + (aim - before) * soft[eligible, None]
        old[eligible] = pe.exact(
            np.rint(mix).astype('u1')[None], ml.luma(before.astype('u1')[None])
        )[0]
        out[region] = old
        logs.append(
            dict(
                role=r['role'],
                owner=owner,
                n=int(region.sum()),
                who=[j['owner'] for j in use],
                kind=kind,
                tone=int(r['tone']),
                ab=two(ref),
                amount=two(amount),
            )
        )
    return out, logs


def apply(page, image, sealed, base, draft, stop=lambda: False, *, state=None):
    """Reuse only strong relationships, never the RGB of an edited output."""
    gar._poll(stop)
    trace = page.reports.get('trace') or {}
    identity = trace.get('portrait_cost')
    report = dict(version=VERSION, status='no-evidence', changed=0)
    if (
        draft is None
        or page.unaltered is None
        or page.strength is None
        or not 2 <= len(page.portraits) <= 32
        or not identity
    ):
        return image, report
    if not any(len(g) > 1 for g in (trace.get('memory') or {}).get('groups', ())):
        return image, report
    aligned = (
        draft
        if draft.shape == image.shape
        else cv2.resize(draft, page.g.shape[::-1], interpolation=cv2.INTER_CUBIC)
    )
    held = sealed | page.lock | (page.claims != 0) | (page.g <= 32)
    parts = gar.maps(page, aligned, stop=stop)
    del aligned
    info = parts[-1]
    report['groups'] = len(info['groups'])
    if not any(len(g['owners']) > 1 for g in info['groups']):
        return image, report
    trial, ensembles, roles = press_ensemble.propose(page, image, held, parts, identity, stop)
    reserved = held | (roles != 0)
    for proposal in ensembles:
        reserved |= np.isin(page.owners, proposal['family'])
    rows = samples(page, image, parts[1], parts[2], info, reserved, stop)
    out, changes = ordinary(page, image, reserved, parts, identity, stop, rows=rows)
    report.update(ensembles=ensembles, transfers=changes)
    if changes or ensembles:
        layered = roles != 0
        out[layered] = trial[layered]
        report['proposed'] = int(np.any(out != image, axis=2).sum())
        out = protect_edges(page, image, out, base, stop)
    else:
        out = image
    if any(v['role'] == 'contrast' for v in rows.values()):
        from . import press_pigment, press_trim

        try:
            candidate, trim = press_trim.apply(
                page, out, reserved, parts, rows, state, identity, changes, base, stop, earlier=image
            )
            if candidate is not out and (
                not np.array_equal(ml.luma(candidate), ml.luma(out))
                or press_pigment._seams(page.g, image, candidate).any()
                or press_pigment._seams(page.g, base, candidate).any()
            ):
                raise ValueError('Изменились яркость или швы проверенной версии')
            report['trim'] = trim
            out = candidate
        except InterruptedError:
            raise
        except Exception as exc:
            report['trim'] = dict(status='declined', reason=str(exc) or type(exc).__name__, changed=0)
    if out is image:
        return image, report
    diff = np.any(out != image, axis=2)
    if (diff & held).any() or (diff & (page.owners == 0)).any():
        raise ValueError('Перенос цвета за пределы фигуры')
    report.update(changed=int(diff.sum()), status='hypothesis' if diff.any() else 'unchanged')
    return out, report
