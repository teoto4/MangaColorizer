"""Print palette for repeated line drawings with a shared costume.

Only a directly connected set of faces may supply the palette. Associate
an inner and outer garment by repeated seams on the monochrome page. Keep
face, hand and waist openings out of contradictory proposals. Numbers in
the role map are transient surface types, never character or model IDs.
"""

import itertools

import cv2
import numpy as np

from . import press_garment as gar
from .press_chroma import lab, norm, combine

VERSION = 'ensemble-1'
ROLE_NAMES = ('unassigned', 'outer', 'inner', 'lower', 'lining', 'hair', 'skin')


def compatible(page, owners):
    """A positive nighttime cue blocks pooling across a scene cut."""
    lighting = {
        r.get('panel'): r.get('light') for r in page.reports.get('light', {}).get('rows', ())
    }
    evidence = set()
    for i in owners:
        face = page.portraits[i - 1]
        evidence.add(lighting.get(face.get('frame')) or face.get('light'))
    return not ('night' in evidence and evidence.intersection(('interior', 'daylight')))


def repeated(p, report, identity, stop=lambda: False):
    """Only use an independently connected core. A-B-C does not imply A-C."""
    poses = {v['owner']: v for v in report['poses']}
    groups = report['groups']
    emitted = set()
    for group in groups:
        gar._poll(stop)
        if group['role'] != 'outer' or len(group['owners']) < 4:
            continue
        # The same neckline above a transverse seam in multiple poses.
        members = [
            i
            for i in group['owners']
            if i in poses
            and all(
                len(set((poses[i].get(key) or {}).get('votes', ())) & set(group['owners'])) >= 2
                for key in ('cut', 'neck')
            )
        ]
        if len(members) < 4 or len(members) > 12 or not compatible(p, members):
            continue
        links = {
            i: {
                j
                for j in members
                if i != j and not gar.pair_vetoes(p, report, group['id'], i, j, portraits=identity)
            }
            for i in members
        }
        active = {i for i in links if len(links[i]) >= 3} - emitted
        donors = {i for i in active if active - {i} <= links[i]}
        if len(active) < 4 or len(donors) < 3:
            continue
        seen = {}
        for g in groups:
            role = g['role']
            if role not in (
                'lower',
                'outer',
                'inner',
                'sleeve',
                'facing',
                'band',
                'placket',
                'gap',
            ):
                continue
            common = active.intersection(g['owners'])
            if len(common) < 3 or len(common & donors) < 3:
                continue
            # Only accept a repeated cut if at least three eligible wearers agree.
            if role in ('inner', 'lower', 'sleeve'):
                matches = [
                    i
                    for i in common & donors
                    if sum(
                        not gar.pair_vetoes(p, report, g['id'], i, j, portraits=identity)
                        for j in common & donors - {i}
                    )
                    >= 2
                ]
                if len(matches) < 3:
                    continue
            if role in seen:
                seen[role] = None
            else:
                seen[role] = g['id']
        if not all(seen.get(k) for k in ('outer', 'inner', 'lower')):
            continue
        if seen['outer'] != group['id']:
            continue
        if not seen.get('facing') and not seen.get('sleeve'):
            continue
        emitted |= active
        yield sorted(active), sorted(donors), {k: v for k, v in seen.items() if v}


def openings(p, z, t, report, family, roles):
    # Contact with the lower hem of the inner layer does not prove a
    # garment. A small isolated opening may expose the waist or the ground.
    box = np.zeros_like(z, bool)
    candidates = [
        c
        for c in report['cells']
        if c.get('owner') in family
        and c.get('group') in roles.values()
        and c.get('contact', 0.0) > 0.06
    ]
    widths = [c['w'] for c in candidates if c.get('role') == 'facing']
    if len(widths) >= 3:
        q = np.median(widths)
        for c in candidates:
            if not (c['w'] < 0.79 * q and c['scale'] < 0.63 * q**2 and c['vmin'] > 0.49):
                continue
            x, y, b, d = c['box']
            h = max(2, round(0.09 * min(b - x, d - y)))
            w = np.s_[max(0, y - h) : d + h, max(0, x - h) : b + h]
            box[w] |= t[w] == c['part']
    # A gap may be negative space, including narrow background between folds.
    # A repeated broad pleat has to agree in owner and both material maps.
    gap = roles.get('gap')
    if gap:
        accepted = np.zeros_like(box)
        matches = []
        for c in report['cells']:
            if c.get('group') != gap or c.get('owner') not in family:
                continue
            if c['h'] > 3 * c['w'] or c['both'] < 0.86 or c['own'] < 0.90 or c['blank'] > 0.12:
                continue
            matches.append(c)
        if len({c['owner'] for c in matches}) >= 3:
            for c in matches:
                x, y, b, d = c['box']
                h = 2
                w = np.s_[max(0, y - h) : d + h, max(0, x - h) : b + h]
                accepted[w] |= t[w] == c['part']
        box |= (z == gap) & ~accepted
    return box


def targets(p, z, instances, report):
    lut = np.zeros(len(report['groups']) + 1, 'u1')
    mapping = {
        'outer': 1,
        'inner': 2,
        'lower': 3,
        'gap': 3,
        'sleeve': 1,
        'facing': 4,
        'band': 1,
        'placket': 1,
    }
    sel = np.zeros(len(report['instances']) + 1, 'u1')
    for group in report['groups']:
        if group['role'] in mapping:
            lut[group['id']] = mapping[group['role']]
    for item in report['instances']:
        owner = item['owner']
        sel[item['id']] = owner
    who = sel[instances]
    names = lut[z]
    hair = (p.mat == 3) & (p.prior == 3) & (p.owners > 0)
    skin = (p.mat == 1) & (p.prior == 1) & (p.owners > 0)
    # A repeated garment seam observed in three views may be stronger
    # than two correlated material guesses from a shifted colour drawing.
    # Never extend this vote to a face, a detected hand or a true gap.
    safe = np.zeros_like(p.g, '?')
    for portrait in p.portraits:
        x, y, r, t = portrait['face']
        safe[y:t, x:r] = True
    for q in p.reports.get('hands', {}).get('proposals', ()):
        x, y, r, t = q['rect']
        safe[y:t, x:r] = True
    raw = (names > 0) & ~safe & (p.claims == 0)
    # An independent, precisely registered colour can sometimes confirm
    # which side of a seam contains visible skin or a long strand of hair.
    evidence = (p.mat == 1) & (p.prior == 1) | (p.mat == 3) & (p.prior == 3)
    confirm = raw & evidence
    # Flat pages have no tone evidence. For them use the repeated shape
    # only where it crosses a closed, matching pencil contour.
    material = np.zeros_like(p.g, bool)
    if confirm.any():
        warm = np.zeros_like(material)
        support = np.zeros_like(material)
        for source in (p.precise, p.context):
            c = lab(source[confirm])[:, 1:]
            warm[confirm] |= (c[:, 0] > 5.0) & (c[:, 1] > 7) & (c[:, 0] < 32.0)
            support[confirm] |= (c[:, 0] < -3.0) | (c[:, 1] < -3.5)
        confidence = raw & support & ~warm
        panel = (p.g >= 178) & ~p.lock
        n, labels, st, _ = cv2.connectedComponentsWithStats(panel.astype('u1'), connectivity=4)
        size = st[:, 4]
        count = np.bincount(labels[raw & panel], minlength=n)
        strong = (size > 160) & (count > 0.87 * size)
        strong[0] = False
        material = raw & ((strong[labels] & ~warm) | confidence)
        # Repeated double seams leave narrow strips whose role is ambiguous.
        # Preserve plausible skin in such a strip.
        strip = np.asarray([False] + [a['role'] in ('placket', 'gap') for a in report['groups']])
        material &= ~strip[z]
        hair &= ~material
        skin &= ~material
    names[hair] = 5
    who[hair] = p.owners[hair]
    who[skin] = p.owners[skin]
    names[skin] = 6
    # Never take colour decisions or pixels from another figure.
    valid = (who > 0) & ((p.owners == 0) | (p.owners == who)) & (~p.lock) & (p.claims == 0)
    names[~valid] = 0
    return names, who


def sharpen(p, roles, who):
    """Align the role labels to the actual print. Blank cells and previously
    claimed actors break the propagation; no target hue crosses an outline."""
    g = p.g
    scale = max(1, round(min(g.shape) * 0.00145))
    occupied = p.owners > 0
    field = (g >= 194) & (p.claims == 0) & ~p.lock
    nc, cells, s, _ = cv2.connectedComponentsWithStats(field.astype('u1'), connectivity=4)
    if nc > 80000:
        return roles, who
    size = s[:, 4]
    valid = (roles > 0) & field
    hits = np.bincount(cells[valid].astype(int) * 7 + roles[valid], minlength=nc * 7).reshape(nc, 7)
    winner = hits.argmax(1)
    votes = hits.max(1)
    runner = hits.sum(1) - votes
    clear = (votes > 0.66 * size) & (runner < 0.17 * size) & (size >= 8)
    clear[0] = False
    # Check that all assigned donors belong to one person.
    sample = valid & (roles == winner[cells])
    low = np.full(nc, 65535, np.int32)
    high = np.zeros(nc, np.int32)
    np.minimum.at(low, cells[sample], who[sample])
    np.maximum.at(high, cells[sample], who[sample])
    clear &= (high > 0) & (low == high) & (winner != 6)
    zone = roles.copy()
    identity = who.copy()
    # Strong identity support can complete an otherwise broken surface.
    eligible = clear[cells] & ((p.owners == 0) | (p.owners == high[cells]))
    refresh = eligible & (
        (roles == 0) | (((votes > 0.83 * size) & (runner < 0.075 * size))[cells] & (roles != 6))
    )
    zone[refresh] = winner[cells[refresh]]
    identity[refresh] = high[cells[refresh]]
    # Some boundaries have no samples; permit only a narrow band of
    # antialias and printed detail to borrow a neighbouring material.
    invalid = p.lock | (p.claims > 0) | (g < 33)
    rim = (~invalid) & (zone == 0)
    permit = (p.mat == 10) | (p.prior == 10) | (p.mat == 3) | (p.prior == 3)
    core = field & (zone > 0)
    natural = field & ~permit & ~occupied
    seeds = core | natural | p.lock | (p.claims > 0)
    seeds |= field & (zone == 0) & ~eligible & ~permit
    dist, t = cv2.distanceTransformWithLabels(
        np.uint8(~seeds), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    cells_to_role = np.zeros(t.max() + 1, 'u1')
    cells_to_role[t[core]] = zone[core]
    cells_to_owner = np.zeros_like(cells_to_role)
    cells_to_owner[t[core]] = identity[core]
    a = cells_to_role[t]
    owned = cells_to_owner[t]
    near = (
        rim & (dist <= scale * 2.7) & (a > 0) & (a != 6) & ((p.owners == owned) | (p.owners == 0))
    )
    near &= permit | ((g < 194) & (dist <= scale * 1.35))
    near &= ~((p.prior == 1) & (p.mat == 1))
    zone[near] = a[near]
    identity[near] = owned[near]
    return zone, identity


def measurements(p, b, roles, who):
    ink = (p.g > 193) & (b.min(2) > 55)
    arr = {}
    dist = {}
    for i in np.unique(roles):
        if i == 0:
            continue
        label = int(i)
        mark = cv2.erode(np.uint8(ink & (roles == i)), np.ones((7, 7), 'u1')) > 0
        owners = who[mark]
        keep = {int(k): owners == k for k in np.unique(owners) if (owners == k).sum() >= 48}
        if len(keep) < 3:
            continue
        data = []
        for src in [p.precise, p.context, p.unaltered, b]:
            pix = lab(src[mark])
            data.append(np.stack([np.median(pix[ok], axis=0) for ok in keep.values()]))
        dist[label] = dict(zip(keep, data[-1]))
        arr[label] = np.stack(data)
    return arr, dist


def clean(v):
    return np.round(v.astype('f8'), 2).tolist()


def proposals(measures):
    m = {k: np.median(v, axis=1)[:, 1:] for k, v in measures.items()}
    options = {}
    # Obtain a colour scale from the actual high-chroma values in the
    # drawn light rather than amplifying all channels by a fixed gain.
    pigment = np.concatenate([norm(v[2:, :, 1:]).ravel() for v in measures.values()])
    base = float(np.clip(np.percentile(pigment, 89), 13, 28))
    for k, y in m.items():
        values = measures[k][:, :, 1:]
        med = norm(y)
        mad = np.median(norm(values - y[:, None]), axis=1)
        unit = y / np.maximum(med[:, None], 0.1)
        agreement = np.mean(np.sum(values * unit[:, None], axis=-1) > 0.55 * norm(values), axis=1)
        weights = agreement * (med / np.maximum(8.0, med)) * (16.0 / (16.0 + mad))
        options[k] = [('current', y[-1], 0.46)]
        if k == 6:
            continue
        for i, name in enumerate(('precise', 'context', 'paint')):
            c = med[i]
            vote = weights[i]
            if vote < 0.34 or c < 5:
                continue
            goal = np.clip(0.70 * base + 0.85 * c, 13.0, min(33.0, max(2.5 * c, base)))
            if k == 5:
                goal = min(24.0, goal)
            mapped = unit[i] * goal
            if i < 2:
                mapped = 0.94 * mapped + 0.06 * y[2]
            vote += float((abs(norm(mapped) - base)) < 9) * 0.05
            if i == 1:
                vote += 0.11
            if i == 2:
                vote += 0.055
            options[k].append((name, mapped, vote))
    return options


def palette(measures):
    opts = proposals(measures)
    # Predict reachable perceptual distances at the lightness of each role.
    # At identical luma a pale red may resemble skin, even if its desired
    # unbounded chroma looks unusual.
    reachable = {}
    for k, choices in opts.items():
        labs = measures[k][-1]
        L = labs[:, 0]
        grey = cv2.cvtColor(
            np.column_stack([L, L * 0, L * 0]).astype('f')[None], cv2.COLOR_LAB2RGB
        )[0]
        rgb = np.clip(np.rint(grey * 255), 0, 255).astype('u1')
        reachable[k] = []
        for n, a, m in choices:
            if n == 'current':
                obs = labs[:, 1:]
            else:
                obs = lab(combine(rgb, np.repeat(a[None], len(rgb), axis=0)))[:, 1:]
            reachable[k].append(np.median(obs, 0))
    benefits = {}
    for i, j in itertools.combinations(opts, 2):
        for t, x in enumerate(reachable[i]):
            for u, y in enumerate(reachable[j]):
                sep = norm(x - y)
                cost = 0.41 * min(1.0, sep / 29.0) - 0.66 * max(0.0, 1.0 - sep / 16.0)
                benefits[(i, j, t, u)] = cost
    best = -1000
    for a in itertools.product(*(range(len(k)) for k in opts.values())):
        ix = dict(zip(opts, a))
        d = {k: opts[k][j] for k, j in ix.items()}
        sc = sum(float(v[2]) for v in d.values()) + sum(
            benefits[i, j, ix[i], ix[j]] for i, j in itertools.combinations(d, 2)
        )
        if sc > best:
            best = sc
            p = d
    return p, opts


def _render(p, b, roles, who, dist, pal, donors, stop):
    dst = b.copy()
    hold = p.lock | (p.g < 48) | (p.claims > 0)
    changes = {}
    for i, (name, ab, _) in pal.items():
        gar._poll(stop)
        if i == 6:
            continue
        use = (roles == i) & ~hold
        if not np.any(use):
            continue
        pointer = who[use]
        values = lab(b[use])
        inp = values[:, 1:]
        core = dict(dist[i])
        mean = np.median(np.stack([v for owner, v in core.items() if owner in donors]), axis=0)
        centroid = np.zeros((256, 2), 'f')
        centroid[:] = mean[1:]
        for num, tone in core.items():
            centroid[num] = tone[1:]
        # Strip part of the common colour cast. Retain the local modelling of
        # the light, plus a component of each view's change in atmosphere.
        shift = centroid[pointer]
        personal = inp - shift
        room = shift - mean[1:]
        # Attenuate cross-material spills, retain moving local chroma and lights.
        residual = personal * np.minimum(0.73, 10.5 / np.maximum(1.0, norm(personal)))[:, None]
        proposal = ab + residual + 0.17 * room
        mix = 0.99 * np.minimum(
            np.clip((p.g[use].astype('f') - 28) / 112.0, 0, 1),
            np.clip((values[:, 0] - 6.0) / 56, 0, 1),
        )
        mix *= 1.0 - 0.11 * np.clip((values[:, 0] - 87.0) / 13, 0, 1)
        suggest = combine(b[use], inp + (proposal - inp) * mix[:, None])
        dst[use] = suggest
        changes[str(i)] = dict(
            source=name,
            old=clean(mean[1:]),
            desired=clean(ab),
            local=clean(np.median(lab(suggest)[:, 1:], 0)),
            n=len(suggest),
        )
    return dst, changes


def propose(p, b, held, parts, identity, stop=lambda: False):
    z, instances, _, report = parts
    changes = []
    dst = b.copy()
    roles = np.zeros_like(p.g)
    for family, donors, selected in repeated(p, report, identity, stop):
        gar._poll(stop)
        group = np.isin(z, list(selected.values())) & np.isin(p.owners, family)
        if not group.any() or np.mean(p.g[group] > 242) < 0.79:
            continue
        risk = openings(p, z, instances, report, family, selected)
        fields = np.where(group, z, np.uint16(0))
        mask, who = targets(p, fields, instances, report)
        outside = (~np.isin(p.owners, family)) | (p.claims > 0) | p.lock
        mask[outside | risk | held] = 0
        mask, who = sharpen(p, mask, who)
        mask[outside | risk | held | (p.owners != who)] = 0
        data, obs = measurements(p, b, mask, who)
        records = {}
        for i, samples in data.items():
            choose = [owner in donors for owner in obs[i]]
            if sum(choose) >= 3:
                records[i] = samples[:, choose]
        if not {1, 2, 3, 6}.issubset(records):
            continue
        pal, _ = palette(records)
        picked = {i: x for i, x in pal.items() if x[0] != 'current'}
        if len(picked) < 2:
            continue
        # Disputed poses may receive a palette from a directly verified
        # core. They never contribute to the target of an incompatible pose.
        updated, detail = _render(p, b, mask, who, obs, picked, donors, stop)
        changed = (mask > 0) & np.any(b != updated, axis=2)
        dst[changed] = updated[changed]
        roles[mask > 0] = mask[mask > 0]
        changes.append(
            dict(
                family=family,
                donors=donors,
                groups=selected,
                materials=detail,
                openings=int(risk.sum()),
                n=int(changed.sum()),
            )
        )
    return dst, changes, roles
