"""Short-lived evidence for repeated printed details of the same outfit.

No earlier finished page is read. Cross-page votes come exclusively from
the unmodified paint, scoped to the current portrait history and revision.
"""

from collections import defaultdict
from itertools import combinations

import numpy as np

from . import actor_memory, portrait_context, press_garment as gar
from .press_chroma import lab, norm

VERSION = 'thread-1'


def direction(value):
    vec = np.asarray(value, dtype='f')
    return vec / max(1.0, norm(vec))


def cosine(a, b):
    return float(direction(a) @ direction(b))


def observe(page, held, parts, samples, stop):
    """Describe the contrast and the neighbouring paper under the same light."""
    _, instances, safe, report = parts
    references = {v['owner']: v.get('reference') or {} for v in report['poses']}
    lights = {v['panel']: v for v in page.reports.get('light', {}).get('rows', [])}
    white_field = None
    rows = []
    for item in report['instances']:
        gar._poll(stop)
        owner, i = item['owner'], item['id']
        ref = references.get(owner, {})
        if (
            i not in samples
            or item['role'] != 'contrast'
            or item['safe_pixels'] < max(500, 0.59 * item['pixels'])
            or ref.get('tone', 0) < 230
            or not 84 <= item['tone'] <= 212
            or ref['tone'] - item['tone'] < 38
            or any(gar._profile_vetoes(page, owner))
        ):
            continue
        face = page.portraits[owner - 1]
        cue = lights.get(face['frame'], {})
        if cue.get('reason') == 'conflict' or cue.get('parent') == 'night':
            continue
        light = cue.get('light') or face.get('light') or 'unknown'
        if light not in ('daylight', 'interior', 'unknown'):
            continue
        seed = (safe == item['group']) & (instances == i) & ~held & (page.owners == owner)
        tone = item['tone']
        # An owner/role may cover several differently printed parts.
        # Derive pigment and paper from precisely the same original plate.
        if abs(samples[i]['tone'] - tone) > 5 or not 300 <= seed.sum() <= 90000:
            continue
        plate = (page.g[seed] >= tone - 5) & (page.g[seed] <= tone + 5)
        if plate.sum() < max(300, 0.44 * len(plate)):
            continue
        if white_field is None:
            white_field = gar._filtered(page, held) & (page.g > 241)
        paper = white_field & (page.owners == owner)
        if paper.sum() < 330:
            continue
        neutral = page.unaltered[paper]
        white = np.median(lab(neutral[:: max(1, len(neutral) // 16000)])[:, 1:], axis=0)
        raw = lab(page.unaltered[seed][plate])[:, 1:]
        pigment = np.median(raw, axis=0)
        if (
            not 6 <= norm(pigment) <= 43
            or norm(white) > 17
            or np.median(norm(raw - pigment)) > 10
            or cosine(pigment, samples[i]['centers'][2]) < 0.85
        ):
            continue
        rows.append(
            dict(
                source=face['page'],
                id=face['id'],
                frame=face['frame'],
                owner=owner,
                item=i,
                role=item['role'],
                light=light,
                paper=tone,
                depth=item['depth'],
                top=ref['tone'],
                ab=pigment.tolist(),
                white=white.tolist(),
                pixels=int(plate.sum()),
            )
        )
    return rows


def accepted(review):
    """A rejected judgement must not bootstrap a future page."""
    costume = review.get('costume') or {}
    fragment = costume.get('trim') or {}
    if (
        review.get('status') in ('unchanged', 'hypothesis')
        and costume.get('status') in ('no-evidence', 'unchanged', 'hypothesis')
        and fragment.get('status') in ('no-evidence', 'unchanged', 'hypothesis')
        and fragment.get('thread') == VERSION
    ):
        return fragment.get('observed', ())
    return ()


def publish(state, page, observed, revision):
    """Keep immutable records in the existing short-term job transaction."""
    if state is None or not revision or not observed:
        return state
    fresh = {row['id']: row for row in observed if row['source'] == page}
    samples = []
    for record, vec, traits in state.samples:
        row = record
        if record['page'] == page and record['offset'] == state.offset:
            row = record.copy()
            row.pop('thread', None)
            entry = fresh.get(record['id'])
            if entry and entry['frame'] == record['frame']:
                frozen = dict(entry, ab=tuple(entry['ab']), white=tuple(entry['white']))
                row['thread'] = (VERSION, revision, frozen)
        samples.append((row, vec, traits))
    return type(state)(state.offset, tuple(samples))


def history(page, state, identity):
    revision = page.reports.get('model', {}).get('revision')
    if not revision or state is None or state.offset < 3 or not identity:
        return
    records = [q[0] for q in state.samples]
    if not 3 <= len(records) <= actor_memory.GROUP_LIMIT:
        return
    ids = {q['id']: i for i, q in enumerate(records)}
    current = [q for q in records if q['offset'] == state.offset]
    local = [q['id'] for q in page.portraits]
    source = page.reports.get('source')
    if (
        len(ids) != len(records)
        or identity.get('ids') != local
        or identity.get('source') != source
        or [q['id'] for q in current] != local
        or any(
            q['page'] != source or q['frame'] != p['frame'] for q, p in zip(current, page.portraits)
        )
    ):
        return
    former = []
    for row in records:
        pack = row.get('thread')
        if not pack or pack[:2] != (VERSION, revision):
            continue
        entry = pack[2]
        if (
            entry['id'] == row['id']
            and entry['source'] == row['page'] != source
            and entry['frame'] == row['frame']
            and 0 < state.offset - row['offset'] <= 6
        ):
            former.append(entry)
    if len({v['source'] for v in former}) < 2:
        return
    vectors = [q[1] for q in state.samples]
    signals = [q[2] for q in state.samples]
    costs = actor_memory.cost(records, vectors, portrait_context.affinity([], vectors), signals)
    ix = [ids[k] for k in local]
    if not np.all(np.isfinite(costs)) or not np.allclose(
        costs[np.ix_(ix, ix)], identity['cost'], atol=1e-5
    ):
        return
    return former, ids, records, costs


def direct(a, b, chain, view):
    """A membership path is insufficient. Veto close rivals on either sheet."""
    _, ids, records, costs = view
    if a not in chain or b not in chain or a == b:
        return False
    i, j = ids[a], ids[b]
    d = costs[i, j]
    if d > 0.11:
        return False
    for s, t in ((i, j), (j, i)):
        if any(
            q['id'] not in chain and q['page'] == records[t]['page'] and costs[s, k] < d + 0.026
            for k, q in enumerate(records)
        ):
            return False
    return True


def compatible(a, b):
    return (
        a['role'] == b['role']
        and abs(a['paper'] - b['paper']) <= 9
        and abs(a['top'] - b['top']) <= 12
        and abs(a['depth'] - b['depth']) <= 0.55
        and a['light'] != 'night'
        and b['light'] != 'night'
        and cosine(a['ab'], b['ab']) > 0.55
        and max(norm(a['ab']), norm(b['ab'])) <= 2.8 * min(norm(a['ab']), norm(b['ab']))
    )


def aim(row, group, chain, view):
    """One vote per page. A peer-only observation can veto but never donate."""
    pages = defaultdict(list)
    for older in view[0]:
        if older['id'] not in chain:
            continue
        peers = [r for r in group if direct(r['id'], older['id'], chain, view)]
        if not peers:
            continue
        if not compatible(row, older):
            return
        pages[older['source']].append((older, row in peers))
    if len(pages) < 2:
        return
    anchors, white, refs = [], [], []
    for witnesses in pages.values():
        if any(cosine(u['ab'], v['ab']) < 0.88 for (u, _), (v, _) in combinations(witnesses, 2)):
            return
        donors = [q for q, trusted in witnesses if trusted]
        if donors:
            anchors.append(np.median([q['ab'] for q in donors], axis=0))
            white.append(np.median([q['white'] for q in donors], axis=0))
            refs.extend(q['id'] for q in donors)
    if len(set(refs)) < 2:
        return
    ref = np.median(anchors, axis=0)
    if any(cosine(q['ab'], ref) < 0.78 for items in pages.values() for q, _ in items):
        return
    neutral = np.median([r['white'] for r in group], axis=0)
    cast = neutral - np.median(white, axis=0) + 0.36 * (row['white'] - neutral)
    cast *= min(1.0, 8.0 / max(0.01, norm(cast)))
    goal = ref + 0.48 * cast
    if cosine(goal, row['ab']) < 0.67:
        return
    # A direct colour must be seen in more than one frame. At least one
    # participant also needs direct observations on two distinct pages.
    direct_views = {
        (q['source'], q['frame']) for items in pages.values() for q, yes in items if yes
    }
    if len(direct_views) < 2:
        return
    return dict(
        goal=goal.tolist(),
        donors=refs,
        checked=list(pages),
        cast=cast.tolist(),
        sources=sorted({key for key, _ in direct_views}),
    )


def resolve(page, state, parts, identity, observed, active, stop):
    """Only direct local cliques with complete eligible support may rotate."""
    if not active or not observed or state is None:
        return {}
    view = history(page, state, identity)
    if view is None:
        return {}
    trace = page.reports['trace']['memory']
    by_id = {q['item']: q for q in observed}
    resolved = {}
    for family in parts[-1]['groups']:
        gar._poll(stop)
        rows = [by_id[i] for i in family['instances'] if i in by_id]
        if not 2 <= len(rows) <= 10 or not any(q['owner'] in active for q in rows):
            continue
        if any(
            not compatible(a, b)
            or gar.pair_vetoes(
                page, parts[-1], family['id'], a['owner'], b['owner'], portraits=identity
            )
            for a, b in combinations(rows, 2)
        ):
            continue
        cohorts = [q for q in trace['groups'] if rows[0]['id'] in q]
        if len(cohorts) != 1 or any(pid not in view[1] for pid in cohorts[0]):
            continue
        chain = set(cohorts[0])
        ix = [view[1][k] for k in chain]
        if view[3][np.ix_(ix, ix)].max() > 0.2:
            continue
        aims = {q['owner']: aim(q, rows, chain, view) for q in rows}
        if not all(aims.values()) or not any(len(a['sources']) >= 2 for a in aims.values()):
            continue
        if all(cosine(a['goal'], b['goal']) > 0.93 for a, b in combinations(aims.values(), 2)):
            resolved.update(aims)
    return resolved
