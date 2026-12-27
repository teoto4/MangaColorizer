"""An isolated visible iris may borrow from two coherent, intact eye pairs.

Only evidence produced by iris_review before its own changes, from the same
short-term chapter history, is admissible. No single eye becomes a reference.
"""

from collections import defaultdict
import numpy as np
from . import iris_tint as tint, iris_review as review, moss_light as ml


def proofs(state, revision):
    if state is None or not revision:
        return {}
    pool = review._evidence(state, revision)
    return {
        r['id']: (r['page'], pool[r['id']])
        for r, _, _ in state.samples
        if r['id'] in pool and r['offset'] < state.offset
    }


def consensus(ids, known):
    """Equal weight per source page. Duplicated appearances cannot form a quorum."""
    bypage = defaultdict(list)
    references = []
    for k in sorted(ids):
        if k not in known:
            continue
        page, pigment = known[k]
        if pigment.kind not in ('donor', 'prior') or pigment.score < 0.51:
            continue
        bypage[page].append(pigment.goal)
        references.append(dict(id=k, page=page, kind=pigment.kind, goal=pigment.goal.tolist()))
    if len(bypage) < 2:
        return
    all_goals = [v for goals in bypage.values() for v in goals]
    median = np.median(all_goals, axis=0)
    # An outfit change or split identity must not be forced into one compromise hue.
    if any(
        np.linalg.norm(x - median) > 8.5 or np.dot(tint._unit(x), tint._unit(median)) < 0.84
        for x in all_goals
    ):
        return
    goal = np.mean([np.mean(v, 0) for v in bypage.values()], axis=0)
    if np.linalg.norm(goal) < 10:
        return
    return goal, references


def eligible(eye, goal):
    """A local draft must independently support this hue and contradict the current proposal."""
    unit = tint._unit
    norm = np.linalg.norm
    x, v = eye.current.value, eye.donor.value
    site = eye.site
    if not (
        site['peak'] >= 0.54
        and eye.current.count >= 38
        and min(site['x'], site['y']) > 19
        and max(site['x'], site['y']) < 181
    ):
        return False
    if not tint.plausible(eye) or not eye.aperture.any():
        return False
    if norm(x) < 7 or norm(x - goal) < 12 or np.dot(unit(x), unit(goal)) > 0.68:
        return False
    d = norm(v)
    direction = np.dot(unit(v), unit(goal))
    if d < 3 or direction < 0.29:
        return False
    if d >= 9 and (direction < 0.42 or norm(goal - v) >= norm(x - goal) - 1.0):
        return False
    if min(tint._affinity(eye)[:2]) < 7:
        return False
    return True


def narrow(eye, proposal):
    """Do not carry a tint onto white or black flecks next to a displaced pupil."""
    # Near the rim require disagreement with the donor and a local hue matching the defect.
    a = tint._lab(eye.image)[:, :, 1:]
    b = tint._lab(eye.draft)[:, :, 1:]
    magnitude = tint._distance(a)
    match = (a @ tint._unit(eye.current.value)) / np.maximum(1.0, magnitude)
    evidence = tint._ramp(tint._distance(a - b), 3.0, 8.0)
    support = tint._ramp(eye.heat, 0.40, 0.39) * tint._ramp(eye.lid, 0.58, 0.24)
    core = tint._ramp(magnitude, 2.0, 5.0) * tint._ramp(match, -0.38, 0.68)
    strength = np.maximum(0.86 * support, core) * evidence
    strength = np.where(
        (eye.heat > 0.63) & (match > 0.24) & (magnitude >= 6), np.maximum(evidence, 0.49), strength
    )
    base = eye.image.copy()
    change = np.any(eye.image != proposal, axis=2) & (strength > 0.01)
    move = (proposal[change].astype('f') - eye.image[change]) * strength[change, None]
    if move.size:
        tint.surface_tint.transport(base, ml.luma(base), change, move)
    return base


def preserve(eye, out, goal):
    """Require a substantial improvement in the iris itself without changing highlights or strokes."""
    pick = eye.iris > 0.5
    use = np.any(out != eye.image, axis=2)
    if np.count_nonzero(pick & use) < 0.32 * eye.current.count:
        return
    measured = tint._signal(out, eye.iris, eye.aperture)
    if np.linalg.norm(measured.value - goal) > 0.61 * np.linalg.norm(eye.current.value - goal):
        return
    if not (np.array_equal(ml.luma(eye.image), ml.luma(out)) and not np.any(use & eye.lock)):
        raise ValueError('Нарушена яркость исходного глаза')
    return measured, use


def review_side(page, pairs, draft, known):
    empty = np.zeros_like(page.g, bool)
    if not known or not pairs:
        return page.candidate, empty, []
    groups = page.reports['trace'].get('memory', {}).get('groups', [])
    links = review._links(page.portraits, groups)
    lights = {v['panel']: v['light'] for v in page.reports['light']['rows']}
    draft = review._inputs(page.g, draft, page.candidate, page.lock)
    pool = defaultdict(list)
    visibility = defaultdict(list)
    for site, maps in pairs:
        visibility[site['id']].append(site)
        f = tint.regions.regions(site, maps)
        if f is None:
            continue
        eye = tint.observe(site, f, page.g, draft, page.candidate, page.lock)
        if eye is not None:
            pool[site['id']].append(eye)
    conflict = review._conflicts(pool)
    result = page.candidate
    events = []
    for row in page.portraits:
        k = row['id']
        if k in conflict or k in known or len(pool[k]) != 1 or k not in links:
            continue
        if sum(x['peak'] >= 0.35 for x in visibility[k]) != 1:
            continue
        light = lights.get(row.get('frame'))
        if light != 'interior' and light != 'daylight':
            continue
        data = consensus(links[k], known)
        if data is None:
            continue
        goal, refs = data
        eye = pool[k][0]
        if not eligible(eye, goal):
            continue
        out = narrow(eye, tint.tint(eye, goal, light))
        measured = preserve(eye, out, goal)
        if measured is None:
            continue
        after, changed = measured
        if result is page.candidate:
            result = page.candidate.copy()
        patch = result[eye.box]
        patch[changed] = out[changed]
        empty[eye.box] |= changed | (eye.iris > 0.38)
        y, x = eye.box
        events.append(
            dict(
                id=k,
                light=light,
                box=[x.start, y.start, x.stop, y.stop],
                references=refs,
                target=goal.tolist(),
                before=eye.current.value.tolist(),
                after=after.value.tolist(),
                pixels=int(changed.sum()),
            )
        )
    return result, empty, events
