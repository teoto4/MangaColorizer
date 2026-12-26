"""Refresh only ambiguous scene evidence on the final panel grid.

The next scan can corroborate an otherwise dark final transition. It can
never supply an identity, material or hue. No finished image is consulted.
"""
from pathlib import Path

import numpy as np

from . import context_scene as scene
from .runtime import digest,local

VERSION = 'refined-light-1'


def follow(current, upcoming):
    """Only original pages in the same contiguous, ordered batch may look ahead."""
    if not upcoming or current.get('independent') or upcoming.get('independent'):
        return None
    if current.get('personal_guidance',True) or upcoming.get('personal_guidance',True):
        return None
    if upcoming.get('review_scene',{}).get('cut')=='cut':
        return None
    if current.get('chapter',{}).get('segment')!=upcoming.get('chapter',{}).get('segment'):
        return None
    first = Path(current['source']).resolve()
    after = Path(upcoming['source']).resolve()
    if first.parent!=after.parent or current.get('source_hash')==upcoming.get('source_hash'):
        return None
    return dict(source=str(after),sha256=upcoming['source_hash'])


def opening(gray):
    h,w = gray.shape
    return [[0,0,w,h],[0,0,w,round(.48*h)],[w//2,0,w,round(.54*h)],[0,0,w//2,round(.54*h)]]


def supported_night(probes):
    if len(probes)!=4:
        return False
    def support(q):
        n,d,r = q['scores']
        return n-d>1.15 and n>=r-1.6 and q['dark']>=.29 and q['mean']<178
    return support(probes[0]) and support(probes[1]) and any(support(q) for q in probes[2:])


def _night_candidate(value):
    n,d,r = value['scores']
    return n-d>.28 and n>=r-.7 and value['dark']>=.13 and value['mean']<197


def resolve(panels, old, scores, probes=()):
    if len(scores)!=len(panels):
        raise ValueError('Не совпадает число панелей и оценок света')
    candidates = scene.decide(scores)
    records = []
    for p,r in zip(panels,candidates):
        prior = old.get(p.get('parent'),{}).get('light','unknown')
        light = prior
        reason = 'parent'
        if prior=='unknown':
            light = r['light']
            reason = 'scan-'+r['cue']
        elif r['light'] not in (prior,'unknown') and r['cue']=='direct':
            light = 'unknown'
            reason = 'conflict'
        records.append(dict(panel=p['id'],parent=prior,raw=r,light=light,reason=reason))
    if (records and records[-1]['light']=='unknown' and records[-1]['reason']!='conflict'
            and _night_candidate(records[-1]['raw']) and supported_night(probes)):
        records[-1].update(light='night',reason='next-opening')
    # A weak interior hint is useful in a run of room panels. Do not extend
    # interior evidence through a daylight establishing shot or a night cut.
    known = [r['light'] for r in records if r['light']!='unknown']
    if len(known)>=2 and set(known)=={'interior'}:
        for record in records:
            if record['light']!='unknown' or record['reason']=='conflict':
                continue
            raw = record['raw']
            night,day,room = raw['scores']
            if room-max(night,day)>1.55 and raw['dark']<.265:
                record.update(light='interior',reason='nearby-interior')
    return records


def inspect(root, gray, layout, job, info, cache, following=None, *, stop=lambda:False):
    old = {p['id']:score for p,score in zip(job.get('color_panels',[]),info.get('light',[]))}
    panels = layout['panels']
    pending = [p for p in panels if old.get(p.get('parent'),{}).get('light','unknown')=='unknown']
    extra,stamp = [],None
    # Retain exact old results if all panels already have evidence.
    if not pending or not panels:
        rows = [dict(panel=p['id'],parent=old[p['parent']]['light'],light=old[p['parent']]['light'],
                     reason='parent') for p in panels]
    else:
        views = list(panels)
        image = gray
        last = panels[-1]
        if (following and last in pending and not job.get('independent')
                and not job.get('personal_guidance',True)):
            import paint
            path = local(root/'input',Path(following['source']))
            if path.parent!=Path(job['source']).resolve().parent or digest(path)!=following['sha256']:
                raise ValueError('Источник соседней страницы изменился')
            next_gray = paint.read(path)
            stamp = following['sha256']
            if digest(path)!=stamp:
                raise ValueError('Соседняя страница изменилась во время анализа')
            y = len(gray)
            image = np.full((y+len(next_gray),max(gray.shape[1],next_gray.shape[1])),255,'uint8')
            image[:y,:gray.shape[1]] = gray
            image[y:,:next_gray.shape[1]] = next_gray
            views += [dict(rect=[x,t+y,r,b+y]) for x,t,r,b in opening(next_gray)]
        observations = scene.cues(root,image,views,cache,stop)
        extra = observations[len(panels):]
        rows = resolve(panels,old,observations[:len(panels)],extra)
    report = dict(version=VERSION,status='hypothesis',rows=rows,next_scan=stamp,opening=extra)
    return {r['panel']:None if r['light']=='unknown' else r['light'] for r in rows},report
