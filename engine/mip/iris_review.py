"""One-way, optional eye-colour proposal. All evidence belongs to this run."""
from collections import defaultdict
import os

import cv2
import numpy as np
from PIL import Image

from . import iris_tint as tint, iris_projection as ip, iris_regions as regions, moss_light as ml
from .runtime import digest


def _links(rows,groups):
    links = {}
    current = {row['id'] for row in rows}
    if len(current)!=len(rows):
        raise ValueError('Повторяющийся портрет в проверке глаз')
    seen = set()
    for group in groups:
        if len(set(group))!=len(group) or seen.intersection(group):
            raise ValueError('Противоречивые связи портретов')
        seen.update(group)
        for key in current.intersection(group):
            links[key] = [k for k in group if k!=key]
    return links


def _conflicts(pairs):
    """Do not resolve competing owners by iteration order."""
    slices = [(k,e.box) for k,eyes in pairs.items() for e in eyes]
    blocked = set()
    for i,(owner,(a,b)) in enumerate(slices):
        for other,(c,d) in slices[:i]:
            if (owner!=other and max(a.start,c.start)<min(a.stop,c.stop)
                    and max(b.start,d.start)<min(b.stop,d.stop)):
                blocked.update((owner,other))
    return blocked


def _inputs(gray,draft,image,lock):
    if (gray.ndim!=2 or gray.dtype!=np.uint8 or lock.dtype!=np.bool_ or lock.shape!=gray.shape
            or image.shape!=gray.shape+(3,) or image.dtype!=np.uint8
            or draft.dtype!=np.uint8 or draft.ndim!=3 or draft.shape[-1]!=3):
        raise ValueError('Ожидаются исходник, цвет, совмещённый черновик и защита для одной страницы')
    if draft.shape!=image.shape:
        return cv2.resize(draft,gray.shape[::-1],interpolation=cv2.INTER_CUBIC)
    return draft


def apply(gray,draft,image,lock,rows,lights,groups,prior,measurements,stop=lambda:False):
    """Return a page, evidence for inspection, and *only* its pre-edit observations."""
    draft = _inputs(gray,draft,image,lock)
    links = _links(rows,groups)
    known = {row['id'] for row in rows}
    pairs = defaultdict(list)
    for site,fields in measurements:
        if stop():
            raise InterruptedError('Проверка глаз остановлена')
        if site['id'] not in known:
            raise ValueError('Глаз относится к неизвестному портрету')
        eye = tint.observe(site,fields,gray,draft,image,lock)
        if eye is not None:
            pairs[site['id']].append(eye)
    conflicts = _conflicts(pairs)
    fresh = {}
    for key,eyes in pairs.items():
        p = tint.pigment(eyes) if key not in conflicts else None
        if p is not None and p.kind!='weak':
            fresh[key] = p
    # Ignore stale evidence from a repeated scan, including any no-longer-visible eyes.
    pool = {k:v for k,v in prior.items() if k not in known}
    pool.update(fresh)
    events = []
    output = image
    for row in rows:
        if stop():
            raise InterruptedError('Проверка глаз остановлена')
        key = row['id']
        eyes = pairs.get(key,[])
        reason = 'overlap' if key in conflicts else 'incomplete'
        event = dict(id=key,eyes=len(eyes),pixels=0,reason=reason)
        events.append(event)
        if key in conflicts or not tint.pair(eyes):
            continue
        refs = [k for k in links.get(key,[]) if k in pool and pool[k].score>=.48]
        proposed = tint.propose(eyes,tint.pigment(eyes),[pool[k] for k in refs])
        if proposed is None:
            event.update(reason='preserve')
            continue
        light = lights.get(row.get('frame'))
        event.update(reason=proposed.kind,goal=proposed.goal.tolist(),light=light,
                     references=refs,used=list(proposed.apply))
        for eye,use in zip(eyes,proposed.apply):
            if not use:
                continue
            changed = tint.tint(eye,proposed.goal,light)
            mask = np.any(changed!=eye.image,axis=2)
            if not mask.any():
                continue
            if output is image:
                output = image.copy()
            area = output[eye.box]
            if not np.array_equal(area[mask],eye.image[mask]):
                raise ValueError('Конфликт масок глаз')
            area[mask] = changed[mask]
            event['pixels'] += int(mask.sum())
    if output is not image and (not np.array_equal(output[lock],image[lock])
                                or not np.array_equal(ml.luma(output),ml.luma(image))):
        raise ValueError('Нарушена защита страницы при проверке глаз')
    report = dict(version=tint.VERSION,status='hypothesis',events=events,
                  pixels=sum(t['pixels'] for t in events),observed=len(fresh))
    return output,report,fresh


def _evidence(previous,revision):
    if previous is None:
        return {}
    return {r['id']:r['iris'][1] for r,_,_ in previous.samples
            if 'iris' in r and r['iris'][0]==revision}


def _publish(state,page,fresh,revision):
    if state is None:
        return None
    samples = []
    for row,vector,traits in state.samples:
        current = row.copy()
        if row['page']==page:
            current.pop('iris',None)
            if row['id'] in fresh:
                current['iris'] = revision,fresh[row['id']]
        samples.append((current,vector,traits))
    return type(state)(state.offset,tuple(samples))


def read_maps(report,maps,page=0):
    if len(report['sites'])!=len(maps):
        raise ValueError('Не совпало число полей глаза')
    for site,scores in zip(report['sites'],maps):
        if site['page']==page:
            fields = regions.regions(site,scores)
            if fields is not None:
                yield site,fields


def refine(root,folder,gray,draft,image,lock,page,rows,lights,groups,history,state,stop,*,enabled=None):
    """Invoked with an exclusive GPU reservation. No edits to user-supplied palettes."""
    if enabled is None:
        enabled = os.getenv('MANGA_MOSS_IRIS','0')=='1'
    if enabled is not True:
        return image,dict(status='off'),state
    if not rows:
        return image,dict(status='no-portraits'),state
    revision = ip.active(root)
    if revision is None:
        return image,dict(status='no-profile'),state
    if any(row['page']!=page for row in rows):
        raise ValueError('Портреты другой страницы')
    scan = folder.parent/'scan.png'
    sample = regions.sample(root,scan,gray.shape[::-1],rows)
    if sample is None:
        return image,dict(status='too-small'),state
    with Image.open(scan) as im:
        if im.mode!='L' or not np.array_equal(gray,np.asarray(im)):
            raise ValueError('Не совпал исходник для проверки глаз')
    target = folder/'eyes'
    report,maps = regions.execute(root,target,[sample],revision,stop)
    if digest(scan)!=sample['sha256'] or ip.active(root)!=revision:
        raise ValueError('Сменились исходник или профиль глаз')
    known = _evidence(history,revision)
    out,trace,fresh = apply(gray,draft,image,lock,rows,lights,groups,known,read_maps(report,maps),stop)
    trace.update(revision=revision,geometry=digest(target/'result.json'),sites=len(maps),
                 seconds=report['seconds'],peak_mib=report['peak_mib'])
    return out,trace,_publish(state,page,fresh,revision)
