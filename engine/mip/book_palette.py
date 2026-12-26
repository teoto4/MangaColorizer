"""One-way hair palette estimates using the *other* pages of a single work.

Identity comes from the source-only cast index. All votes are measured once
before making any changes. Pages, not the number of close-ups, carry weight.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from . import moss_light, surface_tint


VERSION = 'book-hair-1'
HAIR = 3


@dataclass
class Sheet:
    gray: np.ndarray
    rgb: np.ndarray
    lock: np.ndarray
    material: np.ndarray
    claims: np.ndarray
    owners: np.ndarray
    strength: np.ndarray
    rows: list


def window(row,shape):
    x,y,r,b = row['head']
    h,w = shape[:2]
    dx,dy = round((r-x)*.26),round((b-y)*.25)
    return max(0,x-dx),max(0,y-dy),min(w,r+dx),min(h,b+dy)


def support(sheet,row):
    slot = row['slot']
    x,y,r,b = window(row,sheet.gray.shape)
    mask = np.zeros_like(sheet.lock)
    mask[y:b,x:r] = True
    mask &= ~sheet.lock & (sheet.material==HAIR)
    mask &= ((sheet.owners==slot)&(sheet.strength>=153)) | (sheet.claims==slot)
    return mask


def _lab(rgb):
    return cv2.cvtColor((rgb.astype('f')/255).reshape(-1,1,3),cv2.COLOR_RGB2LAB)[:,0]


def norm(array):
    return np.linalg.norm(array,axis=-1)


def observe(sheet,row):
    data = dict(id=row['id'],page=row['page'],group=row['group'],level=row['light'])
    x,y,r,b = row['head']
    mask = support(sheet,row)[y:b,x:r]
    scan = sheet.gray[y:b,x:r]
    mask &= (scan>42)&(scan<237)
    data['n'] = int(mask.sum())
    if data['n']<=1100:
        return data
    values = _lab(sheet.rgb[y:b,x:r][mask])
    center = np.median(values,axis=0)
    data['l'],data['a'],data['b'] = [round(float(v),2) for v in center]
    data['mad'] = round(float(np.median(norm(values[:,1:]-center[1:]))),2)
    return data


def _qualifies(row):
    return (row.get('group') and row['n']>1100 and 18<row['l']<83 and row['mad']<14
            and np.isfinite([row['a'],row['b']]).all())


def _vector(row):
    return np.float32([row['a'],row['b']])


def _votes(records):
    pages = {}
    for entry in records:
        pages.setdefault(entry['page'],[]).append(_vector(entry))
    return np.float32([np.median(colors,axis=0) for colors in pages.values()])


def estimate(row,entries):
    """Estimate a modest chroma displacement, never a replacement RGB colour."""
    if not _qualifies(row) or row['l']<25 or row['level'] in (None,'unknown',''):
        return None
    other = [t for t in entries if t['group']==row['group'] and t['page']!=row['page'] and _qualifies(t)]
    all_votes = _votes(other)
    local_votes = _votes(t for t in other if t['level']==row['level'])
    if len(all_votes)<3 or not len(local_votes):
        return None
    common = np.median(all_votes,axis=0)
    spread = np.median(norm(all_votes-common))
    if spread>8 or not 8<=norm(common)<=46:
        return None
    if len(local_votes)>=2:
        active = np.median(local_votes,axis=0)
        if norm(active-common)>17:
            return None
        target = .74*active+.26*common
    else:
        if norm(local_votes[0]-common)>16:
            return None
        target = .29*local_votes[0]+.71*common
    level = np.median([t['l'] for t in other])
    factor = np.clip((row['l']+7.)/(level+7.),.68,1.08)
    target *= float(factor**.41)
    origin = _vector(row)
    distance = norm(target-origin)
    if not max(7.,spread*1.95)<=distance<=41:
        return None
    if norm(origin)>10 and np.dot(origin,target)<-.23*norm(origin)*norm(target):
        return None
    delta = (target-origin)*min(.87,13/float(distance))
    return dict(origin=origin.tolist(),target=target.tolist(),delta=delta.tolist(),
                light=row['level'],support=[t['id'] for t in other],
                pages=len(all_votes),similar_light=len(local_votes),mad=round(float(spread),2))


def _smooth(x):
    f = np.clip(x,0,1)
    return f*f*(3-2*f)


def _feather(sheet,row,x,y):
    # A hard veto at the detector rectangle leaves a box-shaped tint boundary
    # across bangs and long hair. Use a rounded core and feather the outer ROI.
    weights = np.ones(len(x),'f')
    for candidate in sheet.rows:
        i,j,u,v = candidate['face']
        h,w = v-j,u-i
        if candidate['id']==row['id']:
            j += round(.18*h)
            dx = (x-(i+u)*.5)/(w*.5)
            dy = (y-(j+v)*.5)/((v-j)*.5)
            radius = (dx**4+dy**4)**.25
            weights *= _smooth((radius-.81)/.33)
        else:
            dx = np.maximum(i-x,x-u+1)/w
            dy = np.maximum(j-y,y-v+1)/h
            distance = np.hypot(np.maximum(0,dx),np.maximum(0,dy))
            weights *= _smooth(distance/.118)
    l,t,r,b = window(row,sheet.gray.shape)
    i,j,u,v = row['head']
    for coords,lo,hi,limit,size in [(x,l,r,sheet.gray.shape[1],u-i),(y,t,b,sheet.gray.shape[0],v-j)]:
        if lo>0:
            weights *= _smooth((coords-lo)/(.102*size))
        if hi<limit:
            weights *= _smooth((hi-1-coords)/(.102*size))
    return weights


def _compatible(ab,origin):
    # A saturated highlight can be far from the median yet still on its hue ray.
    distance = norm(ab-origin)
    gate = _smooth((18-distance)/11)
    size = norm(origin)
    if size>12:
        along = (ab@origin)/float(size)
        across = np.abs(ab[:,0]*origin[1]-ab[:,1]*origin[0])/float(size)
        gate *= _smooth((18*.81-across)/7)*_smooth((along-3)/10)
        if size>16:
            gate = np.maximum(gate,_smooth((along-size*.9)/12)*_smooth((12-across)/7))
    return gate


def apply(sheet,row,plan,image,luma):
    """Write only doubly guarded hair. Never blend across conflicting owners."""
    slot = row['slot']
    mask = support(sheet,row)
    mask &= (sheet.owners==0)|(sheet.owners==slot)
    mask &= (sheet.claims==0)|(sheet.claims==slot)
    count = int(mask.sum())
    if not count:
        return dict(mask=0,changed=0)
    y,x = np.nonzero(mask)
    values = _lab(sheet.rgb[mask])
    light = values[:,0]
    gate = _compatible(values[:,1:],np.float32(plan['origin']))
    alpha = _feather(sheet,row,x,y)
    alpha *= np.clip((light-6)/17,0,1)*np.clip((94-light)/28,0,1)*gate
    edge = cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,3)[mask]
    alpha *= np.clip((edge+.4)/3.6,0,1)

    # A few isolated, plausible pixels in an adjacent sleeve are not evidence.
    a,b,c,d = row['head']
    span = 2*max(4,round(min(c-a,d-b)*.02))+1
    field = np.zeros_like(sheet.gray,'f')
    field[mask] = gate*np.clip((light-8)/19,0,1)*np.clip((96-light)/18,0,1)
    density = cv2.blur(field,(span,span))[mask]
    alpha *= _smooth((density-.24)/.28)*_smooth((light-11)/13)
    active = alpha>.005
    if not active.any():
        return dict(mask=count,changed=0)
    target = values[active].copy()
    target[:,1:] += alpha[active,None]*np.float32(plan['delta'])
    mask[mask] = active
    dest = cv2.cvtColor(target[:,None],cv2.COLOR_LAB2RGB)[:,0]*255.
    changed = surface_tint.transport(image,luma,mask,dest-sheet.rgb[mask])
    return dict(mask=count,applied=int(active.sum()),changed=changed)


def review(sheet,plans,panels,*,stop=lambda:False):
    out = sheet.rgb.copy()
    luma = moss_light.luma(sheet.rgb)
    actions = []
    for row in sheet.rows:
        if stop():
            raise InterruptedError('Сверка палитры остановлена.')
        plan = plans.get(row['id'])
        if plan:
            stats = apply(sheet,row,plan,out,luma)
            actions.append(dict(id=row['id'],head=row['head'],group=row['group'],plan=plan,**stats))
    changed = int(np.count_nonzero(np.any(out!=sheet.rgb,axis=2)))
    if (changed!=sum(s['changed'] for s in actions)
            or not np.array_equal(luma,moss_light.luma(out))
            or not np.array_equal(out[sheet.lock],sheet.rgb[sheet.lock])):
        raise ValueError('Изменились яркость, защищённые линии или владелец волос.')
    checks = moss_light.inspect(sheet.gray,sheet.rgb,out,sheet.lock,panels) if changed else []
    if any(v['passed'] is not True for v in checks):
        raise ValueError('Не пройдена проверка штрихов после сверки палитры.')
    return out,dict(actions=actions,changed=changed,protected=int(sheet.lock.sum()),
                    luma_errors=0,ink_errors=0,checks=checks)
