"""One-way hair transfer onto a supported, partially visible head.

Four independent parser views vote on the *scan*. Growth is restricted to
connected, tonally similar strands within the same panel and figure. A
fragment can receive colour but is never a reference for another view.
"""
import cv2
import numpy as np

import semantic
from . import moss_light as ml, portrait_context as pc, surface_tint as st

VERSION = 'partial-hair-1'


def crop_box(head,shape):
    x,y,r,b = head
    w,h = round((r-x)*.66),round((b-y)*.66)
    return [max(0,x-w),max(0,y-h),min(shape[1],r+w),min(shape[0],b+h)]


def parse(gray, head, net, stop=lambda:False):
    rect = crop_box(head,gray.shape)
    tile = semantic.crop(gray,rect)
    masks = []
    for turn in (0,1,2,3):
        if stop():
            raise InterruptedError('Разбор наклонённой головы остановлен')
        parts = semantic.segment(net,np.ascontiguousarray(np.rot90(tile,turn)))
        parts[parts==2] = 1
        view = np.rot90(parts,-turn)
        if view.shape!=tile.shape:
            raise ValueError('Границы фрагмента не совпадают после поворота')
        masks.append(view.copy())
    return rect,np.stack(masks)


def _attach(dest, seed, minimum):
    n,ids,stats,_ = cv2.connectedComponentsWithStats(dest.astype('uint8'),connectivity=8)
    keep = (np.bincount(ids[seed],minlength=n)>minimum)&(stats[:,4]>=350)
    keep[0] = False
    return keep[ids]


def strands(gray, draft, prior, head, rect, masks):
    """Expand only connected core strands that agree in tone on both inputs."""
    x,y,r,b = head
    count = np.zeros_like(gray,'uint8')
    skin = np.zeros_like(gray,bool)
    if masks.shape!=(4,rect[3]-rect[1],rect[2]-rect[0]):
        raise ValueError('Неверные голосования для фрагмента')
    semantic.crop(count,rect)[:] = np.sum(masks==3,axis=0)
    semantic.crop(skin,rect)[:] = np.sum(masks==1,axis=0)>1
    core = np.zeros_like(skin)
    core[y:b,x:r] = True
    voted = (count>=2) & ~skin
    if np.count_nonzero(voted&core)<.08*core.sum():
        return np.zeros_like(core)
    minimum = min(800,.04*core.sum())
    main = _attach(voted,core,minimum)
    valid = main & (gray>50) & (gray<243)
    if np.count_nonzero(valid)<180:
        return np.zeros_like(core)
    span = max(r-x,b-y)
    h,w = gray.shape
    # Limit memory to a neighbourhood that includes the core and its probes.
    limit = [max(0,x-round(.61*span)),max(0,y-round(.18*span)),
             min(w,r+round(.61*span)),min(h,b+round(1.05*span))]
    donor = ml.luma(draft)
    features = np.concatenate([(draft-donor[:,:,None])*.82,donor[:,:,None]*.32],axis=2)
    features = cv2.resize(cv2.GaussianBlur(features,(0,0),3.7),(w,h))
    code = np.concatenate([features,cv2.blur(gray.astype('f'),(7,7))[:,:,None]*.65],axis=2)
    seeds = code[valid]
    levels = np.quantile(seeds[:,3],[.08,.22,.47,.77,.94])
    centres = []
    for level in levels:
        support = seeds[np.abs(seeds[:,3]-level)<2.1]
        if len(support):
            centres.append(np.median(support,axis=0))
    if not centres:
        return main & ((prior==0)|(prior==3))
    shape = semantic.crop(code,limit)
    best = np.full(shape.shape[:2],np.inf,'f')
    for centre in centres:
        np.minimum(best,np.linalg.norm(shape-centre,axis=2),out=best)
    g = semantic.crop(gray,limit)
    p = semantic.crop(prior,limit)
    agree = (best<14)&(semantic.crop(count,limit)>0)
    agree |= (best<12.5)&(p==0)&(g<223)&(g>33)
    gap = cv2.morphologyEx(agree.astype('uint8'),cv2.MORPH_CLOSE,np.ones((9,9),'uint8'))>0
    agree |= gap&(best<21)&(g<220)&(p==0)
    known = (prior==0)|(prior==3)
    shell = np.zeros_like(known)
    semantic.crop(shell,limit)[:] = agree
    attached = _attach((shell&~skin&known)|main,main,minimum)
    return (attached | main) & known


def supported(mask, head, rect, masks):
    """Minority extensions need a neighbourhood, not just a thin path to hair."""
    x,y,r,b = head
    side = 2*max(4,round(.03*max(r-x,b-y)))+1
    core = np.zeros_like(mask)
    semantic.crop(core,rect)[:] = np.sum(masks==3,axis=0)>=2
    coverage = cv2.boxFilter(mask.astype('f'),-1,(side,side),borderType=cv2.BORDER_REPLICATE)
    return mask & (core | (coverage>=.45))


def shading(gray, draft, image, luminance, mask, lock, shield, goal, origin,
            span, stop=lambda:False):
    """Do not add the same warm pigment to a strand that is already warm."""
    sel = mask & ~lock & (gray>41) & (luminance>33) & (luminance<248) & (shield<.3)
    if not sel.any():
        return 0
    r = max(3,round(span*.029))
    def field(a):
        return cv2.boxFilter(a,-1,(2*r+1,2*r+1))[sel]
    weight = sel.astype('f')
    color = image.astype('f')-luminance[:,:,None]
    local = field(weight[:,:,None]*color)/field(weight).clip(.01)[:,None]
    shift = goal-local
    shift[(shift@(goal-origin))<0] = 0.
    distance = np.linalg.norm(shift,axis=1)
    shift *= np.minimum(1.,32./np.maximum(1.,distance))[:,None]
    rejection = st.veto(gray,draft,mask,span,stop)[sel]
    feather = cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,3)[sel]
    y = luminance[sel]
    ramp = st._ramp
    taper = ramp(feather,.25,max(2,round(min(gray.shape)*.003)))*ramp(y,30,42)*ramp(252-y,0,46)
    taper *= (1.-ramp(np.linalg.norm(color[sel]-origin,axis=1),30,27))*(1.-rejection)
    return st.transport(image,luminance,sel,(.84*taper[:,None])*shift)


def sources(row, memory, routes):
    light = routes.get(row.get('frame'))
    if light in (None,'unknown') or len(row['id_candidates'])<3:
        return []
    support = {(p['id'],p['page']) for p in row['id_candidates']}
    return [r for r,_,_ in memory.samples if (r['id'],r['page']) in support and
            r.get('light')==light and r.get('pixels',0)>=1050 and
            r.get('pigment') and r.get('scatter',99.)<=20]


def propose(gray, draft, image, mask, lock, shield, row, refs, stop=lambda:False):
    active = mask&(gray>=52)&(gray<248)&~lock
    if active.sum()<390:
        return dict(changed=0,reason='missing-material')
    tone = float(np.median(gray[active]))
    usable = [p for p in refs if abs(tone-p['tone'])<45]
    if len(usable)<2:
        return dict(changed=0,reason='incompatible-tone')
    pigments = np.array([p['pigment'] for p in usable],'f')
    goal = np.median(pigments,axis=0)
    if np.median(np.linalg.norm(pigments-goal,axis=1))>=22:
        return dict(changed=0,reason='conflicting-references')
    y = ml.luma(image)
    observation = st.observe(gray,image,y,{'hair':mask},np.zeros_like(gray),lock)
    if 'hair' not in observation:
        return dict(changed=0,reason='heterogeneous')
    origin = np.array(observation['hair']['tint'],'f')
    if not 5<=np.linalg.norm(goal-origin)<=54:
        return dict(changed=0,reason='outside-range')
    x,t,r,b = row['head']
    changed = shading(gray,draft,image,y,mask,lock,shield,goal,origin,max(r-x,b-t),stop)
    return dict(changed=changed,origin=origin.tolist(),target=goal.tolist(),
                refs=[dict(id=r['id'],page=r['page']) for r in usable])


def protect(mask, row, layout, known, lock):
    """Stay in this frame. Exclude overlapping heads and nested panels."""
    bounds = next((p['rect'] for p in layout['panels'] if p['id']==row.get('frame')),None)
    result = np.zeros_like(lock)
    if bounds is None:
        return result
    semantic.crop(result,bounds)[:] = True
    for p in layout['panels']:
        if p['id']!=row['frame']:
            semantic.crop(result,p['rect'])[:] = False
    for p in layout.get('texts',[]):
        semantic.crop(result,p['rect'])[:] = False
    for p in known:
        if p['id']!=row['id']:
            semantic.crop(result,p['head'])[:] = False
    return result & mask & ~lock


def refine(gray, draft, source, prior, lock, portraits, owners, claims, fragments, memory,
           layout, routes, *, stop=lambda:False, parser=None):
    updates = []
    image = source.copy()
    extra = np.zeros_like(gray,'uint8')
    shield,net = None,None
    for i,row in enumerate(fragments,1):
        if stop():
            raise InterruptedError('Проверка фрагментов остановлена')
        refs = sources(row,memory,routes)
        if len(refs)<2:
            continue
        if parser is None:
            if net is None:
                net = semantic.session('skin',False)
            rect,masks = parse(gray,row['head'],net,stop)
        else:
            rect,masks = parser(row)
        hair = strands(gray,draft,prior,row['head'],rect,masks)
        hair = protect(hair,row,layout,portraits+fragments,lock)
        hair &= (owners==0)&(claims==0)&(extra==0)
        hair = supported(hair,row['head'],rect,masks)
        if shield is None:
            shield = pc.features(gray.shape,portraits)
        event = propose(gray,draft,image,hair,lock,shield,row,refs,stop)
        if event['changed']:
            extra[hair] = i
        updates.append(dict(id=row['id'],index=i,area=int(hair.sum()),**event))
    if not np.array_equal(ml.luma(image),ml.luma(source)) or not np.array_equal(image[lock],source[lock]):
        raise ValueError('Изменились яркость или защищённые линии')
    return image,extra,dict(version=VERSION,status='hypothesis',events=updates)
