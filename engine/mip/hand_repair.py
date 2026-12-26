"""High precision chroma repair for small hands confused with cold objects."""
import os
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from . import hand_shapes as hs, moss_light, portrait_context as pc, surface_tint
from .runtime import digest


VERSION = 'hand-repair-1'
MAX_TRIALS = 4


def lab(image):
    return cv2.cvtColor(image.astype('f')/255,cv2.COLOR_RGB2Lab)


def evidence(base,current):
    before,now = lab(base),lab(current)
    a,b = before[:,:,1],before[:,:,2]
    warm = (a>=1.5)&(a<32)&(b>=1.5)&(b<34)
    return warm,warm&(now[:,:,2]<-1)&(b-now[:,:,2]>8)


def where(rect):
    x,y,r,b = rect
    return np.s_[y:b,x:r]


def night_map(gray,panels,lights):
    labels = {p['panel']:p['light'] for p in lights}
    night = np.zeros_like(gray,bool)
    for row in panels:
        if labels.get(row['id'])=='night':
            night[where(row['rect'])] = True
    return night


def suspect(gray,lock,base,current,old,night,item,detail=None):
    """The detector and a global skin cue must agree even before running the close-up."""
    x,y,r,b = box = item['rect']
    if item['score']<.60 or len(item['views'])<2:
        return 'weak'
    if min(r-x,b-y)<12 or max(r-x,b-y)>max(gray.shape)*.16:
        return 'scale'
    q = where(box)
    if np.any(night[q]):
        return 'night'
    valid = (gray[q]>48)&~lock[q]
    support = (old[q]==1)&valid
    if detail is not None:
        support &= detail[q]==1
    count = int(support.sum())
    record = dict(pixels=count,coverage=round(count/max(int(valid.sum()),1),5))
    item['local' if detail is not None else 'global'] = record
    if count<48 or record['coverage']<.21:
        return 'little-skin'
    _,cold = evidence(base[q],current[q])
    record['conflict'] = round(float(cold[support].mean()),5)
    need = .45 if detail is not None else .30
    return 'candidate' if record['conflict']>=need else 'tone'


def tint(gray,ref,out,mask):
    """Preserve shading and antialiased ink. No flat RGB fill and no copied contours."""
    warm,cold = evidence(ref,out)
    old = moss_light.luma(out)
    use = mask&(old>=35)&(old<=245)
    if use.sum()<32 or (warm&use).sum()<20 or (use&cold).sum()<use.sum()*.35:
        return out
    ref_chroma = ref.astype('f')-moss_light.luma(ref)[:,:,None]
    previous = out.astype('f')-old[:,:,None]
    target = np.median(ref_chroma[use&warm],axis=0)
    goal = .20*ref_chroma[use]+.80*target
    amount = np.clip((gray[use].astype('f')-30)/90,0,1)*.96
    delta = lab(ref)[:,:,2][use]-lab(out)[:,:,2][use]
    amount *= np.clip((delta-1)/6,.18,1)
    result = out.copy()
    surface_tint.transport(result,old,use,(goal-previous[use])*amount[:,None])
    return result


def confirmed(quality):
    return (quality['confidence']>=.64 and quality['inside']>=.68 and
            .29<=quality['area']<=1.12 and quality['support']>=.56)


def repair(gray,base,current,old,lock,night,hands,parser,sam,stop):
    out = current.copy()
    touched = np.zeros_like(gray,bool)
    for item in hands:
        if stop():
            raise InterruptedError('Уточнение кистей остановлено')
        box = item['rect']
        detail = hs.detail(parser,gray,box)
        reason = suspect(gray,lock,base,current,old,night,item,detail)
        if reason!='candidate':
            item['status'] = 'crop-'+reason
            continue
        if stop():
            raise InterruptedError('Уточнение кистей остановлено')
        shape,quality = hs.outline(sam,gray,box,old,detail)
        item['contour'] = quality
        if not confirmed(quality):
            item['status'] = 'outline'
            continue
        q,use = hs.surface(gray,box,old,detail,lock,shape)
        if np.any((night[q]|touched[q])&use):
            item['status'] = 'overlap'
            continue
        result = tint(gray[q],base[q],current[q],use)
        changed = np.any(result!=current[q],axis=2)
        count = int(changed.sum())
        if count:
            out[q][changed] = result[changed]
            touched[q] |= changed
            item.update(status='applied',changed=count)
        else:
            item['status'] = 'uncertain'
    return out,touched


def refine(root,folder,gray,base,result,old,lock,layout,light,stop):
    t = time.monotonic()
    record = dict(version=VERSION,status='inactive')
    if os.environ.get('MANGA_MOSS_HANDS')=='0' or not (root/'models/hands'/hs.FILE).is_file():
        return result,record
    if not light.get('rows') or not layout.get('panels'):
        return result,dict(record,status='no-evidence')
    if stop():
        raise InterruptedError('Поиск кистей остановлен')
    panels = layout['panels']
    hands = hs.survey(root,gray,panels,stop)
    night = night_map(gray,panels,light['rows'])
    record.update(detector=hs.MODEL,method=hs.VERSION,code=digest(Path(__file__)),
                  shapes=digest(Path(hs.__file__)),proposals=hands,changed=0)
    todo = []
    for item in hands:
        reason = suspect(gray,lock,base,result,old,night,item)
        if reason=='candidate':
            if len(todo)>=MAX_TRIALS:
                reason = 'budget'
            else:
                todo.append(item)
        item['status'] = reason
    record['candidates'] = len(todo)
    if not todo:
        return result,dict(record,status='no-conflict',seconds=round(time.monotonic()-t,3))
    print('MOSS+ · уточняю границы кистей',flush=True)
    (skin,encoder,decoder),record['auxiliaries'] = hs.auxiliaries(root)
    if stop():
        raise InterruptedError('Уточнение кистей остановлено')
    # CPU-only, per-page sessions. Never carry the encoder over into the next diffusion pass.
    out,touched = repair(gray,base,result,old,lock,night,todo,
                         pc.detector(skin),(pc.detector(encoder),pc.detector(decoder)),stop)
    if stop():
        raise InterruptedError('Уточнение кистей остановлено')
    record['seconds'] = round(time.monotonic()-t,3)
    if not touched.any():
        return result,dict(record,status='abstained')
    if np.any(touched&lock) or not np.array_equal(moss_light.luma(out),moss_light.luma(result)):
        raise ValueError('Изменились защищённые детали руки')
    saved = folder/'hands'
    saved.mkdir()
    prior = saved/'prior.png'
    path = saved/'changes.png'
    Image.fromarray(result).save(prior)
    Image.fromarray(np.uint8(touched)*255).save(path)
    return out,dict(record,status='applied',changed=int(touched.sum()),prior=digest(prior),mask=digest(path))
