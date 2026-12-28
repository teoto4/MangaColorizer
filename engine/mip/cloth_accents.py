"""Corroborate local accents against distinct training prints from the same style."""
import cv2
import numpy as np
from . import cloth_colour,cloth_focus
from .wardrobe import check


def describe(tokens,layer):
    small=cv2.resize(layer,tokens.shape[1::-1],interpolation=cv2.INTER_AREA)
    mean=(tokens*small[:,:,None]**1.25).sum((0,1))
    norm=float(np.linalg.norm(mean))
    return mean/norm if norm>1.e-5 else None


def examples(rgb,tokens,rows,source):
    out=[]
    lab=cloth_colour.linear_lab(rgb)
    l,a,b=cv2.split(lab)
    c=np.hypot(a,b)
    warm=(l>16)&(l<88)&(a>4)&(b>-11)&(c<49)
    for row in rows:
        layer=cloth_focus.weights(l.shape,[row])
        select=warm&(layer>.38)
        if select.sum()<90:
            continue
        vector=describe(tokens,layer)
        if vector is None:
            continue
        out.append(dict(source=source,category=row['category'],descriptor=vector.round(7).tolist(),
                        value=round(float(np.percentile(c[select],70)),3)))
    return out


def validate(samples,card):
    seen=set(card['train'])
    check(isinstance(samples,list) and len(samples)<=96*len(seen))
    for item in samples:
        v=np.asarray(item['descriptor'],'f')
        check(v.shape==(768,) and abs(float(np.linalg.norm(v))-1)<.01 and item['source'] in seen
              and item['category'] in (1,2,3) and 0<item['value']<=49)


def assign(shape,tokens,regions,samples):
    """Two independent pages must support the class. Avoid memorising a false positive by its colour."""
    results=[]
    for row in regions:
        item=row.copy()
        results.append(item)
        if row.get('skip'):
            continue
        desc=describe(tokens,cloth_focus.weights(shape,[row]))
        if desc is None:
            item['skip']='no-support'
            continue
        best={}
        for rec in samples:
            if rec['category']!=row['category']:
                continue
            score=float(np.asarray(rec['descriptor'],'f')@desc)
            page=rec['source']
            if page not in best or best[page]['score']<score:
                best[page]=dict(source=page,score=round(score,5),value=rec['value'])
        top=sorted(best.values(),key=lambda x:-x['score'])[:3]
        item['matches']=top
        if len(top)<2 or top[0]['score']<.48 or top[1]['score']<.43:
            item['skip']='weak-print-match'
            continue
        item['target']=round(float(np.median([r['value']for r in top if r['score']>=.43])),3)
    return results


def fields(shape,rows):
    layer=cloth_focus.weights(shape,rows)
    target=np.zeros(shape,'f')
    for item in rows:
        if not item.get('target'):
            continue
        strength=cloth_focus.weights(shape,[item])
        win=(strength==layer)&(layer>0)
        target[win]=np.maximum(target[win],item['target'])
    return layer,target
