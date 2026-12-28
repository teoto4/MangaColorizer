"""Soft attention for already pigmented surfaces. Proposals cannot set the hue."""
import numpy as np
import cv2
from . import ink_review,ink_locator
from .wardrobe import check

VERSION='print-local-focus-1'


def locate_parts(gray,locate,protect,segment=None):
    """Use only the original drawing. Mirroring is corroboration, never an extra subject."""
    w=gray.shape[1]
    calls=[]
    for side in (640,960):
        for flip in (False,True):
            for hit in locate(gray[:,::-1] if flip else gray,side):
                if hit.category not in (1,2,3) or hit.score<ink_locator.THRESHOLD:
                    continue
                x,y,r,b=hit.box
                box=(w-r,y,w-x,b) if flip else hit.box
                calls.append(((side,flip),ink_locator.Witness(hit.category,hit.score,box)))
    vetoes=[]
    if calls:
        for side in (640,960):
            vetoes.extend(protect(gray,side))
    picked=[]
    secondary=None
    for key,item in sorted(calls,key=lambda x:-x[1].score):
        if key[1] or item.score<.30:
            continue
        if any(c['category']==item.category and ink_review.iou(item.box,c['box'])>.35 for c in picked):
            continue
        voters={}
        for tag,p in calls:
            if p.category==item.category and ink_review.iou(item.box,p.box)>.35:
                if tag not in voters or voters[tag].score<p.score:
                    voters[tag]=p
        counterpart=False
        if len(voters)<2:
            if segment is None:
                continue
            if secondary is None:
                secondary=segment(gray,1280)
            counterpart=any(v.category==item.category and v.score>=.56 and
                            ink_review.iou(item.box,v.box)>.28 for v in secondary)
            if not counterpart:
                continue
        box=tuple(int(n) for n in np.rint(np.median([p.box for p in voters.values()],0)))
        score=max(p.score for p in voters.values())
        flag=ink_review.veto(gray,ink_review.Proposal(item.category,box,len(voters),score),vetoes)
        picked.append(dict(category=item.category,box=list(box),additional=counterpart,votes=len(voters),peak=round(score,5),skip=flag))
    return picked


def weights(shape,rows):
    """No rectangular fills. Limit attention to the interior, taper it before the edge."""
    h,w=shape
    layer=np.zeros(shape,'f')
    veto=np.zeros(shape,bool)
    for row in rows:
        x,y,r,b=row['box']
        check(0<=x<r<=w and 0<=y<b<=h)
        if row.get('skip'):
            if row['skip'] in ('protected','conflict'):
                veto[y:b,x:r]=True
            continue
        if (b-y)*(r-x)>.12*h*w or min(r-x,b-y)<8:
            continue
        dx,dy=(r-x)/2.,(b-y)/2.
        xx=(np.arange(x,r,dtype='f')+.5-x-dx)/dx
        yy=(np.arange(y,b,dtype='f')+.5-y-dy)/dy
        fall=np.clip((1.-xx[None,:]**2-yy[:,None]**2)*1.95,0,1)
        trust=.84 if row.get('additional') else min(1.,.52*row['votes'])*min(1.,row['peak']/.46)
        patch=layer[y:b,x:r]
        np.maximum(patch,fall*trust,out=patch)
    layer[veto]=0
    return layer


def shadow(gray,lab,votes,focus,block):
    """Only warm a cold ink island with a supported focus and nearby warm skin in this drawing."""
    from . import cloth_memory as memory
    out=np.zeros(gray.shape,'f')
    if not np.any(focus>.4):
        return out
    _,a,b=cv2.split(lab)
    skin=(votes[:,:,1]>.22)&(votes[:,:,1]>np.max(votes[:,:,[0,2,3]],axis=2)+.07)
    blue=(a>2)&(b<-5)
    core=(focus>.40)&skin&blue&~block
    if core.sum()<64:
        return out
    radius=max(8,min(68,round(max(gray.shape)*.035)))
    warm=skin&(a>5)&(b>1)&(b<a*1.9)&~block
    if not warm.any():
        return out
    nearby=cv2.distanceTransform(np.uint8(~warm),cv2.DIST_L2,3)<(radius*3)
    ids,stats=memory.zones(memory.screen_structure(gray))
    areas=stats[:,4]
    frac=memory.average(np.stack([skin,blue,focus,nearby],axis=2),ids,areas)
    keep=(areas>220)&(areas<.04*gray.size)&(frac[:,0]>.74)&(frac[:,1]>.55)&(frac[:,2]>.37)&(frac[:,3]>.3)
    keep[0]=False
    touched=np.bincount(ids[core],minlength=len(areas))
    keep&=touched>80
    if not keep.any():
        return out
    # A screen can split one shadow across dozens of tiny islands or solid ink.
    # Continue inside the same dark pigment past these gaps, not into brighter cool overlays.
    seed=keep[ids]
    distance=cv2.distanceTransform(np.uint8(~seed),cv2.DIST_L2,3)
    near=np.clip(1.-distance/(.20*radius),0,1)*np.clip((focus+.2)*1.8,0,1)
    strength=np.clip((votes[:,:,1]-votes[:,:,3]+.05)*3.2,0,1)
    dark=seed&(lab[:,:,0]<30)&(b<-8)
    out=near*strength
    if dark.sum()>250:
        dist=cv2.distanceTransform(np.uint8(~dark),cv2.DIST_L2,3)
        shade=np.clip((38.-lab[:,:,0])/13,0,1)*np.clip((a-5.)/6,0,1)
        core=shade*np.clip((2.3-dist/radius)*1.4,0,1)*np.clip((focus+.03)*3.8,0,1)
        out=np.maximum(out,core*np.clip(strength*1.6,0,1))
    out*=np.clip((a-1)/5,0,1)*np.clip((-b+2)/9,0,1)
    out[block]=0
    return out
