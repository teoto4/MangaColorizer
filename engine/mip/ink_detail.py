"""Reversible, local chroma trial on two illustrated-material classes.

A detector knows neither the intended colour nor what is hidden by a mark.
This experiment requires independently repeatable shape AND a local colour
outlier. It is not part of the production book processor.
"""
from pathlib import Path
import cv2
import numpy as np
from . import ink_review as review,cloth_raster,cloth_colour,cloth_piece_blend,cloth_exposure,moss_light
from .cloth_book import ensure
from .runtime import Registry

VERSION='illustrated-detail-trial-1'


class Boundaries:
    def __init__(self,root,stop=lambda:False):
        import object_mask as om
        self.model=Registry(Path(root)).resolve('mask')
        ensure(self.model.name=='sam2.1-tiny' and self.model.backend=='onnx'
               and self.model.version()['order']==['sam2.1_hiera_tiny.encoder.onnx',
                                                    'sam2.1_hiera_tiny.decoder.onnx'],'Другая модель контуров.')
        self.model.verify()
        self.encode=om.init('encoder',False)
        self.decode=om.init('decoder',False)
        self.stop=stop

    def __call__(self,gray,record,segment):
        import object_mask as om
        if self.stop():
            raise InterruptedError('Диагностика остановлена.')
        x,y,r,b=record['box']
        u,v,w,h=review.window(gray.shape,record['box'],3.8)
        crop=gray[v:h,u:w]
        feed=om.encode(self.encode,crop)
        corners=[[x-u,y-v],[r-u-1,b-v-1]]
        px,py=om.center(segment.support) if segment is not None else ((r-x)//2,(b-y)//2)
        point=[x-u+px,y-v+py]
        masks=[]
        confidence=[]
        for points,labels in ((corners,[2,3]),(corners+[point],[2,3,1]),([point],[1])):
            if self.stop():
                raise InterruptedError('Диагностика остановлена.')
            logits,scores=om.decode(self.decode,feed,[points],[labels],crop.shape)
            ensure(logits.shape[-2:]==(256,256) and 1<=scores.size<=8
                   and logits.size==scores.size*256*256 and np.isfinite(logits).all()
                   and np.isfinite(scores).all(),'Неожиданный формат контура.')
            plane=logits.reshape(-1,256,256)[int(scores.argmax())]
            binary=cv2.resize(plane,crop.shape[::-1],interpolation=cv2.INTER_LINEAR)>0
            part=binary[y-v:b-v,x-u:r-u].copy()
            confidence.append([float(scores.max()),float(part.mean()),int(binary.sum())])
            masks.append(part)
        return np.stack(masks),np.float32(confidence)


def useful(rec):
    return (rec['category'] in review.TARGET and rec['status'] in ('candidate','box','uncertain','conflict') and
            (rec['status']!='conflict' or rec['locator']>=.70))


def assess(record,part,shape,proof):
    """The repeated boxes vote for location, SAM votes only for boundaries."""
    a,b,c=shape
    pair=a&b
    score=float(pair.sum()/max(1,(a|b).sum()))
    result=dict(agreement=round(score,4),support=round(float(pair.mean()),4))
    if not useful(record) or record['views']<3 or record['locator']<.55:
        return None,dict(result,why='location')
    if score<.76 or min(proof[:2,0])<.74 or not .09<pair.mean()<.89:
        return None,dict(result,why='boundary')
    if min(a.sum()/max(1,proof[0,2]),b.sum()/max(1,proof[1,2]))<.68:
        return None,dict(result,why='spans')
    agreement=(pair&c).sum()/max(1,pair.sum())
    if part is not None:
        support=part.support
        if (pair&support).sum()/max(1,pair.sum())<.49:
            return None,dict(result,why='disagree')
        pair&=support
    elif (record['views']<4 or record['locator']<.72 or agreement<.62 or proof[2,0]<.58):
        return None,dict(result,why='single-family')
    return pair,result


def plan(gray,rgb,block,items,contour):
    """Only detect a severe cool/green cast relative to adjacent warm pigment."""
    lab=cloth_colour.linear_lab(rgb)
    L,A,B=cv2.split(lab)
    chosen=np.zeros_like(gray)
    notes=[]
    goals=[]
    for i,(rec,part) in enumerate(items):
        audit=dict(rec)
        notes.append(audit)
        if not useful(rec):
            audit.update(why=rec['status'])
            continue
        shape,proof=contour(i,rec,part)
        bounded,stat=assess(rec,part,shape,proof)
        audit.update(stat)
        if bounded is None:
            continue
        x,y,r,b=rec['box']
        region=np.s_[y:b,x:r]
        # Two boxes can overlap even when the outlines don't. A strong rival
        # blocks the proposal. A weak one excludes at least the union of
        # all its plausible silhouettes, dilated around the shared boundary.
        mask=np.zeros_like(gray,dtype=bool)
        mask[region]=bounded
        n=mask.sum()
        for j,(other,rival) in enumerate(items):
            if j==i:
                continue
            l,t,u,v=other['box']
            if not review.overlap(rec['box'],other['box']):
                continue
            opposite=other['category']!=rec['category']
            if other['status'] in ('protected','limit','context-veto') or (opposite and other['locator']>=rec['locator']-.22):
                mask[:]=False
                break
            if opposite and other['status']=='conflict':
                others,scores=contour(j,other,rival)
                union=np.any(others,axis=0)
                if min(scores[:2,0])>=.5 and .20<union.mean()<.85:
                    avoid=np.zeros_like(gray)
                    avoid[t:v,l:u]=union
                    mask&=cv2.dilate(avoid,np.ones((9,9),np.uint8))==0
                    continue
            mask[t:v,l:u]=False
        if mask.sum()<.72*n:
            audit.update(why='occlusion')
            continue
        keep=mask&~block&(gray>22)&(gray<238)&(L>8)&(L<88)
        if keep.sum()<max(65,.18*n):
            audit.update(why='ink')
            continue
        a0,b0=np.median(lab[keep,1:],axis=0)
        blue=(b0<-9)&(a0>-10)
        green=a0<-9
        if not (blue or green):
            audit.update(why='ordinary')
            continue
        anomaly=((B<-5) if blue else (A<-5))
        if (keep&anomaly).sum()<.68*keep.sum():
            audit.update(why='mixed')
            continue
        z,t,u,v=review.window(gray.shape,rec['box'],1.7)
        ring=np.zeros_like(mask)
        ring[t:v,z:u]=True
        ring[y:b,x:r]=False
        palette=ring&~block&(L>22)&(L<85)&(A>4)&(A<28)&(B>1)&(B<25)
        if palette.sum()<max(125,.16*ring.sum()):
            audit.update(why='no-local-colour')
            continue
        samples=lab[palette,1:]
        centre=np.median(samples,axis=0)
        if np.median(np.linalg.norm(samples-centre,axis=1))>7.5:
            audit.update(why='ambient')
            continue
        selected=mask&~block&anomaly&(gray>16)&(gray<245)&(L>=6)&(L<=92)&(chosen==0)
        proposal=np.median(lab[keep,1:],axis=0)
        goal=centre.copy()
        goal[0]=max(centre[0],min(24.,a0))
        goals.append(goal-proposal)
        chosen[selected]=len(goals)
        audit.update(why='outlier',slot=len(goals),measured=[round(float(t),2)for t in proposal],
                     neighbour=[round(float(t),2) for t in centre])
    return chosen,goals,notes


def trial(gray,rgb,protected,items,contour):
    ensure(gray.dtype==rgb.dtype==np.uint8 and gray.ndim==2 and gray.size<=4200000 and
           rgb.shape==gray.shape+(3,) and protected.shape==gray.shape and protected.dtype==bool,
           'Проба требует RGB и исходный скан в одной сетке до 4,2 Мп.')
    blocked=protected|(gray<=16)|(moss_light.luma(rgb)<12)
    chosen,goals,notes=plan(gray,rgb,blocked,items,contour)
    out=rgb.copy()
    report=dict(version=VERSION,regions=notes,pixels=0)
    if not goals:
        return out,chosen,report
    lab=cloth_colour.linear_lab(rgb)
    cells=cloth_piece_blend.coherent(lab)
    # No growing into unobserved pixels, even a hole in a contour.
    rejected=np.zeros(int(cells.max())+1,bool)
    rejected[cells[chosen==0]]=True
    chosen[rejected[cells]]=0
    for i,offset in enumerate(goals,1):
        m=chosen==i
        if not m.any():
            continue
        strength=.9*np.clip((lab[m,0]-5)/9,0,1)
        desired=lab[m,1:]+strength[:,None]*offset
        out[m]=cloth_raster._project(rgb[m],desired)
    out,report['smooth']=cloth_piece_blend.settle(rgb,out,chosen>0,cells)
    changed=np.any(out!=rgb,2)
    ensure(not np.any(changed&(blocked|(chosen==0))) and
           np.array_equal(moss_light.luma(rgb),moss_light.luma(out)) and
           not cloth_exposure.seams(lab,cloth_colour.linear_lab(out)).any(),
           'Нарушена защита рисунка.')
    chosen[~changed]=0
    report['pixels']=int(changed.sum())
    return out,chosen,report
