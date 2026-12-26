"""Recover a broad cool patch only when two readings agree on the material.

The two maps share an encoder, so their agreement is evidence, not ground truth.
The line drawing, ownership and night veto are evaluated on the original grid.
"""

import cv2
import numpy as np

from . import moss_light, surface_tint
from .surface_warmth import View, _average, _blur, _lab, _nearest, _night, _ramp, _small

VERSION = 'skin-consensus-1'


def _margin(field):
    return field[:,:,1] - np.maximum.reduce([field[:,:,i] for i in (0,2,3)])


def _panels(original, panels, shape):
    """Treat panel edges as barriers, including inset panels over larger ones."""
    h,w = original
    sx,sy = shape[0]/w,shape[1]/h
    if len(panels)>32766:
        raise ValueError('Слишком много панелей.')
    labels = np.zeros(shape[::-1],np.int16)
    def area(p):
        x,y,r,b = p['rect']
        return (r-x)*(b-y)
    for i,p in enumerate(sorted(panels,key=lambda q:-area(q))):
        x,y,r,b = p['rect']
        if not (0<=x<r<=w and 0<=y<b<=h):
            raise ValueError('Некорректная рамка панели.')
        labels[round(y*sy):round(b*sy),round(x*sx):round(r*sx)] = i+1
    return labels


def _boundaries(labels):
    kernel = np.ones((3,3),np.uint8)
    return (labels==0)|(cv2.erode(labels,kernel)!=cv2.dilate(labels,kernel))


def _scope(gray,panels,chosen,locked,radius):
    """Respect insets. At an open edge follow the scan to the actual ink boundary."""
    h,w = gray.shape
    labels = _panels(gray.shape,panels,(w,h))
    selected = chosen[labels]
    if selected.all():
        return selected
    # Some panel boxes overlap at a skew border. Allow only the thin common
    # strip. A contained inset belongs entirely to its own panel.
    possible = np.zeros_like(selected)
    ordered = sorted((p['rect'] for p in panels),key=lambda r:-(r[2]-r[0])*(r[3]-r[1]))
    for i,(l,t,r,b) in enumerate(ordered,1):
        if not chosen[i]:
            continue
        for other in np.unique(labels[t:b,l:r]):
            if not other or chosen[other]:
                continue
            x,y,a,d = ordered[other-1]
            overlap = (min(a,r)-max(x,l))*(min(b,d)-max(y,t))
            if 0<overlap<.18*min((a-x)*(d-y),(r-l)*(b-t)):
                pixels = labels[t:b,l:r]
                possible[t:b,l:r] |= pixels==other
    # Only a cropped drawing, not a uniform paper margin, may reach the page edge.
    for band in (np.s_[:radius,:],np.s_[-radius:,:],np.s_[:,:radius],np.s_[:,-radius:]):
        if np.std(gray[band])>9:
            possible[band] |= labels[band]==0
    if not possible.any():
        return selected
    # Expand from the selected side, one bright connected pixel at a time.
    solid = (gray>=84)&(gray<250)&~locked
    border = possible&solid
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
    reach = np.uint8(selected&solid)
    for _ in range(radius):
        reach |= np.uint8(border)&cv2.dilate(reach,kernel)
    return selected|(reach>0)


def _barriers(mono, safe):
    ink = (mono<71)|((mono<122)&(_average(mono,8)>mono+36.))
    complete = cv2.morphologyEx(ink.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    return (complete>0)|~safe


def _grow(mask, weak, holes, shape):
    """Bound the reach of weaker votes. Never bridge a solid ink or panel edge."""
    _,idx,stats,_ = cv2.connectedComponentsWithStats((~mask).astype(np.uint8),connectivity=8)
    inside = ((stats[:,4]<=round(mask.size*.0019))&(stats[:,2]<shape[0]*.064)
              &(stats[:,3]<shape[0]*.064))
    for side in (idx[0],idx[-1],idx[:,0],idx[:,-1]):
        inside[side] = False
    inside[0] = False
    result = mask.copy()
    kernel = np.ones((3,3),np.uint8)
    for _ in range(13):
        result |= weak&(cv2.dilate(np.uint8(result),kernel)>0)
    return result|(inside[idx]&holes)


class Consensus:
    def __init__(self,gray,base,image,lock,panels,lights,labels,materials,owners,first,donor):
        shape = donor.shape[:2][::-1]
        if (gray.ndim!=2 or gray.dtype!=np.uint8 or lock.dtype!=np.bool_ or lock.shape!=gray.shape
                or image.shape!=gray.shape+(3,) or image.dtype!=np.uint8
                or base.shape!=image.shape or base.dtype!=np.uint8 or donor.shape!=shape[::-1]+(3,)
                or materials.shape!=gray.shape or min(shape)<32 or max(shape)>1152
                or donor.dtype!=np.uint8 or owners.shape!=gray.shape or labels.shape!=gray.shape
                or not lights or not panels or first.ndim!=3 or first.shape[2]!=4
                or not np.isfinite(first).all()):
            raise ValueError('Несовместимые данные сверки кожи.')
        self.gray,self.image,self.lock,self.donor = gray,image,lock,donor
        self.shape = shape
        self.first = cv2.resize(first,shape)
        self.night = _night(gray,panels,lights)
        self.hard = ((self.night>0)|(materials==3)|(labels==3)|
                     ((owners>0)&((materials==10)|(labels==10))))
        self.panels_low = _panels(gray.shape,panels,shape)
        self.safe = ~_boundaries(self.panels_low)&(_nearest(self.night,shape)==0)
        self.m = _nearest(materials,shape)
        self.prior = _nearest(labels,shape)
        self.own = _nearest(owners,shape)
        self.materials = materials
        self.panels,self.lights = panels,lights
        self.mono = _small(gray,shape)
        self.minimum = max(360,round(.0016*self.m.size))
        self.radius = max(round(shape[0]*.023),8)
        self.L,self.a,self.b = cv2.split(_lab(_small(image,shape)))
        self.V,self.va,self.vb = cv2.split(_lab(donor))
        F,fa,fb = cv2.split(_lab(_small(base,shape)))
        self.margin = _margin(self.first)
        cover = _small(lock.astype('f'),shape)
        self.valid = (cover<.44)&(self.mono>55)&self.safe&~_nearest(self.hard.astype('uint8'),shape).astype(bool)
        self.agreed = (self.prior==1)|(self.m==1)|((self.own==0)&np.isin(self.m,[0,1,10]))
        self.cool = (self.a>-6)&(self.a<21)&(self.b>-21)&(self.b<1)
        self.minlight = (self.L>22)&(self.V>23)&(F>12)&(self.mono>60)
        bright = (self.L>33)&(self.V>34)&(F>24)&(self.mono>96)
        warm = (self.va>4)&(self.vb>=4)&(self.va<41)&(self.vb<33)&(self.vb<1.6*self.va+8)
        context = (fb>2.5)&(fa>-4)&(fb<48)&(fa<35)&(F>26)
        self.usable = self.valid&bright&self.agreed&self.cool&warm&context
        self.possible = (self.usable&(self.b<-3.6)&(self.L>43)&(self.va>5.3)&
                         (self.margin>-.12))
        self.blocks = _barriers(self.mono,self.safe)
        self.dense = _average(self.usable,self.radius)>.26

    def preflight(self):
        # The second set of scores can only take away candidates.
        candidates = self.possible&(_average(self.possible,self.radius)>.14)&self.dense
        n = int(np.count_nonzero(candidates&~self.blocks))
        return dict(possible=n,minimum=self.minimum,needed=n>=self.minimum)

    def components(self,view,margin):
        rival = np.maximum(view.hair,view.cloth)
        core = self.possible&(margin>0.)&(view.skin>=.24)&(rival<.22)
        weak = (margin>-.32)&(self.margin>-.39)&(view.skin>.09)&(rival<.45)
        warm = (self.va>.1)&(self.vb>.7)&(self.va<47.)&(self.vb<40.)&(self.vb<self.va*1.6+10)
        seeds = core&(_average(core,self.radius)>.14)&self.dense
        support = self.minlight&self.cool&self.valid&warm&weak&self.agreed
        area = support|seeds
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
        paths = cv2.morphologyEx(np.uint8(area),cv2.MORPH_CLOSE,kernel)
        paths[self.blocks] = 0
        count,idx,stats,_ = cv2.connectedComponentsWithStats(paths,connectivity=4)
        counts = np.bincount(idx[seeds],minlength=count)
        counts[0] = 0
        plans = []
        chosen = np.zeros(count,bool)
        for label in np.flatnonzero(counts>=self.minimum//4):
            region = (idx==label)&area
            size = int(np.count_nonzero(region))
            dots = region&core
            total = int(np.count_nonzero(dots))
            def mean(x):
                return round(float(np.mean(x[region])),3)
            cold = mean(self.b<-3.6)
            median = round(float(np.median(self.b[dots])),2)
            primary,combined = mean(self.margin),mean(margin)
            disagree = mean((self.margin<-.12)|(rival>.33))
            light = round(float(np.median(self.L[region])),1)
            bright = mean(self.L>60.)
            strong = mean(margin>0.)
            take = (size>=idx.size*.012 and counts[label]>=self.minimum and total>=size*.12
                    and cold>.31 and bright>.5 and light>58 and combined>=-.04 and primary>-.1
                    and disagree<.4 and strong>.38 and median<=-5.)
            chosen[label] = take
            plans.append(dict(rect_xywh=list(map(int,stats[label,:4])),area=size,core=total,
                              seeds=int(counts[label]),cold=cold,median_b=median,light=light,
                              bright=bright,first=primary,combined=combined,disagree=disagree,
                              support=strong,accepted=bool(take)))
        return area&chosen[idx],plans

    def extend(self,view,mask):
        strong = (self.va>2.)&(self.vb>2.2)&(self.V>29)&(self.vb<=1.7*self.va+8)
        allowed = (self.m==1)|(self.m==0)|((self.own==0)&(self.m==10))
        clean = ~self.blocks&self.valid&allowed&(self.mono>=89)
        dim = ((self.L>32)&(self.b<2)&(self.b>-24)&(self.a<28)&
               (view.cloth<.33)&(view.hair<.35))
        weak = (clean&dim&(view.skin>.12)&(view.cloth<.27)&(view.hair<.27)&
                (self.va>.2)&(self.vb>1.3))
        return _grow(mask,weak,strong&clean&dim,self.shape)

    def paint(self,view,mask):
        # Borrow only chroma. No spatial samples from the other drawing are retained.
        view.material = np.where(mask&(self.m==10),1,self.m)
        target,weight = view._tint(self.donor,mask)
        blur = _blur(mask.astype('f'),2.1)
        weight *= _ramp(blur,.002,.22)
        weight *= np.maximum(_ramp(self.mono.astype('f'),35,75),_ramp(blur,.23,.46))
        weight *= np.maximum(_ramp(self.V,16.,42.),.15)*_ramp(self.L,19.,31.)
        weight[_nearest(self.night,self.shape)>0] = 0.
        y = moss_light.luma(self.image)
        size = self.gray.shape[1::-1]
        alpha = (cv2.resize(weight,size)*_ramp(255.-y,0.,14.)*
                 _ramp(self.gray.astype('f'),31.,45.))
        # Feathering a mask must not give an adjacent or inset panel a tint.
        chosen = np.zeros(len(self.panels)+1,bool)
        chosen[np.unique(self.panels_low[mask])] = True
        chosen[0] = False
        within = _scope(self.gray,self.panels,chosen,self.hard|self.lock,
                        min(8,max(3,round(min(self.gray.shape)*.004))))
        ok = (alpha>.011)&~self.lock&~self.hard&within
        if not ok.any():
            return self.image
        offset = self.image[ok].astype('f')-y[ok,None]
        delta = cv2.resize(target,size)[ok]-offset
        delta *= np.minimum(49./np.maximum(1.,np.linalg.norm(delta,axis=1)),1.)[:,None]
        out = self.image.copy()
        surface_tint.transport(out,y,ok,delta*alpha[ok,None])
        ignore = cv2.absdiff(out,self.image).max(2)<=1
        out[ignore] = self.image[ignore]
        if (not np.array_equal(moss_light.luma(out),y) or
                not np.array_equal(out[~ok],self.image[~ok])):
            raise ValueError('Не сохранились яркость или защита деталей.')
        return out

    def apply(self,second):
        if second.ndim!=3 or second.shape[2]!=4 or not np.isfinite(second).all():
            raise ValueError('Некорректная дополнительная карта материалов.')
        combined = .5*(self.first+cv2.resize(second,self.shape))
        view = View(self.gray,self.image,self.lock,self.panels,self.lights,self.materials,
                    combined,self.shape)
        mask,info = self.components(view,_margin(combined))
        if not mask.any():
            return self.image,dict(areas=info,changed=0)
        region = self.extend(view,mask)
        after = self.paint(view,region)
        n = int(np.count_nonzero(np.any(after!=self.image,axis=2)))
        return after if n else self.image,dict(areas=info,changed=n)
