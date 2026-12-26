"""Local chroma transport between independently evidenced regions.

The estimates never touch page brightness. A neighbourhood may veto a
proposal if the surroundings match the patch better than its claimed owner.
"""
import cv2
import numpy as np

import semantic
from . import moss_light as ml

VERSION = 'chromatic-surface-1'


def _ramp(x, low, width):
    return np.clip((x-low)/width,0.,1.)


def masks(gray, materials, claims, owners, strength, row, index):
    """Hair near this head, upper garment only, and independently owned skin."""
    h,w = gray.shape
    x,y,r,b = row['head']
    dx,dy = r-x,b-y
    roi = np.zeros_like(gray,bool)
    bounds = [max(0,x-round(.4*dx)),max(0,y-round(.4*dy)),
              min(w,r+round(.4*dx)),min(h,b+round(.55*dy))]
    semantic.crop(roi,bounds)[:] = True
    hair = (materials==3) & (((owners==index)&roi) | ((claims==index)&(owners==0)))
    strong = (owners==index) & (strength>=153)
    upper = np.zeros_like(roi)
    semantic.crop(upper,[max(0,x-dx),b-int(.17*dy),min(w,r+dx),min(h,b+int(2.4*dy))])[:] = True
    return dict(hair=hair,cloth=upper & (materials==10) & strong,skin=(materials==1) & strong)


def observe(gray, image, luminance, areas, strength, lock):
    """Robust estimates of pigment, original screen tone and uncertainty."""
    measurements = {}
    for kind,mask in areas.items():
        usable = mask & (luminance>38) & (luminance<237) & (gray>44) & ~lock
        if kind=='hair':
            usable &= gray<249
        if kind=='cloth':
            usable &= gray>107
        if usable.sum()<100:
            continue
        interior = cv2.erode(usable.astype('uint8'),np.ones((3,3),'uint8'))>0
        if interior.sum()>.28*usable.sum():
            usable = interior
        if usable.sum()<100:
            continue
        t = image[usable].astype('f')-luminance[usable,None]
        mid = np.median(t,axis=0)
        scatter = float(np.median(np.linalg.norm(t-mid,axis=1)))
        if scatter<=22:
            measurements[kind] = dict(pixels=len(t),tone=float(np.median(gray[usable])),
                                      tint=mid.tolist(),scatter=round(scatter,3),
                                      strength=float(np.mean(strength[usable])))
    return measurements


def _oppose(gray, donor, mask, span, stop):
    """64 probes on four rings. Similar surroundings outside the mask object."""
    h,w = gray.shape
    guide = cv2.GaussianBlur(gray.astype('f'),(0,0),1.2)
    ys,xs = np.where(mask)
    z = guide[ys,xs]
    v = donor[ys,xs]
    support = np.zeros(len(ys),'f')
    oppose = np.zeros_like(support)
    for n,radius in enumerate((.10,.20,.27,.39)):
        if stop():
            raise InterruptedError('Проверка контура остановлена')
        for i in range(16):
            phi = 2*np.pi*(i+.33*n)/16.
            x = xs+int(round(span*radius*np.cos(phi)))
            y = ys+int(round(span*radius*np.sin(phi)))
            good = (y>=0)&(x>=0)&(y<h)&(x<w)
            y = y.clip(0,h-1)
            x = x.clip(0,w-1)
            ds = (guide[y,x]-z)/12
            dr = (donor[y,x]-v)/23
            weight = good/(1+ds*ds+dr*dr)**2
            inside = mask[y,x]
            support += inside*weight
            oppose += (~inside)*weight
    p = (support+1.)/(support+oppose+1.5)
    rejection = np.zeros(gray.shape,'f')
    rejection[ys,xs] = _ramp(oppose,3.,5.)*_ramp(.68-p,0.,.42)
    return cv2.GaussianBlur(rejection,(0,0),1.6)


def _extend(gray, donor, mask, rejection):
    """Spread objections along flat fields followed by at most three edge-aware steps."""
    brush = np.ones((5,5),'uint8')
    def width(x):
        return cv2.dilate(x,brush)-cv2.erode(x,brush)
    flat = (width(gray)<=16)&(width(donor)<24)
    n,ids,stats,_ = cv2.connectedComponentsWithStats(flat.astype('uint8'),connectivity=8)
    hits = np.bincount(ids[mask],minlength=n)
    veto = np.bincount(ids[mask],weights=rejection[mask],minlength=n)
    ratio = hits/np.maximum(stats[:,4],1)
    cover = veto/np.maximum(hits,1)
    reject = (hits>=12)&(stats[:,4]>=32)&((cover>.36)|((ratio<.33)&(cover>.19)))
    reject[0] = False
    scores = reject[ids].astype('f')
    for _ in range(3):
        adjacent = cv2.dilate(scores,np.ones((3,3),'uint8'))
        m = (scores!=0).astype('f')
        norm = cv2.blur(m,(3,3)).clip(1e-4)
        src = cv2.blur(gray*m,(3,3))/norm
        value = cv2.blur(donor*m,(3,3))/norm
        ok = _ramp(30.-np.abs(src-gray),0.,18)*_ramp(52.-np.abs(value-donor),0.,28)
        scores = np.maximum(scores,adjacent*ok)
    return np.maximum(rejection,cv2.GaussianBlur(scores,(0,0),.7))


def veto(gray, draft, mask, span, stop=lambda:False):
    if not mask.any():
        return np.zeros_like(gray,'f')
    # Keep an apron around the mask so all circular probes and border filters
    # see real neighbours even for small heads near a panel edge.
    h,w = gray.shape
    x,y,a,b = cv2.boundingRect(mask.view('uint8'))
    pad = round(span*.40)+18
    box = np.s_[max(0,y-pad):min(h,y+b+pad),max(0,x-pad):min(w,x+a+pad)]
    raw_luma = ml.luma(draft)
    view = cv2.resize(cv2.GaussianBlur(raw_luma,(0,0),1.8),(w,h))[box]
    support = _oppose(gray[box],view,mask[box],span,stop)
    result = np.zeros_like(gray,'f')
    result[box] = _extend(gray[box],cv2.resize(raw_luma,(w,h))[box],mask[box],support)
    return result


def transport(image, luminance, selection, delta):
    """Write the selected chroma in place. Preserve rounded BT.601 luma exactly."""
    if not selection.any():
        return 0
    y = luminance[selection]
    before = image[selection]
    rgb = before.astype('f')-y[:,None]+delta
    rgb -= (rgb@np.array([.299,.587,.114],'f'))[:,None]
    out = ml.gamut_map(y[:,None],rgb[:,None])[:,0]
    err = y.astype('i')-cv2.cvtColor(out[:,None],cv2.COLOR_RGB2GRAY)[:,0]
    out = np.uint8(np.clip(out.astype('i')+err[:,None],0,255))
    keep = cv2.cvtColor(out[:,None],cv2.COLOR_RGB2GRAY)[:,0]!=y
    out[keep] = before[keep]
    changed = int(np.count_nonzero(np.any(out!=before,axis=1)))
    image[selection] = out
    return changed


def apply(gray, draft, image, luminance, mask, protect, features, kind, delta, baseline, gain,
          span, stop=lambda:False):
    """One bounded hue shift. No boundary expansion or reference pixels."""
    if kind not in ('hair','cloth'):
        raise ValueError('Недопустимый перенос палитры')
    sel = mask & ~protect & (gray>41) & (luminance>33) & (luminance<248) & (features<.3)
    if not sel.any():
        return dict(changed=0,shielded=0)
    rejection = veto(gray,draft,mask,span,stop)[sel]
    feather = cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,3)[sel]
    y = luminance[sel]
    taper = _ramp(feather,.25,max(2,round(min(gray.shape)*.003)))*_ramp(y,30,42)*_ramp(252-y,0,46)
    color = image[sel].astype('f')-y[:,None]
    spread = np.linalg.norm(color-baseline,axis=1)
    taper *= (1.-_ramp(spread,30 if kind=='hair' else 20,27))*(1.-rejection)
    if kind=='cloth':
        taper *= _ramp(gray[sel].astype('f'),90,60)
    gain = min(gain,28./max(float(np.linalg.norm(delta)),1.))
    shift = gain*taper[:,None]*delta
    return dict(changed=transport(image,luminance,sel,shift),shielded=int(np.sum(rejection>.5)),
                gain=round(gain,5),selected=len(rejection))
