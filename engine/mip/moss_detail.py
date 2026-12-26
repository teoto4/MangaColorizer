"""Second alignment attempt and preservation of weak source strokes, MOSS Lab only."""
import cv2
import numpy as np

import registration
from . import moss_light as ml
from .context_color import lerp, smooth

VERSION = 'moss-detail-1'


def retry(gray, draft, first):
    """Retry a rejected wide warp with a strictly local one. No relaxed score threshold."""
    if first['selected'] >= .52 or min(draft.shape[:2]) < 96 or first.get('method')!='wide':
        return None
    h,w = draft.shape[:2]
    guide = cv2.resize(gray,(w,h),interpolation=cv2.INTER_AREA)
    warped = registration.register(gray,draft,local=True)
    before = registration.match_score(gray,draft)
    after = registration.match_score(gray,warped)
    if after <= .52 or after < before+.012:
        return None
    losses = []
    for ys in np.array_split(np.arange(h),4):
        for xs in np.array_split(np.arange(w),3):
            s = np.s_[ys[0]:ys[-1]+1,xs[0]:xs[-1]+1]
            if guide[s].std()>15:
                losses.append(registration.match_score(guide[s],draft[s])-
                              registration.match_score(guide[s],warped[s]))
    if len(losses)<3 or max(losses)>=.06:
        return None
    return warped,dict(method='local-retry',raw=before,selected=after,aligned=True,candidate=after,
                       worst_loss=max(losses),tiles=len(losses),first=first)


def _ramp(x,low,width):
    return np.clip((x-low)/width,0,1)


def component_support(a,labels):
    out = np.zeros_like(a)
    for key in (1,10,3):
        roi = labels==key
        n,ids,stats,_ = cv2.connectedComponentsWithStats(roi.astype('uint8'),connectivity=8)
        if n<2:
            continue
        totals = stats[:,4]
        means = (np.bincount(ids.ravel(),a.ravel(),minlength=n)/np.maximum(1,totals)).astype('f')
        means[(totals<720)|(means<=.28)] = 0
        out[roi] = means[ids[roi]]
    return smooth(out,4.4)


def confidence(gray,art,materials):
    """Signed gradient support at three scales. Empty patches do not certify a warp."""
    src = cv2.resize(gray,art.shape[1::-1],interpolation=cv2.INTER_AREA)
    photo = cv2.cvtColor(art,cv2.COLOR_RGB2GRAY)
    a = registration.gradients(src)
    b = registration.gradients(photo)
    ra,rb,ab = (a*a).sum(2),(b*b).sum(2),(a*b).sum(2)
    scores = []
    for r in (21,47,83):
        e,n,dot = ml.mean(ra,r),ml.mean(rb,r),ml.mean(ab,r)
        score = 2.*dot/(e+n).clip(.002)
        scores.append((score*_ramp(e,.003,.035)).clip(0,1))
    s,l,w = scores
    coarse = .18*s+.51*l+.31*w
    local = cv2.resize((coarse*.85+.15*s).clip(0,1),gray.shape[1::-1])
    claimed = smooth(materials>0,5.1)
    group = component_support(local,materials)
    support = claimed*np.maximum(_ramp(group,.23,.20),_ramp(local,.27,.26))
    pigment = np.maximum(_ramp(local,.44,.25),(.32+.68*_ramp(local,.27,.25))*support)
    shadow = np.maximum(_ramp(local,.51,.22),(.17+.37*_ramp(local,.34,.21))*support)
    return pigment,shadow


def restrict(gray, base, lock, draft, materials, proposal):
    """Following a rescue, do not release the unrestricted image even if valid."""
    pigment,light = confidence(gray,draft,materials)
    y,target = ml.luma(base),ml.luma(proposal)
    u,v = base.astype('f')-y[:,:,None],proposal.astype('f')-target[:,:,None]
    yy = y+light*.90*(target-y)
    uv = lerp(u,v,pigment)
    # Headroom for chroma on bright areas. Do not copy donor outlines.
    room = 255.-uv.max(2)
    clip = ml.mean((yy-room).clip(0,18),3)*pigment
    yy -= np.minimum(clip,9.5)
    out = ml.gamut_map(yy,uv)
    block = lock | ((pigment<.02)&(light<.02))
    out[block] = base[block]
    return out,dict(pigment=round(float(pigment.mean()),5),shadow=round(float(light.mean()),5),
                    veto=int(block.sum()))


def _sobel(x):
    return cv2.Sobel(x,cv2.CV_32F,1,0),cv2.Sobel(x,cv2.CV_32F,0,1)


def projection(gray,base,rgb,lock,stop):
    """Directional constraint on a source stroke. Relax only its luminance deficit."""
    y = ml.luma(base)
    proposed = ml.luma(rgb)
    curve = proposed.copy()
    gx,gy = _sobel(y)
    energy = gx*gx+gy*gy
    a,b = _sobel(gray)
    agree = a*gx+b*gy
    stable = (energy>=76.**2)&(agree>.36*energy)&(agree>.32*(a*a+b*b))
    stable[:1] = stable[-1:] = False
    stable[:,:1] = stable[:,-1:] = False
    mag = np.sqrt(energy)
    gx /= np.maximum(mag,1.)
    gy /= np.maximum(mag,1.)
    active = np.float32(~lock)
    # Squared norm of the directional Sobel stencil ignoring unavailable pixels.
    sense = (cv2.filter2D(active,-1,np.float32([[1,0,1],[4,0,4],[1,0,1]]))*gx*gx+
             cv2.filter2D(active,-1,np.float32([[1,4,1],[0,0,0],[1,4,1]]))*gy*gy+
             cv2.filter2D(active,-1,np.float32([[2,0,-2],[0,0,0],[-2,0,2]]))*gx*gy).clip(1.35,12)
    allowed = np.float32(stable)*.24/sense
    floor = np.maximum(.67*mag,np.minimum(.98*mag,.5*mag+15))
    del a,b,agree,energy,sense,mag
    for _ in range(15):
        if stop():
            raise InterruptedError('Проверка штрихов остановлена')
        x,v = _sobel(curve)
        gap = np.maximum(0,floor-x*gx-v*gy)*allowed
        shift = -(cv2.Sobel(gap*gx,cv2.CV_32F,1,0)+cv2.Sobel(gap*gy,cv2.CV_32F,0,1))
        drift = curve-proposed
        shift += .03*(cv2.blur(drift,(3,3))-drift)-.025*drift
        curve += shift*active
        np.clip(curve,0,255,out=curve)
    change = np.abs(curve-proposed)>.51
    tint = rgb.astype('f')-proposed[:,:,None]
    out = ml.gamut_map(np.rint(curve),tint)
    out[lock|~change] = rgb[lock|~change]
    return out


def _reference(gray,base):
    x,y = _sobel(gray)
    u,v = _sobel(ml.luma(base))
    e = x*x+y*y
    stable = (e>310.**2)&(x*u+y*v>.65*e)
    energy = u*u+v*v
    return x,y,np.where(stable,.46*e,-np.inf),np.where(energy>=76.**2,.25*energy,0.)


def _missing(reference, image):
    x,y,directed,energy = reference
    a,b = _sobel(ml.luma(image))
    return (a*x+b*y<=directed), (a*a+b*b<energy)


def retain(reference, previous, prior, candidate):
    """Roll back adjacent changes whenever an intact stroke crosses either limit."""
    directed,weak = prior
    revised = candidate.copy()
    restored = 0
    for _ in range(6):
        core,gone = _missing(reference,revised)
        conflicts = ((~directed)&core) | ((~weak)&gone)
        if not conflicts.any():
            return revised,int(gone.sum()),restored
        undo = cv2.dilate(np.uint8(conflicts),np.ones((3,3),'uint8'))>0
        revised[undo] = previous[undo]
        restored += int(conflicts.sum())
    # A sequence of conflicts can jump across a stencil. Reject the entire attempt.
    return previous,int(weak.sum()),restored


def preserve(gray,base,image,lock,panels,stop):
    original = ml.inspect(gray,base,image,lock,panels)
    if not all(q['passed'] for q in original):
        raise ValueError('До уточнения штрихов страница не прошла проверку')
    proposal = projection(gray,base,image,lock,stop)
    reference = _reference(gray,base)
    prior = _missing(reference,image)
    before = int(prior[1].sum())
    trials = []
    for amount in (1.,.65,.38):
        if stop():
            raise InterruptedError('Проверка штрихов остановлена')
        candidate = proposal if amount==1 else cv2.addWeighted(image,1.-amount,proposal,amount,0.)
        out,after,restored = retain(reference,image,prior,candidate)
        err = np.abs(ml.luma(out)-ml.luma(image))
        checks = ml.inspect(gray,base,out,lock,panels)
        keep = (after < before and err.mean() <= .65 and (err>15).mean()<.001 and
                all(b['passed'] and b['retained']>=a['retained'] and
                    b['candidate_match']>=a['candidate_match']-.0005 for a,b in zip(original,checks)))
        trials.append(dict(amount=amount,proposal=after,mae=round(float(err.mean()),5),
                           large=int((err>15).sum()),restored=restored))
        if keep:
            return out,checks,dict(version=VERSION,accepted=True,before=before,after=after,trials=trials)
    return image,original,dict(version=VERSION,accepted=False,before=before,after=before,trials=trials)
