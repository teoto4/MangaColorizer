"""Candidate eye-colour transfer for illustrated pages.

Geometry, identity and colour are separate hypotheses. A located eye is not a
request to repaint it. Only a plausible visible pair is eligible, and history
is made from original observations, never a repaint.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from . import iris_regions as regions, moss_light as ml, surface_tint

VERSION = 'iris-pair-1'


@dataclass(frozen=True)
class Signal:
    value: np.ndarray
    count: int
    white: np.ndarray


@dataclass(frozen=True)
class Eye:
    site: dict
    box: tuple
    gray: np.ndarray
    image: np.ndarray
    draft: np.ndarray
    lock: np.ndarray
    iris: np.ndarray
    aperture: np.ndarray
    heat: np.ndarray
    lid: np.ndarray
    current: Signal
    donor: Signal


@dataclass(frozen=True)
class Pigment:
    kind: str
    goal: np.ndarray
    score: float


@dataclass(frozen=True)
class Proposal:
    kind: str
    goal: np.ndarray
    apply: tuple


def _lab(image):
    return cv2.cvtColor(image.astype('f')/255,cv2.COLOR_RGB2LAB)


def _distance(v):
    return np.linalg.norm(v,axis=-1)


def _unit(v):
    return v/max(.001,_distance(v))


def _signal(image,iris,aperture):
    lab = _lab(image)
    valid = (lab[:,:,0]>14)&(lab[:,:,0]<89)

    def estimate(mask):
        samples = lab[valid&mask,1:]
        if len(samples)<4:
            return np.zeros(2),0
        return np.median(samples,axis=0),len(samples)

    color,n = estimate(iris>.50)
    white,_ = estimate((iris<.02)&(aperture>.55))
    return Signal(color,n,white)


def observe(site,fields,gray,draft,image,lock):
    """Use native pixel centres, including the offset of a partial face."""
    sample = regions.native(site,fields,gray.shape)
    if sample is None:
        return None
    box,(iris,aperture,heat,lid) = sample
    before = image[box]
    source = draft[box]
    return Eye(site,box,gray[box],before,source,lock[box],iris,aperture,heat,lid,
               _signal(before,iris,aperture),_signal(source,iris,aperture))


def plausible(eye):
    core = eye.iris>.50
    return (eye.donor.count>=18 and eye.current.count>=18 and eye.aperture.any()
            and eye.site['peak']>=.42 and core.sum()>=24 and np.mean(eye.lid[core]>.72)>.53)


def pair(eyes):
    if len(eyes)!=2 or not all(plausible(eye) for eye in eyes):
        return False
    a,b = (e.site for e in eyes)
    return (a['id']==b['id'] and a['rect']==b['rect']
            and 26<np.hypot(a['x']-b['x'],a['y']-b['y'])<125)


def pigment(eyes):
    """Independent pre-edit observation. Weak evidence stays on this face."""
    if not pair(eyes):
        return None
    x,y = (e.current.value for e in eyes)
    u,v = (e.donor.value for e in eyes)
    score = float(min(e.site['peak'] for e in eyes))
    mean,shade = (x+y)/2,(u+v)/2
    gap,spread = _distance(u-v),_distance(x-y)
    contrast = np.mean([_distance(e.donor.value-e.donor.white) for e in eyes])
    if gap<=7 and _distance(shade)>=7 and contrast>=3.3:
        goal = _unit(shade)*min(21,max(15,_distance(shade)*1.32))
        return Pigment('donor',goal,score+.18)
    same = min(np.dot(_unit(s),_unit(mean)) for s in (x,y))>.9
    if (spread<=11 or (_distance(mean)>20 and same)) and _distance(mean)>11:
        return Pigment('prior',_unit(mean)*min(25,_distance(mean)),score)
    if gap<=6 and _distance(shade)>3.5 and spread>=11 and max(_distance(x),_distance(y))>=13:
        hue = _unit(shade)*.48+_unit(mean)*.52
        if _distance(hue)>=.5:
            return Pigment('weak',_unit(hue)*min(21,max(12,_distance(mean))),score-.30)
    return None


def _vote(current,others,eyes):
    choice = current
    if others:
        values = [q.goal for q in others]
        if current and current.kind!='weak':
            values.append(current.goal)
        mid = np.median(np.stack(values),axis=0)
        kept = [v for v in values if _distance(v-mid)<=17]
        choice = Pigment('vote',np.mean(kept,axis=0),0.) if len(kept)>1 else others[0]
    if choice is None or max(_distance(e.current.value-choice.goal) for e in eyes)<7.5:
        return None
    if not others and choice.kind!='donor':
        if _distance(eyes[0].current.value-eyes[1].current.value)<10:
            return None
    return choice


def _affinity(eye):
    """Difference on the iris and structural agreement across the opening."""
    m,q = ml.luma(eye.image),ml.luma(eye.draft)
    mask = (eye.iris>.51)&(m>30)&(m<225)
    if mask.sum()<10:
        return 0.,0.,0.
    diff = _distance(_lab(eye.image)[:,:,1:]-_lab(eye.draft)[:,:,1:])
    area = eye.aperture>.48
    x,y = m[area],q[area]
    x,y = x-x.mean(),y-y.mean()
    rho = np.sum(x*y)/max(1.,np.sqrt(np.sum(x*x)*np.sum(y*y)))
    return float(np.median(diff[mask])),float(_distance(eye.donor.value-eye.current.value)),float(rho)


def _residual(color,reference):
    """Allow chroma to differ after downsampling a sharp highlight."""
    if _distance(reference)<7 or _distance(color)<4:
        return _distance(color-reference)
    scale = np.clip(_distance(color)/_distance(reference),.65,1.8)
    return _distance(color-reference*scale)*.75+.25*_distance(color-reference)


def _local(eyes,signals,selected):
    # Check each eye against both donor sides before trusting the less affected side.
    x,y = (e.current.value for e in eyes)
    u,v = (e.donor.value for e in eyes)
    dx = .68*_residual(x,u)+.32*_residual(x,v)
    dy = .68*_residual(y,v)+.32*_residual(y,u)
    high,low = max(dx,dy),min(dx,dy)
    if high<8:
        return None
    if high-low>=max(5,low*.42):
        j = int(dx<dy)
        other = eyes[1-j].current.value
        goal = (u+v)/2
        if min(signals[j][:2])<6:
            return None
        if (min(s[2] for s in signals)>.65 and _distance(goal)>4
                and low<=max(12,_distance(other)*.42)):
            if _distance(other-goal)<12 or np.dot(_unit(other),_unit(goal))>.88:
                goal = other*.82+goal*.18
            if _distance(goal-eyes[j].current.value)>7:
                return Proposal('peer',goal,(j==0,j==1))
        selected = Proposal(selected.kind,selected.goal,tuple(k==j and use
                              for k,use in enumerate(selected.apply)))
    if low>20 or not any(selected.apply):
        return None
    return selected

def propose(eyes,current,history):
    """Two sides of one face and reliable linked observations only."""
    if not pair(eyes):
        return None
    x,y = (e.current.value for e in eyes)
    u,v = (e.donor.value for e in eyes)
    gap = _distance(u-v)
    if gap>11:
        return None
    signals = [_affinity(e) for e in eyes]
    if all(d<6 or s<4.2 for d,s,_ in signals):
        return None
    others = [p for p in history if p is not None and p.kind!='weak' and p.score>=.48]
    choice = _vote(current,others,eyes)
    shade = (u+v)/2
    if min(s[2] for s in signals)>.76:
        choice = Pigment('match',shade,0.)
    if choice is None:
        return None
    keep = tuple(bool(_distance(e.current.value-choice.goal)>=5.5 and q[0]>=5.8 and q[1]>=4.1)
                 for e,q in zip(eyes,signals))
    if not any(keep):
        return None
    result = Proposal(choice.kind,choice.goal,keep)
    delta = _distance(x-y)
    smaller,larger = sorted((_distance(x),_distance(y)))
    if delta<8 or (np.dot(_unit(x),_unit(y))>.92 and smaller>=6):
        # Overrule an apparently coherent pair only with independent evidence
        # or a large saturation imbalance absent from the draft.
        agrees = (others and _distance(shade)>7.5 and gap<6
                  and min(_distance(c-choice.goal) for c in (x,y))>11
                  and min(_distance(p.goal-shade) for p in others)<10)
        if not agrees and (delta<14 or larger<1.38*max(.5,smaller)
                           or gap>6 or max(_distance(u),_distance(v))>10):
            return None
    elif not others:
        return _local(eyes,signals,result)
    return result


def _ramp(x,start,width):
    return np.clip((x-start)/width,0.,1.)


def _feather(eye):
    core = eye.iris>=.38
    dist = cv2.distanceTransform((~core).astype('uint8'),cv2.DIST_L2,5)
    radius = max(1,np.sqrt(core.sum()/np.pi))
    field = (_ramp(eye.heat,.27,.22)*_ramp(eye.lid,.64,.20)
             *(1-_ramp(dist/radius,.50,.29))*(eye.aperture>=.38))
    width = max(1,int(round(radius*.21)))*2+1
    size = (width,width)
    guide = eye.gray.astype('f')/255.
    # Guided filtering cannot expand the proposed footprint across the eyelid.
    mu = cv2.blur(guide,size)
    variance = np.maximum(0,cv2.blur(guide*guide,size)-mu*mu)
    mean = cv2.blur(field,size)
    a = (cv2.blur(guide*field,size)-mu*mean)/(variance+.005)
    b = mean-a*mu
    smooth = np.clip(cv2.blur(a,size)*guide+cv2.blur(b,size),0,1)
    return np.minimum(field*1.55,smooth*1.12).clip(0,1)


def tint(eye,goal,light):
    """Change chroma while keeping the original integer luma and all locks."""
    image = eye.image
    lum = ml.luma(image)
    source = _lab(image)
    old,l = source[:,:,1:],source[:,:,0]
    support = _feather(eye)
    scale = _ramp(l,3,23)*_ramp(97-l,0,26)
    base = _ramp(l,2,10)*_ramp(99-l,0,10)
    ambient = np.float32([0,-3.] if light=='night' else [0,0])
    color = (goal[None,None]+ambient*.33)*scale[:,:,None]
    features = (eye.iris>.52)&(l>10)&(l<83)
    sat = _distance(old)
    den = max(6,np.median(sat[features])) if features.any() else 10
    diff = np.clip((sat-den)*.52,-6.,9.)
    centered = l-(np.median(l[features]) if features.any() else 50)
    u,v = _unit(goal)
    texture = (_unit(goal)[None,None]*diff[:,:,None]
               +np.array([-v,u])[None,None]*np.clip(centered*.12,-4,5)[:,:,None])
    color += texture*scale[:,:,None]
    donor = _lab(eye.draft)[:,:,1:]
    strength = float(np.clip((_affinity(eye)[2]-.66)/.28,0,1))
    strength *= float(np.clip((12-_distance(eye.donor.value-goal))/10,0,1))
    color += (donor-color)*strength
    final = old+support[:,:,None]*.89*(color-old)
    desired = np.concatenate([l[:,:,None],old+base[:,:,None]*(final-old)],2)
    delta = cv2.cvtColor(desired.astype('f'),cv2.COLOR_LAB2RGB)*255-image
    active = ((~eye.lock)&(eye.gray>21)&(eye.gray<254)&(np.max(abs(delta),axis=2)>.72)
              &(support>0))
    out = image.copy()
    surface_tint.transport(out,lum,active,delta[active])
    if not np.array_equal(ml.luma(out),lum) or not np.array_equal(out[~active],image[~active]):
        raise ValueError('Изменились яркость или пиксели вне маски глаза')
    return out
