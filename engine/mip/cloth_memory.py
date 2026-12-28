"""Read one scene at a time from the original lines. No generators or edited images."""
import cv2
import numpy as np
from .wardrobe import check,confidence

VERSION='moss-cloth-memory-1'


def related(src,tgt):
    """Unambiguous neighbouring scans from the same volume only. Prevent self votes."""
    return (src['book']==tgt['book'] and 0<abs(src['position']-tgt['position'])<=2
            and src['sha256']!=tgt['sha256'])


def inspect_field(tokens,scores):
    check(tokens.shape[:2]==scores.shape[:2] and scores.ndim==3 and scores.shape[2]==4 and
          tokens.ndim==3 and max(scores.shape[:2])<=96 and np.isfinite(tokens).all() and
          np.isfinite(scores).all())
    return tokens.reshape(-1,tokens.shape[2]),scores.reshape(-1,4)


def match(source,target):
    """Match the current drawing to a neighbour. Reject inconsistent reverse matches."""
    a,x=inspect_field(*source)
    b,y=inspect_field(*target)
    check(a.shape[-1]==b.shape[-1])
    sim=a @ b.T
    index=sim.argmax(1)
    reverse=sim.argmax(0)[index]
    best=sim[np.arange(len(x)),index]
    # Similar repeated patches can return to a nearby token, not just the same one.
    w=source[1].shape[1]
    here=np.arange(len(x))
    delta=np.hypot((here%w)-(reverse%w),(here//w)-(reverse//w))
    same=(x.argmax(1)==x[reverse].argmax(1))
    near=(delta<=2.6)|((delta<=5)&same)
    aligned=y[index]
    support=confidence(aligned)
    trust=near*np.clip((best-.46)/.28,0,1)*np.clip((support-.19)/.39,0,1)
    return index,best,trust.astype('f')


def memory(page,source,neighbours):
    """Aggregate only source evidence. A contradictory previous costume cannot overrule ink."""
    _,v=inspect_field(*source)
    logits=np.zeros_like(v)
    counts=np.zeros(len(v),np.float32)
    evidence=np.zeros((len(v),4),np.float32)
    stats=[]
    seen=set()
    for other,field in neighbours:
        if not related(page,other) or other['sha256'] in seen:
            continue
        seen.add(other['sha256'])
        idx,sim,trust=match(source,field)
        near=abs(page['position']-other['position'])==1
        trust*=1. if near else .65
        donor=field[1].reshape(-1,4)[idx]
        # Never pass another individual's hair or background as a body prior.
        material=np.isin(donor.argmax(1),(1,3))
        trust*=material
        logits+=donor*trust[:,None]
        counts+=trust
        evidence[np.arange(len(v)),donor.argmax(1)]+=trust
        stats.append(dict(position=other['position'],anchors=int(np.count_nonzero(trust>.35))))
    total=np.maximum(counts,.001)
    agreement=np.max(evidence,axis=1)/total
    match_class=evidence.argmax(1)
    contrary=v.argmax(1)!=match_class
    local=confidence(v)
    amount=.48*np.clip(counts/1.35,0,1)*np.clip((agreement-.65)/.30,0,1)
    amount*=np.isin(v.argmax(1),(1,3))
    amount*=np.where(contrary,np.clip((.34-local)/.27,0,1),1)
    # A single weak contact does not justify a material change.
    amount[contrary&(counts<.90)]=0
    mixed=v+(logits/total[:,None]-v)*amount[:,None]
    return (mixed.reshape(source[1].shape).astype('f'),
            dict(neighbours=stats,votes=int((amount>.01).sum()),switches=int((mixed.argmax(1)!=v.argmax(1)).sum())))


def screen_structure(gray):
    """Suppress dense isolated dots for component boundaries only. Never return this to a renderer."""
    check(gray.ndim==2 and gray.dtype==np.uint8)
    smooth=cv2.GaussianBlur(gray,(0,0),.82)
    kernel=np.ones((9,9),np.uint8)
    def ridge(x):
        return cv2.morphologyEx(x,cv2.MORPH_CLOSE,kernel)-x
    loose=(ridge(gray)>=36)&(ridge(smooth)<29)&(smooth>41)
    density=cv2.boxFilter(loose.astype('f'),-1,(35,35))
    thick=cv2.dilate(np.uint8(density>.18),np.ones((15,15),np.uint8))
    return np.where(thick,smooth,gray)


def zones(gray):
    check(gray.ndim==2 and gray.dtype==np.uint8)
    q=int(max(2,min(6,round(max(gray.shape)/380))))
    ridge=cv2.morphologyEx(gray,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))-gray
    line=(gray<42)|(ridge>=36)
    nib=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(q*2+1,)*2)
    closed=cv2.morphologyEx(line.astype('uint8'),cv2.MORPH_CLOSE,nib)
    _,ids,stats,_=cv2.connectedComponentsWithStats(1-closed,connectivity=4)
    return ids,stats


def average(values,ids,areas):
    out=[]
    for i in range(values.shape[2]):
        summation=np.bincount(ids.ravel(),weights=values[...,i].ravel(),minlength=len(areas))
        out.append((summation/np.maximum(areas,1)).astype('f'))
    return np.stack(out,axis=-1)


def resolve(gray,grid,screen=False):
    """One vote per unbroken area, with local veto on a clearly different object."""
    check(grid.ndim==3 and grid.shape[-1]==4 and np.isfinite(grid).all())
    h,w=gray.shape
    values=cv2.resize(grid,(w,h),interpolation=cv2.INTER_LINEAR)
    ids,stats=zones(screen_structure(gray) if screen else gray)
    areas=stats[:,4]
    means=average(values,ids,areas)
    priors=means.argmax(1)
    density=confidence(means)
    size=np.clip((areas-56)/max(500,.0006*h*w),0.,1.)
    # Do not let a large open region containing the background fill an entire page.
    size*=np.clip((.53-areas/gray.size)/.23,0,1)
    weights=.91*np.clip((density-.018)/.175,0,1)*size
    weights[0]=0
    weights[priors==0]*=.50
    change=values.argmax(2)!=priors[ids]
    trusted=confidence(values)
    weight=weights.astype('f')[ids]
    conflict=change&(trusted>.21)
    weight[conflict]*=np.clip(1.0-(trusted[conflict]-.21)/.52,0,1)
    # In a closed area with a strong majority use a common interpretation.
    mixed=values+(means[ids]-values)*weight[...,None]
    return mixed,ids,stats


def choose(mixed,low=.19):
    """Four labels and confidence. Uncertain pixels stay unassigned."""
    strength=confidence(mixed)
    label=np.argmax(mixed,axis=-1).astype('uint8')
    label[strength<low]=0
    return label,strength
