"""Independent, reversible material check over the original scan, without colour generation."""
import numpy as np
import cv2
from . import wardrobe as w,cloth_memory as cm,cloth_colour as cc

VERSION='moss-material-second-view-1'
THRESHOLD=.13
PAIR=(1,3)


def detail_vote(gray,local,ids,stats):
    """Use a shared decision inside ink contours, with a veto from local evidence."""
    area=stats[:,4]
    value=cv2.resize(local,gray.shape[::-1],interpolation=cv2.INTER_LINEAR)
    means=cm.average(value,ids,area)
    opposite=value.argmax(2)!=means.argmax(1)[ids]
    trusted=w.confidence(value)
    bad=opposite&(trusted>.24)
    rejected=np.bincount(ids.ravel(),weights=bad.ravel(),minlength=len(area))/np.maximum(area,1)
    amount=np.clip((w.confidence(means)-.04)/.21,0,1)*np.clip((area-65)/800.,0,1)
    amount*=np.clip((.27-rejected)/.21,0,1)
    amount[(area>gray.size*.27)]=0
    amount[0]=0
    strength=amount.astype('f')[ids]
    strength[opposite]*=np.clip((.53-trusted[opposite])/.31,0,1)
    value+=.86*(means[ids]-value)*strength[...,None]
    return value


def preview(gray,baseline,detail):
    """Existing whole-page interpretation + the detail view. Count global context only once."""
    w.check(gray.dtype==np.uint8 and gray.ndim==2 and all(
        a.ndim==3 and a.shape[-1]==4 and np.isfinite(a).all() for a in (baseline,detail)))
    current,ids,stats,_=cc.components(gray,baseline,screen=True)
    crop=detail_vote(gray,detail,ids,stats)
    return current,(current+crop)*.5,ids,stats


def evidence(current,proposed):
    """Signed opinion for a skin/textile conflict. Hair and objects are never switched."""
    w.check(current.shape==proposed.shape and current.shape[-1]==4 and
            np.isfinite(current).all() and np.isfinite(proposed).all())
    old=current.argmax(-1)
    new=proposed.argmax(-1)
    change=(np.isin(old,PAIR)&np.isin(new,PAIR)&(old!=new)&(w.confidence(proposed)>=THRESHOLD))
    return np.where(change,new,0).astype('uint8')


def protected(current,proposed):
    accept=evidence(current,proposed)>0
    return np.where(accept[...,None],proposed,current)


def policy(y,current,proposed):
    prev=current.argmax(1)
    next_=proposed.argmax(1)
    modify=evidence(current,proposed)>0
    return dict(changes=int(modify.sum()),fixed=int((modify&(next_==y)).sum()),
                lost=int((modify&(prev==y)).sum()),unknown=int((modify&(prev!=y)&(next_!=y)).sum()))
