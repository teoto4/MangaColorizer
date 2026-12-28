"""Calibrate recurring fabric hues in a decoded MOSS output. No re-drawing, source overlay or training."""
from collections import defaultdict

import cv2
import numpy as np
from .wardrobe import check
from .cloth_colour import linear_lab

VERSION='moss-fabric-balance-1'


def aligned(gray,rgb,mask):
    """Check contours surrounding the proposed edit, including displaced same-size images."""
    check(gray.shape==mask.shape and rgb.shape==gray.shape+(3,) and gray.dtype==rgb.dtype==np.uint8)
    def ink(x):
        return cv2.Canny(cv2.GaussianBlur(x,(5,5),1),55,125)
    y=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    near=cv2.dilate(mask.astype('uint8'),np.ones((23,23),np.uint8))>0
    edge=(ink(gray)>0)&near
    other=cv2.dilate(ink(y),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0
    count=int(edge.sum())
    if count<60:
        return 0.
    return round(float(other[edge].mean()),5)


def unique_key(book,track,ab):
    check(book and int(track)>0 and len(ab)==2 and np.isfinite(ab).all() and np.linalg.norm(ab)<40)
    return book,int(track),tuple(round(float(c),3) for c in ab)


def observe(rgb,mask,ab):
    """Measure a compact, already coloured area. Do not assign a colour to an unknown surface."""
    check(rgb.ndim==3 and rgb.shape[2]==3 and rgb.dtype==np.uint8 and mask.dtype==bool
          and mask.shape==rgb.shape[:2] and len(ab)==2 and np.isfinite(ab).all())
    goal=np.float32(ab)
    radius=float(np.linalg.norm(goal))
    if mask.sum()<2304 or not 8<=radius<40:
        return None
    samples=linear_lab(rgb[mask].reshape(1,-1,3))[0]
    good=(samples[:,0]>18)&(samples[:,0]<95)&(np.linalg.norm(samples[:,1:],axis=-1)>5)
    if int(good.sum())<max(1024,.53*len(samples)):
        return None
    cloud=samples[good,1:]
    centre=np.median(cloud,axis=0)
    distance=np.linalg.norm(cloud-centre,axis=1)
    length=float(np.linalg.norm(centre))
    spread=float(np.median(distance))
    if length<8 or length>48 or spread>min(.45*length,9):
        return None
    delta=np.arctan2(goal[1],goal[0])-np.arctan2(centre[1],centre[0])
    angle=float(np.arctan2(np.sin(delta),np.cos(delta)))
    if abs(angle)>np.deg2rad(48):
        return None
    return dict(angle=angle,chroma=length,centre=[float(x) for x in centre],spread=spread)


def consensus(records):
    """One vote per page per track and appearance. Every vote must have its own colour evidence."""
    counts=defaultdict(lambda:defaultdict(list))
    for k,page,v in records:
        if v:
            counts[k][page].append(v['chroma'])
    goals={}
    for k,buckets in counts.items():
        if len(buckets)<3:
            continue
        measured=[np.median(items) for items in buckets.values()]
        tone=np.float32(k[-1])
        radius=float(np.linalg.norm(tone))
        median=float(np.median(measured))
        if not .48*radius<=median<=2.1*radius:
            continue
        # Treat both book observations and artist palette as priors on vividness.
        goals[k]=dict(chroma=float(np.sqrt(median*radius)),pages=len(buckets),median=median)
    return goals


def correct(rgb,mask,obs,goal):
    """Rotate a*,b* together to preserve the local variation. Keep L* and protect the boundary."""
    check(goal['pages']>=3 and bool(obs) and mask.dtype==bool and rgb.dtype==np.uint8
          and rgb.shape==mask.shape+(3,) and 0<goal['chroma']<50)
    start=linear_lab(rgb)
    a=start[...,1:]
    length=obs['chroma']
    theta=obs['angle']
    check(8<=length<=48 and abs(theta)<=np.deg2rad(48) and mask.any())
    gain=float(np.clip((goal['chroma']/length)**.94,.76,1.23))
    cs,sn=np.cos(theta),np.sin(theta)
    change=np.float32([[cs,sn],[-sn,cs]])*gain
    norm=np.linalg.norm(a,axis=-1)
    difference=np.linalg.norm(a-np.float32(obs['centre']),axis=-1)
    distance=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,3)
    agree=np.exp(-np.power(difference/max(20,length*.85),4.))
    light=start[...,0]
    chan=np.clip((light-19.)/13,0,1)*np.clip((96.-light)/10,0,1)*np.clip((norm-4)/8.,0,1)
    coverage=np.clip(.33+distance/2.5,0,1)
    # Hue agreement vetoes skin, paper, ink or an unrelated item hidden inside a predicted box.
    cosine=(a@np.float32(obs['centre']))/(length*np.maximum(norm,1.))
    quality=np.clip((cosine-.58)/.28,0,1)
    weight=mask*agree*coverage*chan*quality*.97
    active=weight>.01
    out=rgb.copy()
    if not active.any():
        return out,dict(pixels=0,gain=gain)
    src=start[active]
    aim=src.copy()
    aim[:,1:]+=weight[active,None]*(src[:,1:]@change-src[:,1:])
    candidate=np.uint8(np.rint(cv2.cvtColor(aim[None],cv2.COLOR_LAB2RGB)[0]*255).clip(0,255))
    # Reject clipping and changes to perceived luminance instead of flattening highlights.
    result=linear_lab(candidate[None])[0]
    valid=np.abs(result[:,0]-src[:,0])<=.58
    candidate[~valid]=out[active][~valid]
    out[active]=candidate
    changed=np.any(out!=rgb,axis=2)
    check(not np.any(changed&~mask))
    return out,dict(pixels=int(changed.sum()),gain=round(gain,6),
                    degrees=round(float(np.degrees(theta)),5),clipped=int((~valid).sum()))
