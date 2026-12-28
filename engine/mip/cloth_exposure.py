"""Optional scan-limited light for a native MOSS output. No hue selection or redraw."""
import cv2
import numpy as np
from . import moss_light,cloth_colour
from .wardrobe import check

VERSION='moss-scan-light-1'


def risks(gray,y):
    # A directed stroke already present in the input must survive. Also check
    # weaker strokes that just barely pass the publication threshold.
    def slope(a):
        return cv2.Sobel(a,cv2.CV_32F,1,0),cv2.Sobel(a,cv2.CV_32F,0,1)
    gx,gy=slope(gray)
    bx,by=slope(y)
    norm=gx*gx+gy*gy
    strong=(norm>310.**2)&(gx*bx+gy*by>.46*norm)
    def lost(after):
        dx,dy=slope(after)
        return strong&(gx*dx+gy*dy<=.46*norm)
    return lost


def seams(before,after):
    bad=np.zeros(before.shape[:2],bool)
    for k in (0,1):
        m=np.diff(before,axis=k)
        n=np.diff(after,axis=k)
        flat=(np.abs(m[...,0])<1.6)&(m[...,1]**2+m[...,2]**2<1.1**2)
        y,x=np.where(flat&(n[...,1]**2+n[...,2]**2>2.1**2))
        bad[y,x]=True
        bad[y+(k==0),x+(k==1)]=True
    return bad


def apply(gray,rgb,block,*,before=None):
    """Raise RGB by identical integers only where a source midtone supports it.

    No painting new highlights, clipping, lowering shadows or consulting the colour
    reference. Attenuate locally near a broken contour, then fail closed.
    """
    check(gray.ndim==2 and gray.dtype==rgb.dtype==np.uint8 and rgb.shape==gray.shape+(3,)
          and block.shape==gray.shape and block.dtype==bool and gray.size<=4200000)
    zero=np.zeros_like(gray)
    note=dict(version=VERSION,pixels=0,limit=0.,passes=0)
    y=moss_light.luma(rgb)
    if before is not None:
        check(before.shape==rgb.shape and before.dtype==rgb.dtype and
              np.array_equal(moss_light.luma(before),y))
    sample=(y>56)&(y<218)&(gray>44)&(gray<243)&~block
    if sample.sum()<max(64,.012*gray.size):
        return rgb.copy(),zero,note
    gap=gray-y
    limit=round(float(np.clip(np.median(gap[sample])*.82,0,29)),3)
    note['limit']=limit
    if limit<3:
        return rgb.copy(),zero,note
    head=(255.-rgb.max(axis=2).astype('f'))*.48
    cap=np.minimum(head,np.clip((y-25)*.46,0,limit))
    target=np.minimum(cap,np.maximum(0,gap*.65))
    target[gray<=32]=0
    protect=block.copy()
    lost=risks(gray,y)
    original=cloth_colour.linear_lab(rgb)
    previous=cloth_colour.linear_lab(before) if before is not None and before is not rgb else None
    for i in range(7):
        note['passes']=i+1
        limit_map=cv2.distanceTransform((~protect).astype('u1'),cv2.DIST_L2,3)
        delta=np.uint8(np.rint(target*np.minimum(1,limit_map/6.)))
        out=rgb+delta[...,None]
        danger=lost(moss_light.luma(out))
        target_lab=cloth_colour.linear_lab(out)
        danger|=seams(original,target_lab)
        if previous is not None:
            danger|=seams(previous,target_lab)
        if not danger.any():
            break
        protect|=cv2.dilate(np.uint8(danger),np.ones((3+2*i,)*2,np.uint8))>0
    else:
        return rgb.copy(),zero,dict(note,rollback=True)
    check(not delta[block].any() and not delta[gray<=32].any() and not np.any(out<rgb)
          and not np.any((delta>0)&(delta>gap)))
    note.update(pixels=int(np.count_nonzero(delta)),max_shift=int(delta.max()))
    return out,delta,note
