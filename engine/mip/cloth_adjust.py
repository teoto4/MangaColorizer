"""Calibrate known material interiors on a single decoded MOSS page. Leave all other pixels alone."""
import cv2
import numpy as np
from .wardrobe import check
from .cloth_colour import linear_lab
from .cloth_balance import aligned
from .moss_colour_regions import constraints
from . import cloth_atmosphere as settings

VERSION='moss-registered-item-1'


def rendered(source,lab,area):
    proposed=np.rint(cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)*255).clip(0,255).astype('uint8')
    valid=area&(np.abs(linear_lab(proposed)[:,:,0]-lab[:,:,0])<=.60)
    out=source.copy()
    out[valid]=proposed[valid]
    return out


def aperture(gray,metal,enclosing):
    """Infer an opening only if the material actually surrounds one closed, uniformly light hole."""
    check(gray.shape==metal.shape==enclosing.shape and gray.dtype==np.uint8 and
          metal.dtype==enclosing.dtype==bool and not (metal&enclosing).any())
    empty=np.zeros_like(metal)
    if not metal.any():
        return empty
    x,y,width,height=cv2.boundingRect(metal.astype('uint8'))
    if min(width,height)<19 or max(width,height)/min(width,height)>2.7:
        return empty
    count,labels,stats,_=cv2.connectedComponentsWithStats(np.uint8(~metal),connectivity=4)
    area=int(metal.sum())
    holes=[i for i in range(1,count) if .17*area<stats[i,4]<2.2*area
           and stats[i,0]>x and stats[i,1]>y and stats[i,0]+stats[i,2]<x+width
           and stats[i,1]+stats[i,3]<y+height]
    if len(holes)!=1:
        return empty
    hole=labels==holes[0]
    if np.percentile(gray[hole],15)<222 or (enclosing&hole).any():
        return empty
    radius=max(4,round(min(width,height)*.15))
    ring=metal|hole
    outside=(cv2.dilate(np.uint8(ring),np.ones((2*radius+1,)*2,np.uint8))>0)&~ring
    if not outside.any() or enclosing[outside].mean()<.68:
        return empty
    return hole


def item(gray,rgb,where,ref):
    """Apply a bounded offset from the same-work references, retaining within-material variation."""
    check(ref['material'] in ('skin','cloth') and gray.shape==where.shape==rgb.shape[:2] and where.dtype==bool and
          gray.dtype==rgb.dtype==np.uint8 and bool(where.any()))
    lab=linear_lab(rgb)
    base=np.median(lab[where],axis=0)
    target=np.array([ref['light'],*ref['ab']],'f')
    check(target.shape==(3,) and np.isfinite(target).all() and 0<=target[0]<=100 and np.linalg.norm(target[1:])<40)
    cloth=ref['material']=='cloth'
    light=lab[...,0]
    tone=linear_lab(cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB))[:,:,0]
    grey_median=np.median(tone[where])
    delta=np.clip(target-base,-24,24).astype('f')
    if cloth and abs(grey_median-target[0])<14:
        delta[0]=np.clip(target[0]-base[0],-26,26)
    else:
        delta[0]*=.12 if cloth else .73
    if not cloth:
        delta=np.clip(delta,[-11,-11,-11],[11,11,11]).astype('f')
    # If the hypotheses disagree on an already lively patch, do not erase it.
    if not cloth and (np.linalg.norm(base[1:])>21 or base[0]<38):
        return rgb.copy(),dict(pixels=0,reason='saturated_or_shadow')
    dist=cv2.distanceTransform(where.astype('uint8'),cv2.DIST_L2,3)
    amount=np.clip(.53+dist/3.,0,1)*np.clip((light-14.)/14,0,1)
    amount*=np.clip((gray.astype('f')-29.)/35.,0,1)
    amount*=np.clip((tone-grey_median+47.)/25.,0,1)*np.clip((grey_median+46.-tone)/25.,0,1)
    amount*=np.clip((light-base[0]+45.)/20.,0,1)*np.clip((base[0]+42.-light)/20.,0,1)
    d=np.linalg.norm(lab[...,1:]-base[1:],axis=-1)
    # Rare chroma outliers are attenuated only in a large, coherent, uniformly lit material.
    robust=np.zeros_like(lab)
    if cloth and np.median(d[where])<6:
        attenuation=np.clip((d-7)/np.maximum(d,1.),0,.88)*np.clip((43.-d)/15.,0,1)
        robust[...,1:]=(lab[...,1:]-base[1:])*attenuation[...,None]
    amount*=np.clip((45.-d)/14.,0,1)
    movement=(delta*(.947 if cloth else .88)-robust)*amount[...,None]
    lab[where]+=movement[where]
    out=rendered(rgb,lab,where&(amount>.03))
    return out,dict(pixels=int(np.any(out!=rgb,axis=2).sum()),initial=base.round(2).tolist(),
                    source_light=round(float(grey_median),3),target=target.round(3).tolist(),
                    change=delta.round(3).tolist())


def neutral_metal(rgb,detail):
    """Optional restrained metal hypothesis, without claiming that the metal is actually silver."""
    lab=linear_lab(rgb)
    light=lab[:,:,0]
    safe=detail&(light>14)&(light<95)
    if safe.sum()<192:
        return rgb.copy(),dict(pixels=0)
    chroma=np.linalg.norm(lab[safe,1:],axis=1)
    centre=np.median(lab[safe,1:],axis=0)
    # Retain plausible warm metal, neutrals and uncertain surfaces with multiple colours.
    coloured=chroma>7
    axis=lab[safe,1:][coloured]/np.maximum(chroma[coloured,None],1.)
    if (centre[1]>7 or np.median(chroma)<12 or len(axis)<128 or
            np.linalg.norm(axis.mean(0))<.945):
        return rgb.copy(),dict(pixels=0)
    strength=np.clip((light-12)/17.,0,1)*np.clip((98.-light)/15.,0,1)
    lab[safe,1:]*=(1.-.91*strength[safe,None])
    out=rendered(rgb,lab,safe)
    return out,dict(pixels=int(np.any(out!=rgb,axis=2).sum()),status='inferred',kind='neutral metal')


def adjust(gray,rgb,mask,detail,obs,scene=None,metal=False):
    """Scene consists of two background checks and the source fields, never the RGB target."""
    check(mask.shape==detail.shape==gray.shape and mask.dtype==detail.dtype==bool and
          not (mask&detail).any() and obs['loose'] and obs['key']==1)
    evidence=constraints(gray,np.uint8(mask),[obs])
    align=aligned(gray,rgb,mask)
    log=dict(alignment=align)
    labels=np.zeros_like(gray)
    if not evidence or align<.83:
        return rgb.copy(),labels,dict(log,pixels=0,reason='unsupported')
    inner=aperture(gray,detail,mask) if obs['material']=='skin' else np.zeros_like(mask)
    chosen=mask|inner
    result,log['material']=item(gray,rgb,chosen,obs)
    if not log['material']['pixels']:
        return rgb.copy(),labels,dict(log,pixels=0,reason='material_veto')
    labels[chosen]=1
    log['aperture']=int(inner.sum())
    if metal and inner.any() and detail.any() and aligned(gray,rgb,detail)>.84:
        result,log['object']=neutral_metal(result,detail)
        labels[detail]=2
    if scene:
        global_scores,local_scores,all_context,local_context=scene
        palette=settings.consensus(all_context,local_context)
        if palette:
            sides=settings.surround(gray,global_scores,local_scores,chosen,detail)
            result,log['surround']=settings.atmosphere(result,sides,palette)
            check(not (sides&(chosen|detail)).any())
            labels[sides]=3
    check(np.array_equal(result[labels==0],rgb[labels==0]))
    log['pixels']=int(np.any(result!=rgb,axis=2).sum())
    return result,labels,log
