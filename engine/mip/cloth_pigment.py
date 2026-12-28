"""Paper-derived pigment curves. Collect statistics from verified coloured prints only."""
import cv2
import numpy as np
from . import cloth_colour as colour,cloth_tones as tones,wardrobe
from .wardrobe import check

VERSION='print-swatch-2'
LEVELS=tones.LEVELS
size=len(LEVELS)


def unit(x):
    return np.clip(x,0.,1.)


def observe(rgb,tokens,scores):
    """One vote per page for common, vivid and accent colours at equal lightness."""
    check(rgb.dtype==np.uint8 and scores.shape==tokens.shape[:2]+(4,) and np.isfinite(scores).all())
    vec,weight,values=tones.observations(rgb,tokens)
    check(np.max(np.abs(np.linalg.norm(vec,axis=1)-1))<.015)
    lab=colour.linear_lab(rgb[2::5,2::5])
    grid=cv2.resize(scores,lab.shape[1::-1])
    material=np.argmax(grid,axis=-1)
    reliable=wardrobe.confidence(grid)>.14
    l,a,b=cv2.split(lab)
    c=np.hypot(a,b)
    ok=reliable&(l>12)&(l<96)&(c>3)&(c<49)
    table=np.zeros((4,size,6),'f')
    for kind in range(4):
        eligible=ok&(material==kind)
        if kind==1:
            eligible&=(a>2)&(b>-9)&(b<a*2.35)
        for k,level in enumerate(LEVELS):
            m=eligible&(np.abs(l-level)<10)
            count=int(m.sum())
            if count<60:
                continue
            table[kind,k]=[min(count/800.,1.),np.median(a[m]),np.median(b[m]),
                           *np.percentile(c[m],[50,76,92])]
    return (vec,weight,values,table)


def assemble(items):
    check(4<=len(items)<=128)
    table=np.stack([r[3] for r in items])
    curves=np.empty(table.shape[1:],'f')
    for i in range(4):
        for j in range(size):
            group=table[:,i,j]
            ok=group[:,0]>.0
            if ok.sum()<3:
                curves[i,j]=0
            else:
                curves[i,j]=np.median(group[ok],axis=0)
                curves[i,j,0]=min(1.,group[ok,0].sum()/4)
    raw=[np.concatenate(col)for col in zip(*[x[:3]for x in items])]
    model=dict(vectors=raw[0].astype('f2'),support=raw[1],values=raw[2],curves=curves,
               cuts=np.cumsum([0]+[len(x[0]) for x in items],dtype='i4'))
    validate(model)
    return model


def validate(model):
    check(set(model)=={'curves','vectors','support','values','cuts'})
    n=len(model['vectors'])
    cuts=model['cuts']
    check(model['vectors'].shape==(n,768) and model['support'].shape==(n,size) and
          model['values'].shape==(n,size,3) and model['curves'].shape==(4,size,6) and
          5<=len(cuts)<=129 and cuts.ndim==1 and cuts.dtype==np.int32 and cuts[0]==0 and cuts[-1]==n and
          np.all((np.diff(cuts)>0)&(np.diff(cuts)<=6400)))
    for k,data in model.items():
        check(np.isfinite(data).all())
        if k!='cuts':
            check(data.dtype==(np.float16 if k=='vectors' else np.float32) and np.max(np.abs(data))<64)
    check(np.all((model['support']>=0)&(model['support']<=1)))


def neighbours(model,tokens):
    """One best match per source page. Estimate the local colour, spread and consensus."""
    check(tokens.ndim==3 and tokens.shape[2]==768 and max(tokens.shape[:2])<=80 and np.isfinite(tokens).all())
    query=tokens.reshape(-1,768).astype('f')
    check(np.max(np.abs(np.linalg.norm(query,axis=1)-1))<.015)
    cuts=model['cuts']
    out=[]
    for start in range(0,len(query),512):
        q=query[start:start+512]
        score=[]
        ids=[]
        for i,j in zip(cuts[:-1],cuts[1:]):
            sim=q@model['vectors'][i:j].astype('f').T
            ix=np.argmax(sim,axis=1)
            score.append(sim[np.arange(len(q)),ix])
            ids.append(i+ix)
        score=np.stack(score,axis=1)
        ids=np.stack(ids,axis=1)
        idx=np.argsort(-score,axis=1,kind='stable')[:,:6]
        best=np.take_along_axis(score,idx,axis=1)
        ids=np.take_along_axis(ids,idx,axis=1)
        values=model['values'][ids]
        w=model['support'][ids]*np.exp((best-best[:,0:1])*12)[:,:,None]
        sw=w.sum(1)
        prob=w/(.0001+sw[:,None,:])
        avg=(prob[...,None]*values).sum(1)
        spread=np.sqrt(np.maximum(0,(prob*np.sum((values[:,:,:,:2]-avg[:,None,:,:2])**2,axis=-1)).sum(1)))
        trust=unit((best[:,:1]-.37)/.28)*unit(sw/1.1)*unit((16.-spread)/12.)
        out.append(np.concatenate([avg,trust[:,:,None]],axis=2))
    return np.concatenate(out).reshape(*tokens.shape[:2],size,4)


def interpolate(field,levels,active):
    """Interpolate at native pixels, with no resize of the original or output."""
    y,x=np.where(active)
    l=levels[y,x]
    anchors=np.float32(LEVELS)
    band=np.clip(np.searchsorted(anchors,l)-1,0,size-2)
    t=unit((l-anchors[band])/(anchors[band+1]-anchors[band]))
    local=np.zeros((len(y),4),'f')
    for j in range(size):
        ids=np.flatnonzero((band==j)|(band+1==j))
        if not len(ids):
            continue
        planes=cv2.resize(field[:,:,j],levels.shape[::-1])
        local[ids]+=planes[y[ids],x[ids]]*np.where(band[ids]==j,1-t[ids],t[ids])[:,None]
    return local,band,t


def direction(current,before,local,curve,evidence,focus):
    """Move towards the printed hue on the colour circle. Do not mix complementary pigments."""
    c=np.linalg.norm(current,axis=1)
    raw=np.linalg.norm(before,axis=1)
    a,b=current.T
    z=local[:,:2]
    amp=np.linalg.norm(z,axis=1)
    named=local[:,3]*unit((amp-1.6)/5)*unit((amp/(.1+local[:,2])-.27)/.49)
    swatch=curve[:,1:3]
    med,bright,peak=curve[:,3],curve[:,4],curve[:,5]
    warm=unit((a-1)/5)*unit((b+9)/8)*unit((1.8*a+4.-b)/7)
    body=unit((evidence[:,1]-.02)/.30)*unit((evidence[:,1]-np.max(evidence[:,[0,2,3]],axis=1)+.08)/.22)
    skin=warm*body
    accent=focus*skin
    ratio=(current*before).sum(1)/np.maximum(.1,c*raw)
    preserve=unit((ratio-.60)/.34)*unit((c-2.)/6.)
    restore=np.maximum(0,np.minimum(raw-c,4.5))*preserve
    ref=unit((z[:,0]-1)/3)*unit((z[:,1]+8)/4)*named*.62
    target=swatch+(z-swatch)*ref[:,None]
    dot=(z*current).sum(1)/np.maximum(.1,amp*c)
    # Continuous directional change even at the hue wrap point.
    tangent=(z[:,1]*a-z[:,0]*b)/np.maximum(.1,amp*c)
    trace=(target[:,1]*a-target[:,0]*b)/np.maximum(.1,np.linalg.norm(target,axis=1)*c)
    local_trust=named*unit((c-1.7)/3)
    pull=skin*(.72-.22*unit((c-13)/12))
    delta=np.clip(trace*pull,-.32,.32)
    # A vivid object already has a hue. Other books only contribute a saturation scale.
    colour_lock=unit((c-9.)/8.)
    textile=unit((evidence[:,3]+.05)/.34)
    bg=(.92-.37*body-.30*textile)*(1.-.9*colour_lock*textile)
    bg*=1-.76*unit((c-14.)/8.)*unit((-b-3)/6)
    delta+=np.clip(tangent*local_trust*bg,-.48,.48)*(1.-skin)
    desired=med+.22*(bright-med)
    desired+=named*.35*np.clip(local[:,2]-med,-5.,7.)
    desired+=accent*(peak-med)*.86
    adjustment=skin*np.clip((desired-c)*.72,-.75,7.)
    breath=unit((c-2.5)/6)*unit((32-c)/10)*curve[:,0]
    outside=breath*np.clip((bright-c)*.26,0,2.1)
    pop=np.maximum(restore*.87,adjustment+(1.-skin)*outside)
    local_colour=unit((amp-2)/4)*named*unit((3.+dot)/3.)
    over=unit((c-local[:,2])/7)*unit((c-med+2)/7)*unit((c-6.)/7.)
    movement=pop*(1.-over*(1-accent))-2.8*over*local_colour*(1-accent)
    keep=unit((c-12)/9)*unit((textile+body-.32)/.62)
    keep*=.68
    movement+=np.maximum(0,restore*accent-movement)*np.maximum(keep,unit(accent*3))
    amount=unit((c-1.6)/4)*(1.0-unit((c-32)/10))
    movement=amount*np.clip(movement,-3,7)
    angle=np.arctan2(b,a)+delta*1.22
    return np.stack((np.cos(angle),np.sin(angle)),axis=1)*(c+movement)[:,None]


def grade(g,render,raw,scores,neighbours,curves,block,focus,peaks=None):
    """Reuse only existing pigment. The two networks see the uncoloured drawing."""
    from . import cloth_piece_blend as blend, cloth_raster as ra, cloth_focus
    check(g.dtype==render.dtype==raw.dtype==np.uint8 and g.ndim==2 and g.size<=4200000 and
          raw.shape==render.shape==g.shape+(3,) and block.shape==focus.shape==g.shape and
          block.dtype==bool and scores.ndim==3 and scores.shape[-1]==4 and np.isfinite(scores).all()
          and neighbours.shape==scores.shape[:2]+(size,4) and np.isfinite(neighbours).all()
          and curves.shape==(4,size,6) and np.isfinite(curves).all() and
          np.all((0<=focus)&(focus<=1)))
    labs=colour.linear_lab(render)
    l,a,b=cv2.split(labs)
    c=np.hypot(a,b)
    valid=(~block)&(g>30)&(g<248)&(l>10)&(l<96)&(c>1.5)&(c<46)
    shadow_map=cloth_focus.shadow(g,labs,cv2.resize(scores,g.shape[::-1]),focus,block)
    valid|=(shadow_map>0)&(g>18)&(g<248)&(l>6)&(l<96)&(c<46)
    if not valid.any():
        return render.copy(),dict(initial=0,reverted=0,shadow=0)
    local,band,t=interpolate(neighbours,l,valid)
    vote=cv2.resize(scores,g.shape[::-1])[valid]
    weights=np.exp((vote-np.max(vote,axis=1,keepdims=True))*8.)
    weights/=weights.sum(1,keepdims=True)
    curve=np.zeros((len(vote),6),'f')
    for j in range(4):
        curve+=(curves[j,band]*(1-t[:,None])+curves[j,band+1]*t[:,None])*weights[:,j,None]
    input_ab=labs[valid,1:]
    raw_ab=colour.linear_lab(raw[valid][None])[0,:,1:]
    new=direction(input_ab,raw_ab,local,curve,vote,focus[valid])
    if peaks is not None:
        # A consensus of two separate prints can restore a richer local accent.
        # Never use the label to choose a hue. Bright reflections keep their original colour.
        check(peaks.shape==g.shape and np.all((0<=peaks)&(peaks<=49)))
        pos=(focus[valid]>0)&(peaks[valid]>0)
        if np.any(pos):
            developed=new[pos]
            value=np.linalg.norm(developed,axis=1)
            strength=focus[valid][pos]*unit((vote[pos,1]-.08)/.25)*unit((input_ab[pos,0]-4)/6)
            strength*=unit((input_ab[pos,1]+10)/7)*unit((83-l[valid][pos])/17)
            gain=strength*np.clip((peaks[valid][pos]-value)*.60,0,4.2)
            new[pos]=developed*(1.+gain/np.maximum(value,1.))[:,None]
    relief=shadow_map[valid]
    if np.any(relief):
        # Deep shadows retain local redness and texture. Borrow a muted warm component from the print.
        expected=np.clip(curve[:,2],0,9)
        new[:,1]+=relief*np.clip(expected-new[:,1],0,24)*.99
        new[:,0]+=relief*unit((26-new[:,0])/10)*3.7
    taper=unit((g.astype('f')-30)/36)*unit((248.-g)/21)*unit((l-10)/13)*unit((96-l)/8)
    distance=cv2.distanceTransform(np.uint8(~block),cv2.DIST_L2,3)
    taper*=unit(distance/5.)
    taper=np.maximum(taper,unit(shadow_map*1.35)*unit((g.astype('f')-18)/13)*unit((l-6)/5)*unit(distance/1.8))
    change=(new-input_ab)*taper[valid,None]
    # Smooth the correction at fine detail scale only. No spatial filtering of source pixels.
    delta=np.zeros(g.shape+(2,),dtype='f')
    delta[valid]=change
    smoothed=cv2.GaussianBlur(delta,(0,0),1.25)
    delta=smoothed+(delta-smoothed)*shadow_map[:,:,None]*.88
    target=input_ab+delta[valid]
    result=render.copy()
    result[valid]=ra._project(render[valid],target)
    # Keep memory bounded when constructing the connectivity graph for a full book page.
    del local,band,t,vote,weights,curve,input_ab,raw_ab,new,taper,change,delta,target,smoothed
    # Shorten isolated colour displacements first. On an almost uniform area,
    # a single hard veto would otherwise roll back the entire connected surface.
    out,initial=tones.seams(render,result)
    stats=dict(initial=initial,reverted=0,local_retry=False)
    if initial and np.array_equal(out,render) and not np.array_equal(result,render):
        out,stats=blend.settle(render,result,valid,blend.coherent(labs))
        stats['local_retry']=True
    stats['shadow']=int(np.count_nonzero(relief>.45))
    return out,stats
