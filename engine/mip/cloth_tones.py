"""Learn an author's hue at fixed lightness from verified print features.

A tiny, separate readout of frozen drawing embeddings. No image, identity,
palette from another volume or old render is stored with the projection.
"""
import cv2
import numpy as np
from . import cloth_colour as colour,moss_light,press_light,wardrobe
from .wardrobe import check

VERSION='moss-author-colour-readout-1'
LEVELS=(24,46,62,78,91)
STRENGTH=.75
MARK=14


def observations(rgb,tokens):
    """Five lightness bands per cell. White paper and deep ink are not pigment examples."""
    check(rgb.ndim==3 and rgb.shape[2]==3 and rgb.dtype==np.uint8)
    check(tokens.ndim==3 and tokens.shape[2]==768 and np.isfinite(tokens).all())
    rows,cols=tokens.shape[:2]
    check(2<=min(rows,cols) and max(rows,cols)<=80)
    reduced=cv2.resize(rgb,(cols*10,rows*10),interpolation=cv2.INTER_AREA)
    cells=colour.linear_lab(reduced).reshape(rows,10,cols,10,3).transpose(0,2,1,3,4).reshape(-1,100,3)
    light=cells[:,:,0]
    ab=cells[:,:,1:]
    chroma=np.linalg.norm(ab,axis=-1)
    valid=(light>12)&(light<96)&(chroma<46)
    weights=np.clip(1.-np.abs(light[...,None]-np.float32(LEVELS))/22,0,1)*valid[...,None]
    n=weights.sum(1)
    pigment=np.concatenate([ab,chroma[...,None]],2)
    values=(weights.transpose(0,2,1)@pigment)/(n[...,None]+.01)
    reliability=np.clip(n/34,0,1)**.6
    reliability[n<3]=0
    return tokens.reshape(-1,768),reliability.astype('f'),values.astype('f')


def estimate(examples):
    """Weighted ridge. Predict hue vector and its length separately to detect colour cancellation."""
    original,weight,target=[np.concatenate(group) for group in zip(*examples)]
    check(original.ndim==2 and original.shape[1]==768 and weight.shape==(len(original),len(LEVELS))
          and target.shape==weight.shape+(3,) and np.isfinite(original).all()
          and np.isfinite(weight).all() and np.isfinite(target).all()
          and weight.min()>=0 and weight.max()<=1 and weight.sum(0).min()>50)
    x=np.concatenate([original,np.full((len(original),1),.2,'f')],1)
    reg=np.eye(x.shape[1],dtype='f')*max(1.,x.shape[0]/8000.)
    result=[]
    for j in range(len(LEVELS)):
        left=x.T*weight[:,j]
        result.append(np.linalg.solve(left@x+reg,left@target[:,j]))
    return np.stack(result,axis=1)


def validate(model):
    check(model.shape==(3,769,len(LEVELS),3) and model.dtype==np.float32 and np.isfinite(model).all()
          and abs(model).max()<256)


def fit(examples):
    check(len(examples)>=10)
    model=np.stack([estimate(group) for group in (examples,examples[::2],examples[1::2])])
    validate(model)
    return model


def maps(model,tokens):
    validate(model)
    check(tokens.ndim==3 and tokens.shape[2]==768 and 2<=min(tokens.shape[:2])
          and max(tokens.shape[:2])<=80 and np.isfinite(tokens).all())
    check((abs(np.linalg.norm(tokens,axis=2)-1)<.015).all())
    x=tokens.reshape(-1,768)
    values=[]
    for group in model:
        z=x@group[:-1].reshape(768,-1)+group[-1].reshape(1,-1)*.2
        values.append(z.reshape(*tokens.shape[:2],len(LEVELS),3))
    return np.concatenate(values,axis=3).astype('f')


def lookup(field,light,active):
    """Sample predictions on the native target grid. Never resize either original or render."""
    h,w=light.shape
    check(field.shape[2:]==(len(LEVELS),9) and light.shape==active.shape and active.dtype==bool)
    y,x=np.where(active)
    level=light[active]
    bins=np.float32(LEVELS)
    segment=np.clip(np.searchsorted(bins,level)-1,0,len(bins)-2)
    t=np.clip((level-bins[segment])/(bins[segment+1]-bins[segment]),0,1)[:,None]
    result=np.zeros((len(y),9),'f')
    for j in range(len(bins)):
        idx=np.where((segment==j)|(segment+1==j))[0]
        if len(idx):
            weight=np.where(segment[idx,None]==j,1-t[idx],t[idx])
            image=cv2.resize(field[:,:,j],(w,h))
            result[idx]+=image[y[idx],x[idx]]*weight
            del image
    return result


def strength(value):
    return np.clip(value,0.,1.)


def hues(old,forecast):
    """Use a bounded angular correction only when independent partitions agree."""
    check(old.ndim==2 and old.shape[1]==2 and forecast.shape==(len(old),9))
    source=np.linalg.norm(old,axis=1)
    start=np.arctan2(old[:,1],old[:,0])
    ab=forecast[:,:2]
    radius=np.linalg.norm(ab,axis=1)
    density=np.clip(forecast[:,2],0,27)
    direction=np.arctan2(ab[:,1],ab[:,0])
    disagreement=np.linalg.norm(forecast[:,3:5]-forecast[:,6:8],axis=1)
    stable=strength((15.-disagreement)/10)
    trust=strength((radius-2)/6)*strength((radius/np.maximum(density,5)-.30)/.52)
    angle=(direction-start+np.pi)%(2*np.pi)-np.pi
    amp=STRENGTH*trust*stable*(1.-strength((source-3)/6)*strength((np.abs(angle)-1.)/.9))
    arc=np.clip(angle*amp,-.57,.57)
    length=source+np.clip(density-source,-np.minimum(.15*source,4.),7.)*amp
    proposal=np.stack([np.cos(start+arc),np.sin(start+arc)],1)*length[:,None]
    # Avoid arbitrary phase at a neutral point. Do not mix complementary vivid pigments.
    neutral=strength((6.-source)/4)[:,None]
    delta=ab-old
    tinted=old+delta*np.minimum(amp,7/np.maximum(np.linalg.norm(delta,axis=1),.1))[:,None]
    change=proposal*(1-neutral)+tinted*neutral-old
    return old+change*np.minimum(1,9/np.maximum(np.linalg.norm(change,axis=1),.001))[:,None]


def project(old,ab):
    """Project onto the exact 8-bit grey value. Refuse out-of-gamut or clipped approximations."""
    lab=colour.linear_lab(old[None])[0]
    y=moss_light.luma(old[None])
    desired=lab.copy()
    desired[:,1:]=ab
    delta=cv2.cvtColor(desired[None],cv2.COLOR_LAB2RGB)[0]*255-old
    delta-=np.sum(delta*np.float32([.299,.587,.114]),axis=1,keepdims=True)
    room=np.where(delta>0,255.-old,old)
    limit=np.min(room/np.maximum(np.abs(delta),1e-4),axis=1)
    candidate=np.rint(old+delta*np.minimum(1,limit[:,None])).clip(0,255).astype('u1')
    pic=press_light.exact(candidate[None],y)[0]
    value=colour.linear_lab(pic[None])[0]
    err=np.linalg.norm(value[:,1:]-ab,axis=1)
    refuse=(err>2.2)|(np.abs(value[:,0]-lab[:,0])>1.55)
    pic[refuse]=old[refuse]
    return pic


def seams(rgb,out):
    """Shorten the larger colour displacement of any new seam. Only recheck its neighbours."""
    base=colour.linear_lab(rgb)
    after=colour.linear_lab(out)
    width=rgb.shape[1]
    origin=rgb.reshape(-1,3)
    final=out.reshape(-1,3).copy()
    old=base.reshape(-1,3)
    current=after.reshape(-1,3)
    a,b=[],[]
    for k in (0,1):
        left,right=(np.s_[:-1,:],np.s_[1:,:]) if k==0 else (np.s_[:,:-1],np.s_[:,1:])
        diff=base[left]-base[right]
        active=(np.abs(diff[...,0])<1.6)&(diff[...,1]**2+diff[...,2]**2<1.1**2)
        d=after[left]-after[right]
        v,u=np.where(active&(d[...,1]**2+d[...,2]**2>2.1**2))
        a.append(v*width+u)
        b.append(v*width+u+(width if k==0 else 1))
    a,b=np.concatenate(a),np.concatenate(b)
    first=len(a)
    if first==0:
        return out,0
    delta=final.astype('f')-origin
    y=moss_light.luma(rgb).ravel()
    gain=np.ones(y.shape,'f')
    def step(p,q):
        return (p[:,1]-q[:,1])**2+(p[:,2]-q[:,2])**2
    for j in range(80):
        before=step(old[a],current[a])
        other=step(old[b],current[b])
        idx=np.unique(np.concatenate([a[before>=other],b[before<=other]]))
        gain[idx]*=.85
        gain[idx[gain[idx]<.12]]=0
        if j>44:
            gain[idx]=0
        candidate=np.uint8(np.rint(origin[idx]+delta[idx]*gain[idx,None]))
        final[idx]=press_light.exact(candidate[None],y[idx][None])[0]
        current[idx]=colour.linear_lab(final[idx][None])[0]
        src=idx[:,None]
        dst=src+np.array([-width,-1,1,width])
        valid=(dst>=0)&(dst<len(y))&(np.abs(dst%width-src%width)<=1)
        a=np.broadcast_to(src,dst.shape)[valid]
        b=dst[valid]
        bad=((np.abs(old[a,0]-old[b,0])<1.6)&(step(old[a],old[b])<1.1**2)
             &(step(current[a],current[b])>2.1**2))
        a,b=a[bad],b[bad]
        if not len(a):
            return final.reshape(rgb.shape),first
    return rgb.copy(),first


def apply(gray,rgb,tokens,grid,exclude,model):
    """No updates outside eligible native pixels, including adjacent type, ink and prior decisions."""
    check(gray.shape==exclude.shape==rgb.shape[:2] and rgb.shape[2]==3 and rgb.dtype==gray.dtype==np.uint8
          and exclude.dtype==bool and grid.shape==tokens.shape[:2]+(4,) and np.isfinite(grid).all())
    field=maps(model,tokens)
    local=cv2.resize(grid,gray.shape[::-1])
    lab=colour.linear_lab(rgb)
    light=lab[:,:,0]
    chroma=np.linalg.norm(lab[:,:,1:],axis=2)
    border=strength((gray.astype('f')-34.)/48)*strength((252.-gray)/21)
    quality=strength((light-14)/15)*strength((98-light)/7)*strength((46.-chroma)/12)
    what=local.argmax(-1)
    certain=wardrobe.confidence(local)
    guard=(~exclude&(border>0)&(quality>0)&(certain>.05)&((chroma>4)|((what>0)&(certain>.17))))
    out=rgb.copy()
    info=dict(version=VERSION,pixels=0,by_material=[0]*4,rounded_seams=0)
    if not guard.any():
        return out,guard,info
    weight=border*quality*strength((certain-.02)/.20)
    weight*=strength(cv2.distanceTransform(guard.astype('u1'),cv2.DIST_L2,3)/4)
    weight*=np.select([what==0,what==3],[.54,.78],1.)
    old=lab[guard][:,1:]
    est=lookup(field,light,guard)
    candidate=hues(old,est)
    target=old+(candidate-old)*weight[guard,None]
    active=np.linalg.norm(target-old,axis=-1)>.55
    valid=guard.copy()
    valid[guard]=active
    del field,local,light,chroma,border,quality,old,candidate,weight,lab,est
    if not valid.any():
        return out,valid,info
    out[valid]=project(rgb[valid],target[active])
    out,count=seams(rgb,out)
    mask=np.any(out!=rgb,2)
    check(not (mask&~valid).any() and np.array_equal(moss_light.luma(rgb),moss_light.luma(out)))
    info.update(pixels=int(mask.sum()),by_material=np.bincount(what[mask],minlength=4).tolist(),rounded_seams=count)
    return out,mask,info
