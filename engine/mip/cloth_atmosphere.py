"""Look for repeated backgrounds within one book, using the original drawing at two scales."""
import cv2
import numpy as np
from .wardrobe import check
from .cloth_colour import linear_lab

VERSION='moss-surround-1'


def field(gray,tokens,scores,identity,book,place,rgb=None):
    check(tokens.shape[:2]==scores.shape[:2] and scores.shape[-1]==4 and tokens.ndim==3 and
          gray.dtype==np.uint8 and gray.ndim==2 and identity and book)
    size=scores.shape[:2][::-1]
    def area(x):
        return cv2.resize(x.astype('f'),size,interpolation=cv2.INTER_AREA)
    light=area(gray)
    spread=np.sqrt(np.maximum(0,area(gray.astype('f')**2)-light**2))
    texture=area(cv2.absdiff(gray,cv2.GaussianBlur(gray,(0,0),1.25)))
    active=(scores.argmax(2)==0)&(light>42)&(light<241)&(area(gray<48)<.095)&(spread>6)
    result=dict(gray=gray,book=book,id=identity,page=place,tokens=tokens,active=active,light=light,
                spread=spread,texture=texture)
    if rgb is not None:
        check(rgb.dtype==np.uint8 and rgb.shape==gray.shape+(3,))
        result['colour']=area(linear_lab(rgb))
    return result


def compare(query,bank,crop=None):
    check('colour' not in query and len({r['id'] for r in bank})==len(bank) and
          all(r['book']==query['book'] and r['id']!=query['id'] and 'colour' in r for r in bank))
    region=query['active'].copy()
    if crop is not None:
        x,y,w,h=crop
        g=query['gray']
        check(0<=x<x+w<=g.shape[1] and 0<=y<y+h<=g.shape[0])
        box=np.zeros(g.shape,'f')
        box[y:y+h,x:x+w]=1
        region&=cv2.resize(box,region.shape[::-1],interpolation=cv2.INTER_AREA)>.5
    count=int(region.sum())
    if count<20:
        return []
    matches=[]
    for ref in bank:
        inside=ref['active']
        if inside.sum()<25:
            continue
        affinity=query['tokens'][region]@ref['tokens'][inside].T
        for key,rate in [('light',.0014),('spread',.003),('texture',.002)]:
            affinity-=rate*np.abs(query[key][region][:,None]-ref[key][inside][None,:])
        best=affinity.argmax(1)
        matched=affinity.max(1)>.55
        if matched.sum()<10:
            continue
        unique=np.unique(best[matched])
        values=ref['colour'][inside][unique]
        chroma=np.linalg.norm(values[:,1:],axis=-1)
        centre=np.median(values,axis=0)
        error=float(np.median(np.linalg.norm(values[:,1:]-centre[1:],axis=-1)))
        fraction=float(matched.mean())
        gap=abs(query['page']-ref['page'])
        score=float(np.sqrt(len(unique)/max(count,100))*fraction**.6*np.clip(1.-(gap*.039),.56,1.))
        matches.append(dict(id=ref['id'],gap=gap,score=round(score,6),fraction=round(fraction,5),
                            support=len(unique),spread=round(error,3),lab=centre.round(3).tolist(),
                            chroma=np.percentile(chroma,[25,50,75]).round(3).tolist()))
    return sorted(matches,key=lambda r:(-r['score'],r['id']))


def consensus(full,partial):
    """Both local and whole-page context must be confident about the same two reference scans."""
    def supported(rows):
        return [r for r in rows if r['support']>=12 and r['fraction']>=.20]
    full,partial=supported(full),supported(partial)
    if len(full)<2 or len(partial)<2:
        return
    for collection in (full,partial):
        if len(collection)>2 and collection[2]['score']>.92*collection[1]['score']:
            return
        if any(s['score']<.10 or s['spread']>7 or s['gap']>9
               for s in collection[:2]):
            return
    ids={v['id'] for v in full[:2]}
    if len(ids)!=2 or ids!={r['id'] for r in partial[:2]}:
        return
    cast=np.float32([r['lab'] for r in full[:2]+partial[:2]])
    check(cast.shape==(4,3) and np.isfinite(cast).all())
    max_colour=float(np.linalg.norm(cast[:,None,1:]-cast[None,:,1:],axis=-1).max())
    if max_colour>=7.0 or np.ptp(cast[:,0])>=22:
        return
    colour=np.median(cast,axis=0)
    gamut=np.median([r['chroma'] for r in full[:2]+partial[:2]],axis=0)
    if np.linalg.norm(colour[1:])>=28:
        return
    return dict(ab=[round(float(t),3) for t in colour[1:]],light=round(float(colour[0]),2),chroma=gamut.tolist(),
                spread=round(max_colour,3),sources=sorted(ids),confidence=min(r['fraction'] for r in partial[:2]))


def surround(gray,field,local,main,protect):
    """Find textured free space only. Never use a simple inverse person mask as background."""
    check(field.shape==local.shape==(*gray.shape,4) and main.shape==protect.shape==gray.shape)
    # Distance from the main object, original panel strokes and flat white caption fields.
    blocked=(main|protect).astype('uint8')
    blocked=cv2.dilate(blocked,np.ones((13,13),np.uint8))>0
    region=(field.argmax(2)==0)|(local.argmax(2)==0)
    strong=((field[:,:,1:].max(2)-field[:,:,0])>.13)|((local[:,:,1:].max(2)-local[:,:,0])>.17)
    gray_f=gray.astype('f')
    soft=cv2.GaussianBlur(gray_f,(0,0),1.)
    def average(x):
        return cv2.boxFilter(x,-1,(25,25),normalize=True)
    grain=average(np.abs(gray_f-soft))
    ink=average((gray_f<70).astype('f'))
    spread=np.sqrt(np.maximum(0,average(soft**2)-average(soft)**2))
    free=~blocked&region&~strong&(grain>1.3)&(spread>2.7)&(ink<.042)&(gray>50)
    # Stop at an isolated hard ink boundary, including the margin of a balloon.
    free&=cv2.erode(gray,np.ones((7,7),np.uint8))>48
    _,labels,stats,_=cv2.connectedComponentsWithStats(free.astype('uint8'),connectivity=4)
    large=(stats[:,4]>max(gray.size*.012,480))
    large[0]=False
    seeds=large[labels]
    # Do not stop a colour adjustment half-way through a regular dot pattern.
    # Smooth only the separator map. All returned colours come from the MOSS output.
    stable=cv2.GaussianBlur(gray,(0,0),1.08)
    lines=np.uint8((stable<112)&(gray<130))
    lines=cv2.morphologyEx(lines,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    border=cv2.dilate(lines,np.ones((3,3),np.uint8))==0
    content=cv2.boxFilter(np.float32(gray>242),-1,(15,15))<.84
    show=~(main|protect)
    _,ids,cells,_=cv2.connectedComponentsWithStats(np.uint8(border&show&content),connectivity=4)
    areas=cells[:,4]
    votes=np.bincount(ids.ravel(),weights=seeds.ravel(),minlength=len(areas))
    solid=(votes>.30*areas)&(areas>gray.size*.008)
    # Negative space between fingers can be narrower than the protective band.
    # Require both semantic scales to support it inside a separate textured cell.
    def evidence(scores):
        return scores[:,:,0]-scores[:,:,1:].max(axis=2)>.045
    clear=evidence(field)&evidence(local)&(grain>4.)&(spread>4.)
    fine=np.bincount(ids.ravel(),weights=clear.ravel(),minlength=len(areas))
    solid|=(fine>.48*areas)&(areas>max(350,gray.size*.0012))
    solid[0]=False
    reached=cv2.dilate(solid[ids].astype('uint8'),np.ones((5,5),np.uint8))>0
    return reached&show&(lines==0)


def atmosphere(rgb,where,evidence):
    """Adjust a common colour cast, retaining local contrast, lights, texture and model geometry."""
    check(where.dtype==bool and rgb.shape==where.shape+(3,) and rgb.dtype==np.uint8)
    if where.mean()<.075:
        return rgb.copy(),dict(pixels=0)
    target=np.asarray(evidence['ab'],'f')
    check(target.shape==(2,) and np.linalg.norm(target)<28 and len(set(evidence['sources']))>=2)
    gamut=np.asarray(evidence['chroma'],'f')
    check(gamut.shape==(3,) and 0<=gamut[0]<=gamut[1]<=gamut[2]<=150)
    # Opposite hues can cancel in a median. Estimate intensity separately from direction.
    strength=float(np.linalg.norm(target))
    if strength>=3.:
        target*=np.clip(np.sqrt(gamut[1]*gamut[2])/strength,1.,1.40)
    src=linear_lab(rgb)
    sample=src[where]
    middle=np.median(sample,axis=0)
    delta=middle[1:]-target
    error=float(np.linalg.norm(delta))
    if error<5 or error>47 or middle[0]<27:
        return rgb.copy(),dict(pixels=0)
    amount=cv2.distanceTransform(where.astype('uint8'),cv2.DIST_L2,3)
    amount=np.clip(amount/2.,0,1)*np.clip((100-src[...,0])/11,0,1)*np.clip((src[...,0]-18.)/25,0,1)
    varying=src[...,1:]-middle[1:]
    # Pull a very inconsistent cast toward the two source appearances.
    # Restrict compression to backgrounds where the two references agree.
    scatter=float(np.median(np.linalg.norm(sample[:,1:]-middle[1:],axis=-1)))
    bias=np.clip(1.-(evidence['spread']+1.)/max(1.,scatter),0.,.61)
    shift=delta*.94+varying*bias
    shift*=np.minimum(1,32./np.maximum(1,np.linalg.norm(shift,axis=2)))[...,None]
    lab=src.copy()
    light_shift=float(np.clip((evidence['light']-middle[0])*.65,-9,9))
    lab[:,:,0]+=light_shift*amount
    lab[:,:,1:]-=shift*amount[...,None]
    preview=cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)
    test=np.rint(255*preview).clip(0,255).astype('uint8')
    active=where&(np.abs(linear_lab(test)[:,:,0]-lab[:,:,0])<=.55)
    out=rgb.copy()
    out[active]=test[active]
    check(not np.any(out[~where]!=rgb[~where]))
    return out,dict(pixels=int(np.any(out!=rgb,2).sum()),initial=middle.round(2).tolist(),
                    reference=evidence,mask=int(where.sum()),shift=light_shift,compression=float(bias),
                    goal=target.tolist())
