"""Conservative correspondence for repeated, closed, bright motifs on dark material.

Only a loss of chroma can be repaired. The colour has to come from two other
originals in the same chapter. No vocabulary of objects, named hues or faces.
"""
from dataclasses import dataclass
import cv2
import numpy as np

from . import cloth_colour as colour
from . import cloth_memory as memory
from .wardrobe import check

VERSION='moss-repeated-motif-1'
MARK=13


def disk(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2)


def ridges(gray):
    """Enumerate local bright strokes surrounding at least one dark, closed void."""
    k=float(np.clip(max(gray.shape)/1792.,.7,1.75))
    top=cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,disk(round(8*k)))
    seeds=(top>49)&(gray>=90)&(gray<=204)&(gray-top<56)
    bands=cv2.morphologyEx(seeds.astype('u1'),cv2.MORPH_OPEN,disk(max(1,round(2*k))))
    bands=cv2.morphologyEx(bands,cv2.MORPH_CLOSE,disk(round(3*k)))
    _,ids,stats,_=cv2.connectedComponentsWithStats(bands)
    for j,(x,y,w,h,n) in enumerate(stats):
        if not (j and 410*k*k<=n<=gray.size*.02 and min(w,h)>=26*k
                and .36<w/h<2.8 and .045<n/(w*h)<.63):
            continue
        band=ids[y:y+h,x:x+w]==j
        roi=gray[y:y+h,x:x+w]
        _,regions,areas,_=cv2.connectedComponentsWithStats(1-np.pad(band.astype('u1'),1),connectivity=4)
        voids=sum(int(area) for tag,area in enumerate(areas[2:,4],2)
                  if area>100*k*k and np.median(roi[regions[1:-1,1:-1]==tag])<55)
        if voids<.09*n:
            continue
        loc=tuple(map(int,(x,y,w,h)))
        region=refine(gray,loc,band,k)
        size=int(region.sum())
        if size>=.53*n and voids>=.17*size:
            yield loc,region


def refine(gray,box,band,k):
    """Split accidental connections at fine strokes, then rebuild only into the same print tone."""
    x,y,w,h=box
    roi=gray[y:y+h,x:x+w]
    tone=np.median(roi[band])
    spread=np.median(np.abs(roi[band]-tone))
    low=max(tone*.55,tone-np.clip(5*spread,23,60))
    high=min(tone+np.clip(4*spread,23,50),233.)
    same=(roi>low)&(roi<high)&(roi>=79)
    near=cv2.dilate(band.astype('u1'),np.ones((7,7),'u1')).astype(bool)&same
    r=round(12*k)
    margin=2*r
    sx,sy=max(0,x-margin),max(0,y-margin)
    patch=gray[sy:y+h+margin,sx:x+w+margin]
    crop=np.s_[y-sy:y-sy+h,x-sx:x-sx+w]
    dark=cv2.blur((patch<34).astype('f'),(2*r+1,)*2)[crop]
    depth=cv2.distanceTransform((patch>57).astype('u1'),cv2.DIST_L2,3)[crop]
    count,ids,areas,_=cv2.connectedComponentsWithStats(near.astype('u1'))
    n=np.bincount(ids[same&band&(depth<7*k)],minlength=count)
    edge=np.bincount(ids[near&(dark>.34)],minlength=count)
    keep=(edge>.3*areas[:,4])&(n>90*k*k)&(n>.49*areas[:,4])
    keep[0]=False
    core=cv2.morphologyEx(keep[ids].astype('u1'),cv2.MORPH_OPEN,disk(max(1,round(2*k))))
    count,parts,a,_=cv2.connectedComponentsWithStats(core)
    strong=np.bincount(parts[(core>0)&(dark>.35)],minlength=count)
    good=(strong>.29*a[:,4])&(a[:,4]>max(110*k*k,.047*band.sum()))
    good[0]=False
    region=good[parts]
    for _ in range(round(4*k)):
        region=keep[ids]&cv2.dilate(region.astype('u1'),np.ones((3,3),'u1')).astype(bool)
    return region


def pool(tokens,shape,ys,xs,blur=False):
    """Bilinear feature average. Do not materialize a full-page grid of embeddings."""
    sy=(ys+.5)*tokens.shape[0]/shape[0]-.5
    sx=(xs+.5)*tokens.shape[1]/shape[1]-.5
    iy=np.floor(sy).astype(int)
    ix=np.floor(sx).astype(int)
    w=np.zeros(tokens.shape[:2],'f')
    for u in (0,1):
        for v in (0,1):
            index=(np.clip(iy+v,0,w.shape[0]-1),np.clip(ix+u,0,w.shape[1]-1))
            np.add.at(w,index,(1-np.abs(sx-ix-u))*(1-np.abs(sy-iy-v)))
    if blur:
        w=cv2.GaussianBlur(w,(7,7),.9)
    active=w>0
    a=w[active]@tokens[active]
    return a/max(float(np.linalg.norm(a)),1e-8)


@dataclass
class Motif:
    index: int
    row: dict
    box: tuple
    mask: np.ndarray
    keys: np.ndarray
    lab: np.ndarray
    weak: bool
    credible: bool
    curvature: np.ndarray
    reflection: dict | None = None


def directions(mask):
    """Rotation-invariant edge harmonics distinguish corners from rounded trim."""
    distance=cv2.distanceTransform(np.pad(mask.astype('u1'),1),cv2.DIST_L2,5)[1:-1,1:-1]
    radius=float(np.percentile(distance[mask],95))
    margin=int(np.ceil(3*radius))
    smooth=cv2.GaussianBlur(np.pad(mask.astype('f'),margin),(0,0),radius*.46)
    def axis(u,v):
        field=cv2.Sobel(smooth,cv2.CV_32F,u,v)
        return field[margin:-margin,margin:-margin][mask]
    dx,dy=axis(1,0),axis(0,1)
    angle=np.arctan2(dy,dx)
    weights=np.hypot(dx,dy)
    weights/=max(np.sum(weights),1.)
    return np.array([abs(np.sum(np.exp(1j*angle*n)*weights)) for n in (2,4,6,8,10)])


def extract(index,row,gray,raw,tokens,locations):
    check(raw.shape==gray.shape+(3,) and gray.dtype==raw.dtype==np.uint8)
    check(tokens.ndim==3 and np.isfinite(tokens).all())
    for box,mask in locations:
        x,y,w,h=box
        py,px=np.where(mask)
        keys=np.stack([pool(tokens,gray.shape,py+y,px+x,blur) for blur in (False,True)]+
                      [pool(tokens,gray.shape,np.array([y+h/2]),np.array([x+w/2]))])
        lab=colour.linear_lab(raw[y:y+h,x:x+w])
        cells=lab[mask]
        mid=np.median(cells,axis=0)
        chroma=np.linalg.norm(cells[:,1:],axis=-1)
        stable=(cells[:,0]>25)&(cells[:,0]<90)&(np.linalg.norm(cells[:,1:]-mid[1:],axis=-1)<12)
        credible=.63<stable.mean() and 11<float(np.linalg.norm(mid[1:]))<40 and np.percentile(chroma,20)>7
        weak=np.median(chroma)<2.5 and np.percentile(chroma,85)<4.5 and 20<mid[0]<83
        if credible or weak:
            yield Motif(index,row,box,mask,keys,mid,bool(weak),bool(credible),directions(mask),
                        highlight(mask,lab[:,:,0]) if credible else None)


def similar(a,b):
    if not memory.related(a.row,b.row):
        return False
    ratio=a.mask.sum()/b.mask.sum()
    aspect=a.box[2]*b.box[3]/(a.box[3]*b.box[2])
    if not (.45<ratio<2.23 and .5<aspect<2.) or np.linalg.norm(a.curvature-b.curvature)>.29:
        return False
    s=(a.keys*b.keys).sum(1)
    return bool(s[0]>.55 and s[1]>.55 and s[2]>.54 and s.mean()>.59)


def plan(rows):
    proposals={}
    for target in rows:
        if not target.weak:
            continue
        donors=[other for other in rows if other.credible and similar(target,other)]
        distinct={d.row['sha256'] for d in donors}
        if len(distinct)<2:
            continue
        # A consensus of two independent originals is required. Variants on the same page
        # cannot manufacture extra votes. Reject a conflicting witness rather than cherry-pick.
        if any(a.index!=b.index and not similar(a,b) for i,a in enumerate(donors) for b in donors[i+1:]):
            continue
        ab=np.stack([r.lab[1:] for r in donors])
        lengths=np.linalg.norm(ab,axis=-1)
        directions=ab/lengths[:,None]
        if (directions@directions.T).min()<.9 or lengths.max()>1.9*lengths.min():
            continue
        medians=[np.median([d.lab for d in donors if d.row['sha256']==s],axis=0)
                 for s in sorted(distinct)]
        # Weight by the measured lightness of the same object, to preserve scene shading.
        scale=np.array([1/(9+abs(float(m[0]-target.lab[0]))) for m in medians])
        aim=np.average(np.stack(medians)[:,1:],axis=0,weights=scale).astype('f')
        proposals.setdefault(target.index,[]).append((target,donors,aim))
    return proposals


def highlight(mask,light):
    """Measure separate evidence for a specular material. Ignore edges of the bounding box."""
    core=light[mask]
    mid=float(np.median(core))
    zone=cv2.dilate(mask.astype('u1'),disk(3)).astype(bool)
    bright=(light>max(70.,mid+18.))&zone
    coverage=float(bright.sum()/mask.sum())
    if not .022<=coverage<=.16 or mid>75 or (bright&mask).sum()<mask.sum()*.003:
        return None
    y,x=np.where(bright)
    h,w=mask.shape
    centre=np.array([np.mean(x)/w-.5,np.mean(y)/h-.5])
    if not .1<=np.linalg.norm(centre)<=.53:
        return None
    amplitude=float(np.percentile(light[bright],65)-mid)
    return dict(direction=centre.tolist(),amount=amplitude,fraction=coverage)


def relief(mask,location,peak):
    """A small curved bevel only along the visible ridge. No reference pixels are resampled."""
    d=cv2.distanceTransform(np.pad(mask.astype('u1'),1),cv2.DIST_L2,5)[1:-1,1:-1]
    radius=float(np.percentile(d[mask],95))
    rho=np.clip(d[mask]/radius,0,1)
    margin=int(np.ceil(3*radius))
    smooth=cv2.GaussianBlur(np.pad(mask.astype('f'),margin),(0,0),radius*.58)
    def normal(u,v):
        field=cv2.Sobel(smooth,cv2.CV_32F,u,v)
        return -field[margin:-margin,margin:-margin][mask]
    u,v=normal(1,0),normal(0,1)
    scale=max(.04,np.percentile(np.hypot(u,v),90))
    u,v=u/scale,v/scale
    a,b=location/max(.06,np.linalg.norm(location))
    specular=np.exp(-((u-.61*a)**2+(v-.61*b)**2)/.415**2)
    diffuse=.17*np.sqrt(rho)+.15*(u*a+v*b)
    diffuse-=np.mean(diffuse)
    y,x=np.where(mask)
    broad=(x/mask.shape[1]-.5)*a+(y/mask.shape[0]-.5)*b
    specular=specular*(.90+.8*broad)
    light=peak*(specular/max(.52,np.percentile(specular,95))+1.50*diffuse+.2*broad)
    return np.clip(light,-12.,39.)


def sheen(target,donors,lab):
    if (np.std(lab[:,0])>6 or not 27<target.lab[0]<61 or
            any(d.reflection is None for d in donors)):
        return None
    axes=np.array([d.reflection['direction'] for d in donors])
    # Never vote for an overall direction when the two sides disagree.
    if (axes@axes.T).min()<0 or np.linalg.norm(axes.mean(0))<.10:
        return None
    intensity=min([31.]+[d.reflection['amount'] for d in donors])
    return relief(target.mask,axes.mean(0),intensity)


def apply(rgb,mark,paper,cases,shiny=False):
    check(rgb.shape[:2]==mark.shape==paper.shape)
    out=rgb.copy()
    new=mark.copy()
    notes=[]
    for target,donors,aim in cases:
        x,y,w,h=target.box
        region=np.s_[y:y+h,x:x+w]
        ok=target.mask&(new[region]==0)&(paper[region]==0)
        if ok.sum()<.8*target.mask.sum():
            continue
        pixels=out[region][ok]
        lab=colour.linear_lab(pixels[None])[0]
        strength=np.clip((np.minimum(lab[:,0],100-lab[:,0])-7)/18,0,1)
        strength*=np.clip((7-np.linalg.norm(lab[:,1:],axis=-1))/3,0,1)
        # Reuse the target's own modelling, texture, antialiasing and lightness.
        gain=np.clip(lab[:,0]/max(1.,float(target.lab[0])),.5,1.17)
        wanted=lab.copy()
        wanted[:,1:]+=(gain[:,None]*aim-lab[:,1:])*(strength*.97)[:,None]
        trial=np.uint8(np.rint(cv2.cvtColor(wanted[None],cv2.COLOR_LAB2RGB)[0]*255).clip(0,255))
        actual=colour.linear_lab(trial[None])[0]
        delta=np.abs(actual[:,0]-lab[:,0])
        take=(strength>.1)&(delta<.5)&(np.linalg.norm(actual[:,1:]-wanted[:,1:],axis=1)<1.)&np.any(trial!=pixels,axis=1)
        if take.sum()<.72*target.mask.sum():
            continue
        lit=sheen(target,donors,lab) if shiny else None
        if lit is not None:
            bump=lit[ok[target.mask]]*strength
            varnish=actual.copy()
            varnish[:,0]=np.clip(varnish[:,0]+bump,10,96)
            varnish[:,1:]*=(1.-np.clip((bump-17)/35,0,.68))[:,None]
            glossy=np.uint8(np.rint(cv2.cvtColor(varnish[None],cv2.COLOR_LAB2RGB)[0]*255).clip(0,255))
            check_lab=colour.linear_lab(glossy[None])[0]
            allow=((np.linalg.norm(varnish-check_lab,axis=1)<1.)&
                   (np.abs(check_lab[:,0]-lab[:,0])<40.)&np.any(glossy!=pixels,axis=1))
            trial[allow]=glossy[allow]
            delta[allow]=np.abs(check_lab[:,0]-lab[:,0])[allow]
        active=ok.copy()
        active[ok]=take
        out[region][active]=trial[take]
        new[region][active]=MARK
        notes.append(dict(box=list(target.box),pixels=int(active.sum()),lightness=float(delta[take].max()),
                          sheen=lit is not None,highlights=int((delta[take]>18).sum()),
                          target=aim.tolist(),donors=[dict(index=d.index,source=d.row['sha256'],box=list(d.box),
                          lab=d.lab.tolist(),reflection=d.reflection,
                          shape=float(np.linalg.norm(d.curvature-target.curvature)),
                          similarity=(d.keys*target.keys).sum(1).tolist()) for d in donors]))
    check(np.array_equal(new==MARK,np.any(out!=rgb,2)))
    return out,new,notes
