"""Use a balloon estimate only where original ink confirms a closed sheet of paper."""
import cv2
import numpy as np
from .wardrobe import check
from .cloth_balance import aligned

VERSION='moss-closed-paper-1'


def printed(gray,balloon):
    """Return labelled paper, without dilating across the original outline.

    A balloon detector alone will happily include a sleeve behind a caption.
    A white connected region alone could be a sleeve or face. Require both,
    multiple printed marks and one dominant interior per estimated balloon.
    """
    check(gray.ndim==2 and gray.dtype==np.uint8 and balloon.shape==gray.shape and balloon.dtype==bool)
    height,width=gray.shape
    out=np.zeros_like(gray,dtype='uint16')
    if not balloon.any():
        return out,[]
    _,paper,stats,_=cv2.connectedComponentsWithStats((gray>219).astype('u1'),connectivity=4)
    hits=np.bincount(paper[balloon],minlength=len(stats))
    _,hosts,sizes,_=cv2.connectedComponentsWithStats(balloon.astype('u1'),connectivity=8)
    candidates=[]
    for j in np.flatnonzero((hits>=340)&(hits>.57*stats[:,4])):
        if not j:
            continue
        x,y,w,h,area=map(int,stats[j])
        if min(w,h)<20 or area<.25*w*h or min(x,y,width-x-w,height-y-h)<1:
            continue
        rect=np.s_[y:y+h,x:x+w]
        main=paper[rect]==j
        local=hosts[rect]
        counts=np.bincount(local[main])
        counts[0]=0
        k=int(counts.argmax())
        if not k or counts[k]<=.60*sizes[k,4]:
            continue
        fill=np.zeros(main.shape,'u1')
        edges,_=cv2.findContours(main.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(fill,edges,-1,1,-1)
        inside=fill>0
        z=gray[rect][inside]
        fraction=float((z<125).mean())
        if ((local[inside]==k).mean()<=.90 or not .006<fraction<.32 or np.median(z)<248
                or len(z)>.17*width*height):
            continue
        core=((gray[rect]<153)&inside).astype('u1')
        _,_,glyphs,_=cv2.connectedComponentsWithStats(core)
        chars=int(np.count_nonzero((glyphs[1:,2]>1)&(glyphs[1:,3]>5)&(glyphs[1:,4]>7)))
        if chars<2:
            continue
        clean=bool(np.median(z)>=252 and (z>=235).mean()>.70 and
                   (z>=248).mean()>.58 and np.mean((z>152)&(z<225))<.075)
        candidates.append((k,rect,inside,dict(rect=[x,y,x+w,y+h],marks=chars,paper=clean,
            ink=round(fraction,5),support=int(inside.sum()),match=round(float(counts[k])/sizes[k,4],5))))
    info=[]
    for k,rect,inside,record in candidates:
        if sum(other==k for other,*_ in candidates)>1 or out[rect][inside].any():
            continue
        idx=len(info)+1
        check(idx<65536)
        out[rect][inside]=idx
        info.append(dict(key=idx,**record))
    return out,info


def exclude(gray,hint,tags,regions,targets,paper):
    """Disable both the VAE hint and latent colour control without eroding the drawing."""
    check(gray.shape==tags.shape==regions.shape==paper.shape==hint.shape[:2] and
          hint.shape==gray.shape+(3,) and gray.dtype==tags.dtype==regions.dtype==hint.dtype==np.uint8)
    src,labels,masks=hint.copy(),tags.copy(),regions.copy()
    printed=paper>0
    src[printed]=gray[printed,None]
    labels[printed]=0
    masks[printed]=0
    candidates=[]
    seen=set()
    for t in targets:
        key=t['key']
        check(isinstance(key,int) and 0<key<255 and key not in seen and
              t['pixels']==np.count_nonzero(regions==key)>0)
        seen.add(key)
        count=int(np.count_nonzero(masks==key))
        if count:
            candidates.append(dict(t,pixels=count))
    check(set(np.unique(regions).tolist())-{0}==seen)
    stats=dict(hints=int(np.any(src!=hint,axis=2).sum()),controls=int((masks!=regions).sum()))
    return src,labels,masks,candidates,stats


def preserve(gray,rgb,paper,info):
    """For a strongly tinted, registered, plain white interior, restore paper and type together."""
    check(gray.shape==paper.shape and rgb.shape==gray.shape+(3,) and gray.dtype==rgb.dtype==np.uint8)
    check(set(np.unique(paper).tolist())-{0}=={r['key'] for r in info})
    image=rgb.copy()
    audit=[]
    for r in info:
        l,t,u,a=r['rect']
        check(0<=l<u<=gray.shape[1] and 0<=t<a<=gray.shape[0])
        box=np.s_[max(0,t-15):a+15,max(0,l-15):u+15]
        mask=paper[box]==r['key']
        check(mask.sum()==r['support'] and mask.any())
        if not r['paper']:
            continue
        white=mask&(gray[box]>237)
        if white.sum()<350:
            continue
        v=rgb[box][white].astype('i2')
        tint=np.ptp(v,axis=1)
        if (tint>20).mean()<.08 or np.median(np.mean(v,axis=1))<198:
            continue
        score=aligned(gray[box],rgb[box],mask)
        if score<.865:
            continue
        image[box][mask]=gray[box][mask,None]
        audit.append(dict(key=r['key'],registered=score,stained=int((tint>20).sum()),area=r['support']))
    changed=np.any(image!=rgb,axis=2)
    check(not (changed&(paper==0)).any() and np.all(image[changed]==gray[changed,None]))
    return image,changed,audit
