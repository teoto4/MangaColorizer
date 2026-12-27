"""Cross-page hair reflectance. Do not copy pixels, generated faces or lighting."""
import cv2
import semantic
import numpy as np
from . import fusion_materials as mat, moss_light as ml


def volume(shape, box):
    x,y,r,b=box
    dx=round((r-x)*.24)
    dy=round((b-y)*.17)
    v=np.zeros(shape,bool)
    v[max(0,y-dy):b+dy,max(0,x-dx):r+dx]=True
    return v


def protect(gray,heads,seg):
    if seg.shape!=(2,*gray.shape):
        raise ValueError('Bad semantic maps')
    hair=(seg==3).any(0)
    near=np.zeros_like(gray,bool)
    above=np.zeros_like(gray,bool)
    for h in heads:
        l,t,r,b=h['head']
        near|=volume(gray.shape,h['head'])
        w=round(.18*(r-l))
        above[t:t+round(.47*(b-t)),l:r]=True
        above[t:b,l:l+w]=True
        above[t:b,r-w:r]=True
    return (hair&near),above


def local_parse(gray,moss,heads,raw,session):
    """Retry a large missed head once. Local crops, no new colour donors."""
    seg=raw.copy()
    retry=[]
    for head in heads:
        l,t,r,b=head['head']
        w,h=r-l,b-t
        rect=np.s_[t:b,l:r]
        if (w*h<.021*gray.size or min(w,h)<112 or head['score']<.46 or
            np.mean((seg[:,t:b,l:r]==3).all(0))>.072):
            continue
        # A bald head on blank paper has no midtone hair to recover.
        tone=gray[rect]
        if np.mean((tone>66)&(tone<202))<.145:
            continue
        retry.append((w*h,l,t,r,b))
    used=[]
    for _,l,t,r,b in sorted(retry,reverse=True)[:1]:
        w,h=r-l,b-t
        x,y=max(0,l-round(.3*w)),max(0,t-round(.28*h))
        u,v=min(gray.shape[1],r+round(.3*w)),min(gray.shape[0],b+round(.6*h))
        crop=np.s_[y:v,x:u]
        fields=np.stack([semantic.segment(session,a[crop]) for a in (gray,moss)])
        # Only agreement of both crops may add hair. A crop never removes
        # existing garment, mouth or eye evidence from a full page.
        hair=(fields==3).all(0)
        old=seg[:,y:v,x:u]
        add=hair&~np.isin(old,[1,2,4,5,6,7,8,9,10]).any(0)
        if add.sum()<.04*w*h:
            continue
        old[:,add]=3
        used.append([x,y,u,v])
    return seg,used


def resolve_cloth(gray,heads,seg,ids):
    """Distinguish a collar in a tilted portrait from locks over the face.
    Require positive garment evidence and absence of a two-view hair vote.
    """
    if not heads:
        return seg
    _,upper=protect(gray,heads,seg)
    n=int(ids.max())+1
    counts=np.bincount(ids.ravel(),minlength=n)
    def count(mask):
        return np.bincount(ids[mask],minlength=n)
    cloth=count((seg==10).any(0))
    confirmed=count((seg==3).all(0))
    allowed=(counts>400)&(count(upper)<.27*counts)&(confirmed<.04*counts)&(cloth>.24*counts)
    allowed[0]=False
    revised=seg.copy()
    revised[(revised==3)&allowed[ids]]=0
    return revised


def observe(gray,heads,seg,fg,lock,base,flux,ids,rows):
    """Hair and a face can have exactly the same colour. Start with the drawing."""
    blocked,top=protect(gray,heads,seg)
    n=int(ids.max())+1
    counts=[np.bincount(ids[mask],minlength=n) for mask in (blocked,top,(seg==10).any(0),np.isin(seg,[1,2]).any(0))]
    for row in rows:
        prob,upper,cloth,skin=[float(v[row['zone']]/row['area']) for v in counts]
        row.update(hair=round(prob,3),crown=round(upper,3),cloth=round(cloth,3),skin=round(skin,3))
    masks=np.zeros(gray.shape,np.uint8)
    evidence=[]
    for i,head in enumerate(heads):
        here=volume(gray.shape,head['head'])
        l,t,r,b=head['head']
        # The inset may be superimposed on a full figure. Overlap is unknown.
        for j,other in enumerate(heads):
            if i!=j:
                x,y,u,v=other['head']
                here[y:v,x:u]=False
        hair=here&blocked&(fg>.62)&~lock
        key=hair&(seg==3).all(0)
        if key.sum()<max(144,.045*(b-t)*(r-l)):
            evidence.append(None)
            continue
        masks[hair]=i+1
        f=mat.med(flux[key])
        c=mat.med(base[key])
        evidence.append(dict(zone=i+1,source=round(float(np.median(gray[key])),2),
                             base=c.tolist(),flux=f.tolist(),pixels=int(key.sum())))
    return masks,evidence


def plan(index,book,heads,distances):
    """No anchor propagation. Require repeated material, not proximity alone."""
    if distances is None:
        return []
    order=[]
    count={}
    for h in heads:
        p=h['page']
        slot=count.get(p,0)
        order.append(book[p][slot])
        count[p]=slot+1
    selected=[]
    d=np.median(distances,axis=0)
    for i,h in enumerate(heads):
        a=order[i]
        if (h['page']!=index or not a or (h['score']<.60 and a['pixels']<.16*semantic.area(h['head'])) or
            not 50<a['source']<219 or mat.chroma(a['flux'])<41):
            continue
        witnesses=set()
        options={}
        for j,o in enumerate(heads):
            other=o['page']
            b=order[j]
            if (not b or other==index or abs(other-index)>4 or o['score']<.60 or
                d[i,j]>.135 or max(distances[:,i,j])>.163 or
                abs(b['source']-a['source'])>84 or mat.chroma(b['flux'])<32 or
                mat.hue(b['flux'],a['flux'])<(.86 if d[i,j]<.115 and abs(b['source']-a['source'])<40 else .92)):
                continue
            if any(k not in (i,j) and f['page']==index and f['frame']==h['frame']
                   and d[j,k]<d[i,j]+.025 for k,f in enumerate(heads)):
                continue
            # A desaturated view with the same ink tone can corroborate an
            # identity, but is never a palette donor.
            if abs(b['source']-a['source'])<45 and mat.hue(b['flux'],a['flux'])>(.87 if d[i,j]<.09 else .96):
                witnesses.add(other)
            if (d[i,j]>.122 or mat.hue(b['flux'],b['base'])<.81 or
                    not 35<=mat.chroma(b['base'])<=144):
                continue
            if other not in options or d[i,j]<options[other][0]:
                options[other]=(float(d[i,j]),b)
        strong=[(distance,b) for distance,b in options.values() if distance<.096]
        # A low-scoring profile view also needs matching material on
        # another frame of this same page.
        if h['score']<.60 and not any(
                k!=i and p['page']==index and p['frame']!=h['frame'] and order[k] and
                p['score']>=.68 and d[i,k]<.1 and mat.hue(order[k]['flux'],a['flux'])>.94
                and abs(order[k]['source']-a['source'])<30 for k,p in enumerate(heads)):
            continue
        if not (len(set(options)|witnesses)>=2 and strong or any(diff<.068 for diff,_ in strong)):
            continue
        candidates=[mat.pigment(b['base']) for distance,b in options.values()]
        anchor=mat.med(candidates)
        if mat.chroma(anchor)<mat.chroma(a['base'])+13 or min(mat.hue(z,anchor) for z in candidates)<.85:
            continue
        if mat.chroma(a['base'])>21 and mat.hue(a['base'],anchor)<.53:
            continue
        selected.append(dict(zone=a['zone'],source=a['source'],role='hair',status='hypothesis',
                     pages=sorted(options),pigment=anchor.tolist(),donor=a['flux']))
    return selected


def transfer(base,flux,gray,seg,labels,blocked,plans,delta,light,marks):
    # Skin corrections cannot alter strands, including hair tinted like a cheek.
    delta[blocked]=0
    light[blocked]=0
    marks[blocked]=0
    if not plans:
        return
    y=ml.luma(base)
    tint=base.astype('f')-y[...,None]
    raw=flux.astype('f')-ml.luma(flux)[...,None]
    for item in plans:
        anchor=np.float32(item['pigment'])
        donor=mat.pigment(item['donor'])
        donor/=max(.1,np.linalg.norm(donor))
        confidence=(raw@donor)/np.maximum(1,np.linalg.norm(raw,axis=2))
        part=(labels==item['zone'])
        # The donor must agree on hue at each pixel. Neither facial features
        # nor an accessory marked by a parser are sufficient on their own.
        confirmed=part&(seg==3).all(0)
        support=mat.blur(confirmed.astype('f'),3.)
        valid=part&(support>.10)&(confidence>.64)&(gray>52)&(y>32)
        if not valid.any():
            continue
        shade=(.48+.52*mat.ramp(y[valid],36,162))*(1-.82*mat.ramp(y[valid],188,248))
        goal=anchor*shade[:,None]
        current=tint[valid]
        deficit=np.ptp(goal,axis=1)-np.ptp(current,axis=1)
        alpha=.74*mat.ramp(deficit,0,23)*mat.ramp(support[valid],.10,.79)
        alpha*=mat.ramp(confidence[valid],.67,.9)
        alpha*=mat.ramp(np.ptp(raw[valid],axis=1),23,60)
        delta[valid]=(goal-current)*alpha[:,None]
        marks[valid]=6
