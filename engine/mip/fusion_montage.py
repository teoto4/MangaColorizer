"""Transfer only corroborated hair colour in an inset, retaining the illustrator's fade."""
import cv2
import numpy as np
import semantic
from . import fusion_materials as mat, fusion_people as cast, moss_light as ml


def candidates(page, heads, distances):
    """Same panel does not prove two people when one view is an enlarged inset."""
    if distances is None:
        return []
    d=np.median(distances,axis=0)
    indices=[i for i,h in enumerate(heads) if h['page']==page and h['figure'] and h['score']>=.68]
    pairs=[]
    for i in indices:
        for j in indices:
            a,b=heads[i],heads[j]
            if (i==j or a['figure']==b['figure'] or a['frame']!=b['frame']
                    or semantic.area(b['head'])<2.1*semantic.area(a['head'])
                    or cast.overlap(a['head'],b['head'])>.05 or d[i,j]>.14
                    or max(distances[:,i,j])>.17):
                continue
            if any(k not in (i,j) and min(d[i,k],d[j,k])<d[i,j]+.044 for k in indices):
                continue
            pairs.append((a,b,float(d[i,j])))
    return pairs


def parse(root,gray,moss,cache):
    sha=dict(cast.verify(root,cache,('skin.onnx',)))
    if 'parse' not in cache:
        cache['parse']=semantic.session('skin')
    return np.stack([semantic.segment(cache['parse'],img) for img in (gray,moss)]),sha


def overlays(pairs, gray, base, flux, fg, lock, fields, seg):
    if not pairs:
        return []
    if seg.shape!=(2,*gray.shape):
        raise ValueError('Bad hair maps')
    owners=mat.owners(fields,gray.shape)
    hair=(seg==3).sum(0)
    face=np.isin(seg,[1,2,4,5,6,7,8,9]).any(0)
    def region(head):
        x,y,r,b=head['head']
        k=round(.25*(r-x))
        z=np.zeros_like(lock)
        z[max(0,y-k):min(len(gray),b+k),max(0,x-k):r+k]=True
        return z&(owners==head['figure'])&~lock&(fg>.78)
    proposals=[]
    for a,b,d in pairs:
        clean=(hair==2)&~face
        ca=region(a)&clean
        cb=region(b)&clean
        if not (ca.sum()>.13*semantic.area(a['head']) and cb.sum()>.13*semantic.area(b['head'])):
            continue
        donor,local=[mat.med(base[k]) for k in (ca,cb)]
        witness,estimate=[mat.med(flux[k]) for k in (ca,cb)]
        # Keep natural blonde hair and two equally scaled people out.
        if (np.median(gray[ca])>55 or np.median(gray[cb])<150 or max(donor)>95 or
                mat.chroma(local)<26 or (local-donor)@mat.WEIGHT<63 or
                mat.hue(witness,estimate)<.91 or min(mat.chroma(witness),mat.chroma(estimate))<14 or
                abs((witness-estimate)@mat.WEIGHT)>63 or estimate@mat.WEIGHT>137):
            continue
        # The second source confirms the *family*, never supplies linework.
        # The same hero seen through a lighter print still needs highlights.
        support=region(b)&(hair>0)&(~face|(hair==2))
        alpha=mat.blur(support.astype('f'),3.)
        alpha=ml.guided(gray.astype('f'),np.repeat(alpha[...,None],3,axis=2),6,130.)[:,:,0]
        alpha=mat.ramp(alpha,.12,.87)*mat.ramp(fg,.58,.97)
        alpha[lock|(gray<=52)]=0
        pigment=1.65*mat.pigment(donor)+.13*mat.pigment(witness)
        proposals.append((alpha,pigment,dict(role='inset-hair',status='hypothesis',source=a['head'],
                          target=b['head'],distance=round(d,5),pixels=int((alpha>.5).sum()))))
    return proposals


def transfer(gray,base,items,delta,light,classes):
    y=ml.luma(base)
    tint=base.astype('f')-y[...,None]
    for alpha,pigment,meta in items:
        mix=alpha*mat.ramp(y,36,116)*(1-.32*mat.ramp(y,201,253))
        change=(pigment-tint)*mix[...,None]*.96
        mask=mix>0
        delta[mask]=change[mask]
        # Shift the entire raster along a continuous tonal curve. Multiplying
        # individual shadows by confidence can turn a highlight into dark speckles.
        src=gray.astype('f')
        loss=ml.mean(y-src,9)/np.maximum(50.,ml.mean(src,9)-48)
        factor=np.clip(.39+loss,0,.37)
        gain=mat.blur(alpha,3)*alpha*factor
        light[mask]=-(src[mask]-52)*gain[mask]
        classes[mask]=4
