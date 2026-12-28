"""Convert reliable appearance matches to non-overlapping colour constraints for MOSS."""
import numpy as np

VERSION='moss-appearance-regions-1'


def require(ok,message):
    if not ok:
        raise ValueError(message)


def tiled(mask):
    """Count complete cells under the same VAE coverage requirement as the regulator."""
    h,w=mask.shape
    x=np.pad(mask,((0,-h%16),(0,-w%16)))
    return int(np.count_nonzero(x.reshape(x.shape[0]//16,16,-1,16).mean((1,3))>.535))


def check_pair(value):
    pair=np.asarray(value,dtype='f')
    require(pair.shape==(2,) and np.isfinite(pair).all() and np.linalg.norm(pair)<40,
            'Invalid appearance target')
    return pair


def constraints(gray,labels,records):
    """Use only the original scan, measured support and multi-view estimates, never a target RGB."""
    require(gray.dtype==labels.dtype==np.uint8 and gray.ndim==2 and labels.shape==gray.shape,
            'Changed appearance geometry')
    result=[]
    seen=set()
    for rec in records:
        key=rec['key']
        k=rec['material']
        require(k in ('cloth','hair','skin') and 0<key<255 and key not in seen,'Invalid material reference')
        seen.add(key)
        where=labels==key
        require(int(where.sum())==rec['pixels'] and rec['pixels']>0,'Different material support')
        primary=check_pair(rec['ab'])
        shadow=check_pair(rec['shade'])
        near=len(set(rec['supporting']))
        if near<2 or rec['score']<.58 or tiled(where)<7:
            continue
        if k=='hair':
            # Avoid the common case of a black hair mask populated mostly with face highlights.
            if near<3 or rec['light']>=73 or rec['score']<.72:
                continue
        if k=='skin' and (not 0<=primary[0]<=20 or not -1<=primary[1]<=24 or rec['score']<.695):
            continue
        def add(m,tone,role):
            result.append((m,dict(key=key,material=k,part=role,ab=[round(float(t),4) for t in tone],
                                  pixels=int(m.sum()))))
        # Estimate broad tonal zones on this scan. Do not copy geometry from a source page.
        samples=gray[where]
        low,high=np.percentile(samples,[20,75])
        contrast=rec['light']-rec['shade_light']
        if (k!='hair' and high-low>=26 and contrast>=8 and
                np.linalg.norm(shadow-primary)<=17 and np.linalg.norm(shadow-primary)>2.4):
            cut=min(low+(high-low)*.48,np.percentile(samples,47))
            dark=where&(gray<cut)
            bright=where&~dark
            if tiled(dark)>=7 and tiled(bright)>=7:
                add(bright,primary,'light')
                add(dark,shadow,'shadow')
                continue
        add(where,primary,'all')
    return result
