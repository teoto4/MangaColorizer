"""Measure how an artist treats a light key on an otherwise ink-black hairstyle."""
import numpy as np
from .wardrobe import check
from .cloth_colour import linear_lab

VERSION='moss-author-highlights-1'


def portrait(rect,score):
    x,y,r,b=rect
    return dict(head=list(rect),face=[x+(r-x)//8,y+(b-y)//6,r-(r-x)//8,b],score=float(score))


def sample(rgb,grid,rect):
    x,y,r,b=rect
    h,w=b-y,r-x
    check(0<=x<r<=rgb.shape[1] and 0<=y<b<=rgb.shape[0] and grid.shape==(*rgb.shape[:2],4))
    scores=grid[y:b,x:r]
    lab=linear_lab(rgb[y:b,x:r])
    ny,nx=np.ogrid[0:1:complex(h),0:1:complex(w)]
    take=((scores[:,:,2]-scores[:,:,[0,1,3]].max(2)>.12)&(ny<.42)&(nx>.08)&(nx<.93))
    a=lab[take]
    if len(a)<max(820,.11*w*h):
        return
    median=np.median(a,axis=0)
    if median[0]<8 and np.percentile(a[:,0],65)<12 and np.linalg.norm(median[1:])<8:
        return dict(role='black',area=len(a),tone=median.tolist())
    selected=a[(a[:,0]>12)&(a[:,0]<75)]
    if not (22<median[0]<65 and np.linalg.norm(median[1:])<10 and len(selected)>=max(800,.7*len(a))):
        return dict(role='other',area=len(a),tone=median.tolist())
    v=np.percentile(selected[:,0],[10,25,50,75,90])
    tone=np.median(selected,axis=0)
    deviation=np.median(np.linalg.norm(selected[:,1:]-tone[1:],axis=-1))
    if v[-1]-v[0]<4 or v[-1]-v[0]>35 or deviation>5:
        return dict(role='other',area=len(a),tone=median.tolist())
    return dict(role='light',area=len(selected),tone=tone.tolist(),spread=float(deviation),values=v.tolist())


def measure(heads,distances):
    """Use one independent match per page. These are style examples, never identity keys."""
    n=len(heads)
    check(distances.shape==(4,n,n) and np.isfinite(distances).all())
    useful=[]
    for j,row in enumerate(heads):
        v=row.get('sample')
        if not v or v['role']!='light':
            continue
        black={}
        rivals={}
        for k,r in enumerate(heads):
            if k==j or not r.get('sample') or r['page']==row['page']:
                continue
            d=distances[:,j,k]
            if d[1]>.11 or np.median(d)>.119 or d.max()>.155:
                continue
            value=float(.5*d[1]+.5*np.median(d))
            pages=black if r['sample']['role']=='black' else rivals
            if value<pages.get(r['page'],(1.,))[0]:
                pages[r['page']]=(value,k)
        near=sorted(black.values())
        if len(near)<4 or near[0][0]>.082 or near[3][0]>.102:
            continue
        other=sorted(rivals.values())
        if len(other)>2 and np.mean([x[0] for x in other[:3]])<np.mean([x[0] for x in near[:3]])+.006:
            continue
        # The proposed dark donors should already recognise one another.
        keep=[]
        for q,k in near:
            if sum(np.median(distances[:,k,m])<.084 and distances[1,k,m]<.10 for _,m in near if k!=m)>=2:
                keep.append(k)
        if len(keep)>=4:
            useful.append(dict(index=j,source=row['page'],tone=v['tone'],values=v['values'],donors=keep))
    if not useful:
        return None
    samples=np.float32([v['tone'] for v in useful])
    centre=np.median(samples,axis=0)
    if np.max(np.linalg.norm(samples-centre,axis=-1))>11:
        return
    return dict(tone=centre.tolist(),levels=np.median([v['values']for v in useful],axis=0).tolist(),
                examples=useful,source_count=len({v['source'] for v in useful}))
