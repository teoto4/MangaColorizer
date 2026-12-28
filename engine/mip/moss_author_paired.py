"""Frozen-source, paired-view training for the MOSS author adapter.

A second view may identify a failure but can never supply the colour target.
All crops, including partial-cell offsets, are in original print coordinates.
"""
import random
from collections import defaultdict

import torch
from torch.nn.functional import grid_sample
from .moss_author import require

VERSION='moss-author-paired-1'
CELL=16
MARGIN=24
STRENGTH=.075


def overlap(a,b):
    x,y,w,h=a
    u,v,r,s=b
    dx=max(0,min(x+w,u+r)-max(x,u)-2*MARGIN)
    dy=max(0,min(y+h,v+s)-max(y,v)-2*MARGIN)
    return dx*dy/max(w*h,r*s)


def rounds(study,bank,steps,seed):
    """Pick one real overlap per print, reversing the observer every second pass."""
    train={p['sha256'] for p in study['split']['train']}
    for part in ('validation','test','evaluation'):
        require(train.isdisjoint(p['sha256'] for p in study['split'][part]),'Leaked colour page')
    dataset=study['pairs']
    groups=defaultdict(list)
    seen=set()
    for i,_ in bank:
        require(type(i)==int and 0<=i<len(dataset) and i not in seen,'Bad training index')
        seen.add(i)
        p=dataset[i]
        key=p['source']['sha256']
        require(p['group']=='train' and p['source'] in study['split']['train'] and
                type(p['cue'])==bool,'Pair outside training data')
        x,y,w,h=p['crop']
        require(all(type(q)==int and q>=0 for q in (x,y,w,h)) and min(w,h)>2*MARGIN and
                w%CELL==h%CELL==0,'Unregistered view')
        groups[key].append(i)
    require(groups.keys()==train and train and 0<steps<=len(train)*2,'Invalid paired schedule')
    picks=[]
    rng=random.Random(seed)
    for k in sorted(groups):
        options=[]
        for i in groups[k]:
            for j in groups[k]:
                p,q=dataset[i],dataset[j]
                if not p['cue'] and q['cue'] and p['mode']!=q['mode'] and p['page']==q['page']:
                    options.append((overlap(p['crop'],q['crop']),i,j))
        require(options and max(options)[0]>=.2,'No safe overlap for this print')
        _,i,j=max(options)
        picks.append((i,j) if rng.random()<.5 else (j,i))
    result=[]
    for turn in (0,1):
        rng.shuffle(picks)
        for pair in picks:
            i,j=pair[turn],pair[1-turn]
            result.append(dict(index=i,other=j,box=dataset[i]['crop'],peer_box=dataset[j]['crop'],
                               sigma=rng.uniform(.56,.94),observer=rng.uniform(.32,.50)))
    return result[:steps]


def align(value,box,peer_box):
    """Grid of source cell centres in the remote crop, never snapping to an integer."""
    x,y,w,h=box
    u,v,a,b=peer_box
    require(value.ndim==4 and value.shape[0]==1 and value.shape[-2:]==(b//CELL,a//CELL),
            'Wrong observer shape')
    def axis(size,offset,other):
        location=(torch.arange(size//CELL,device=value.device,dtype=torch.float32)+.5)*CELL
        there=location+offset
        valid=((there>=MARGIN)&(there<=other-MARGIN)&
               (location>=MARGIN)&(location<=size-MARGIN))
        return 2*there/other-1,valid
    gx,wx=axis(w,x-u,a)
    gy,wy=axis(h,y-v,b)
    ys,xs=torch.meshgrid(gy,gx,indexing='ij')
    remote=grid_sample(value.float(),torch.stack([xs,ys],dim=-1)[None],
                       mode='bilinear',align_corners=False)
    return remote,(wy[:,None]&wx[None,:])[None,None]


def consistency(pred,truth,peer,reference,weights,choice):
    """Find measurable print sensitivity, then supervise only from the real painting."""
    def norm(a):
        return a.norm(dim=1,keepdim=True)
    truth=truth.detach().to(pred)
    weights=weights.detach().to(pred)
    x,y,w,h=choice['box']
    require(pred.shape==truth.shape==(1,2,h//CELL,w//CELL) and
            weights.shape==(1,1,h//CELL,w//CELL) and peer.shape==reference.shape and
            peer.shape[1]==2,'Unaligned local view')
    with torch.no_grad():
        other,inside=align(torch.cat([peer.detach().to(pred),reference.detach().to(pred)],dim=1),
                           choice['box'],choice['peer_box'])
        observation,real=other.split(2,dim=1)
        # Interpolation close to ink, halftone edges, paper and chroma transitions
        # can blend materials. Compare the two real targets before trusting the peer.
        diff=norm(truth-real)
        valid=inside & (diff<=.22) & (norm(truth)>.30)
        err=norm(pred.detach()-truth)
        referr=norm(observation-real)
        active=valid & (referr<.54) & (err>referr+.12)
        confidence=((err-referr-.12)*2).clamp(0,1)*(1-.55*diff.clamp(0,.22)/.22)
        selected=active*confidence*weights
        counts=torch.stack([inside.sum(),valid.sum(),active.sum()]).cpu().tolist()
    delta=pred-truth
    def robust(d):
        return torch.sqrt(.0225+d.square().sum(dim=1,keepdim=True))-.15
    # Keep a floor on the denominator, avoiding a large step for one isolated pixel.
    def mean(value,mask):
        return (value*mask).sum()/mask.sum().clamp_min(.055*mask.numel())
    chroma=mean(robust(delta),selected)
    detail=pred.new_zeros(())
    for axis in (2,3):
        length=delta.shape[axis]-1
        left=selected.narrow(axis,0,length)
        right=selected.narrow(axis,1,length)
        # Penalize flattening at real local contrasts only within reliable paired cells.
        detail=detail+.5*mean(robust(torch.diff(delta,dim=axis)),torch.minimum(left,right))
    loss=.82*chroma+.18*detail
    return loss,dict(overlap=counts[0],registered=counts[1],correctable=counts[2],
                     peer_loss=float(loss.detach()))
