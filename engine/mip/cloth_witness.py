"""Colour-compatible hair portraits with common direct witnesses on original scans."""
from itertools import combinations
import numpy as np
import cv2
from . import cloth_memory as cm,cloth_hatching as ht
from . import cloth_hair as hair
from .wardrobe import check

VERSION='moss-hair-witness-1'


def supported(rows,dists,subject,groups,edges):
    """Recover a set only when EVERY pair has independent, directly shared evidence.

    Pose A resembling B and B resembling C is insufficient. A and C must also
    share at least two other pages where the exact same head agrees with both.
    The central pose has to meet the existing, stricter match with all members.
    Already accepted groups cannot acquire, lose or exchange members.
    """
    check(dists.shape==(4,len(rows),len(rows)) and np.isfinite(dists).all())
    check(all(0<=j<len(rows) and record['head']==rows[j] for j,record in subject.items()))
    locked={j for group in groups for j in group}
    blocked=locked.copy()
    for a,b in edges:
        if a in locked or b in locked:
            blocked.update((a,b))
    candidates=[j for j in sorted(subject) if j not in blocked and hair.candidate(subject[j])]
    if len(candidates)<3:
        return [],[]
    median=np.median(dists,0)
    worst=dists.max(0)
    high=np.array([row['score']>=.60 for row in rows])
    witness={j:set(np.flatnonzero(high&(median[j]<.095)&(worst[j]<.132))) for j in candidates}
    nodes={j:set() for j in candidates}
    votes={}
    for a,b in combinations(candidates,2):
        pages=(rows[a]['page'],rows[b]['page'])
        if pages[0]==pages[1]:
            continue
        affinity=float(subject[a]['vector']@subject[b]['vector'])
        if (median[a,b]>.151 or worst[a,b]>.174 or affinity<.55 or
                abs(subject[a]['source']['light']-subject[b]['source']['light'])>57):
            continue
        shared={int(k) for k in witness[a]&witness[b] if rows[k]['page'] not in pages}
        if len({rows[k]['page'] for k in shared})<2:
            continue
        nodes[a].add(b)
        nodes[b].add(a)
        votes[a,b]=dict(pair=[a,b],views=sorted(shared),face=round(float(median[a,b]),5),
                         texture=round(affinity,5),worst=round(float(worst[a,b]),5))
    proposals={}
    for j in candidates:
        adjacent=[k for k in nodes[j] if tuple(sorted((j,k))) in edges]
        if len(adjacent)<2:
            continue
        core={j}
        for k in sorted(adjacent,key=lambda a:(-len(nodes[a]&nodes[j]),median[j,a],a)):
            if core.issubset(nodes[k]):
                core.add(k)
        if len(core)<3:
            continue
        # An alternative in the same scene that is similarly close to a
        # supporter makes the link ambiguous. Keep the unaltered MOSS result.
        rival=any(rows[a]['page']==rows[b]['page'] and any(
            median[b,k]<median[a,k]+.008 for k in (core&nodes[b]))
            for a in core for b in candidates if b not in core)
        if not rival:
            proposals.setdefault(tuple(sorted(core)),[]).append(j)
    added=[]
    records=[]
    for group in sorted(proposals,key=lambda x:(-len(x),x)):
        if locked.intersection(group):
            continue
        if any(len(g)==len(group) and set(g)&set(group) and g!=group for g in proposals):
            continue
        if not hair.palette(group,subject):
            continue
        added.append(list(group))
        records.append(dict(hypothesis=True,members=list(group),centres=sorted(proposals[group]),
                            support=[votes[pair] for pair in combinations(group,2)]))
        locked.update(group)
    return added,records



def inside_mask(gray,main,core,grid,parts):
    """Use print cells to separate a strand from a forehead even when parsers agree on hair."""
    check(gray.ndim==2 and main.shape==core.shape==gray.shape and
          main.dtype==core.dtype==bool and grid.shape==(*gray.shape,4) and
          parts.shape==(4,*gray.shape) and parts.dtype==np.uint8)
    if not core.any() or min(gray.shape)<24:
        return np.zeros_like(core)
    votes=(parts==3).sum(0)
    other=((parts!=0)&(parts!=3)).sum(0)
    semantic=grid.argmax(2)==2
    distance=np.abs(gray.astype('f')-np.median(gray[core]))
    ids,stats=cm.zones(cm.screen_structure(gray))
    size=stats[:,4]
    def average(data):
        return np.bincount(ids.ravel(),weights=data.ravel(),minlength=len(size))/np.maximum(size,1)
    cover=average(main)
    jitter=average(distance)
    whole=(cover>.49)&(average(core)>.18)&(average(semantic)>.35)&(jitter<39)
    extended=(cover>.70)&(average(votes>=3)>.66)&(jitter<32)
    reliable=(size>=13)&(whole|extended)
    reliable[0]=False
    area=reliable[ids]
    bad=(~area)&(ids>0)&((size[ids]>=27)|(cover[ids]<.3))
    close=cv2.dilate(area.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))>0
    danger=cv2.dilate(bad.astype('uint8'),np.ones((7,7),'uint8'))>0
    safe=(~danger)&(((votes>=3)&(other==0))|(semantic&(other<=1)))&((ids==0)|(size[ids]<13))
    support=area|(safe&close)
    # Continuous locks interrupted by dark printed lines need dense neighbourhood agreement.
    definite=main&((votes>=3)|semantic)&(other==0)&(distance<30)&(core|(votes>=3))
    exposed=main&(semantic|(votes>=3))&(other==0)&~danger
    density=cv2.blur(definite.astype('f'),(17,17))
    occupied=cv2.blur(main.astype('f'),(19,19))
    support|=exposed&((density>.19)|(occupied>.78))
    support|=definite&(density>.56)&(occupied>.72)
    support|=main&semantic&(occupied>.84)&(other<2)&(cover[ids]>.75)&(jitter[ids]<40)
    _,labels,boxes,_=cv2.connectedComponentsWithStats(np.uint8(main&support),connectivity=8)
    keep=boxes[:,4]>=max(23,round(max(gray.shape)*.18))
    keep[0]=False
    return keep[labels]


def refine(gray,rgb,grid,parts,box,core,main,prior,basis):
    """Extend across a portrait edge only along connected, independently supported print cells.

    All arrays cover the same padded portrait. The core stays inside the detected head.
    Confidence and existing MOSS colour can veto a transfer. They cannot create a new identity.
    """
    check(gray.dtype==np.uint8 and gray.ndim==2 and rgb.shape==(*gray.shape,3) and rgb.dtype==np.uint8)
    check(grid.shape==(*gray.shape,4) and np.isfinite(grid).all() and
          parts.shape==(4,*gray.shape) and parts.dtype==np.uint8 and parts.max()<=11)
    check(main.shape==core.shape==prior.shape==gray.shape and main.dtype==core.dtype==prior.dtype==bool)
    x,y,r,b=box
    check(0<=x<r<=gray.shape[1] and 0<=y<b<=gray.shape[0])
    inside=np.zeros_like(main)
    loc=np.s_[y:b,x:r]
    inside[loc]=True
    check(not (core&~inside).any())
    keep=np.zeros_like(main)
    keep[loc]=inside_mask(gray[loc],main[loc],core[loc],grid[loc],parts[:,y:b,x:r])
    if not keep.any():
        return keep
    lab=hair.linear_lab(rgb)
    difference=np.linalg.norm(lab[...,1:]-np.float32(basis['ab']),axis=2)
    light=np.abs(lab[...,0]-basis['light'])
    level=np.abs(gray.astype('f')-np.median(gray[core]))
    votes=(parts==3).sum(0)
    veto=((parts!=0)&(parts!=3)).sum(0)
    sep=grid[:,:,2]-grid[...,[0,1,3]].max(2)
    anchors=keep&(difference<7)&(light<25)
    thickness=cv2.blur(anchors.astype('f'),(17,17))
    keep&=~(((difference>10.5)|(light>34))&(thickness<.26))
    keep&=~((sep<.016)&(cv2.blur(keep.astype('f'),(5,5))<.32)&(thickness<.38))
    if not keep.any() or inside.all():
        return keep
    outside=~inside&(veto==0)
    match=(difference<max(6.5,min(9.5,basis['spread']*2.35)))&(light<26.)&(level<57.)
    strong=match&(((votes>=2)&(sep>-.05))|((sep>.11)&(votes>=1)))
    field=outside&strong&prior
    ids,stats=cm.zones(cm.screen_structure(gray))
    likely=(difference<6.)&(light<24)&(level<52)&(sep>0)&(veto==0)
    counts=np.bincount(ids[likely],minlength=len(stats))
    relevant=(counts>=max(16,round(gray.shape[0]*.036)))&(counts>stats[:,4]*.68)
    relevant[0]=False
    nearby=cv2.dilate(np.uint8(relevant[ids]),np.ones((7,7),'uint8'))>0
    field|=outside&nearby&(difference<7.5)&(light<26)&(level<58)&(sep>-.04)
    thick=cv2.dilate(np.uint8(field|keep),np.ones((7,7),'uint8'))
    count,labels=cv2.connectedComponents(thick,connectivity=8)
    hits=np.bincount(labels[keep],minlength=count)
    keep|=field&(hits[labels]>max(27,keep.sum()*.004))
    check(not (keep&~inside&(veto>0)).any() and not (keep&inside&~main).any())
    return keep


def avoid_overlap(subjects,updates,shape):
    """A proposal can never free a previously contested pixel for an existing group."""
    if not updates:
        return
    check(set(updates)<=set(subjects) and len({r['index'] for r in subjects.values()})==1)
    unique=hair.exclusive(subjects.values(),shape)
    busy=np.zeros(shape,bool)
    for record in subjects.values():
        x,y,r,b=record['rect']
        busy[y:b,x:r]|=record['mask']
    for j,item in subjects.items():
        x,y,r,b=item['rect']
        old=item['mask']
        allowed=old&unique[y:b,x:r]
        if j in updates:
            check(updates[j].shape==old.shape and updates[j].dtype==bool)
            allowed=updates[j]&(allowed|~busy[y:b,x:r])
        item['mask']=allowed
    # hb.paint also excludes any overlap between two *new* extensions.


def contract(raw,changed,labels,records,subjects,goals):
    """Taper a new correction near a soft boundary. Earlier accepted masks remain untouched."""
    surface=np.zeros_like(labels,bool)
    for item in records['heads']:
        j=item['portrait']
        if 'links' not in goals.get(j,{}) or not item['pixels']:
            continue
        data=subjects[j]
        x,y,r,b=data['rect']
        # Include the outside neighbours at the crop border in the continuity check.
        box=np.s_[max(y-2,0):b+2,max(x-2,0):r+2]
        original=raw[box]
        picked=labels[box]==j+1
        check(item['pixels']==int(picked.sum()))
        coloured=original.copy()
        coloured[picked]=changed[box][picked]
        proposal=ht.limit_transition(hair.linear_lab(original),hair.linear_lab(coloured),
                                     original,coloured,picked)
        actual=np.any(proposal!=original,2)
        check(not (actual&~picked).any())
        light=np.abs(hair.linear_lab(proposal)[:,:,0]-hair.linear_lab(original)[:,:,0])
        proposal[light>.54]=original[light>.54]
        actual=np.any(proposal!=original,2)
        changed[box][picked]=proposal[picked]
        labels[box][picked&~actual]=0
        surface[box]|=actual
        item['pixels']=int(actual.sum())
        item['after']=hair.sample(changed[y:b,x:r],data['core'])
    if surface.any():
        check(np.array_equal(labels>0,np.any(raw!=changed,2)))
    records['pixels']=int((labels>0).sum())
    return surface
