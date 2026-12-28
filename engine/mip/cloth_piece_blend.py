"""Transfer chroma inside visible garment contours, keeping the native pixel grid."""
import numpy as np
import cv2

from . import cloth_pieces as pieces, cloth_colour as colour, cloth_raster, moss_light, press_light
from .wardrobe import check,confidence

VERSION='moss-piece-assembly-2'


def coherent(lab):
    """Four-neighbour graph across previously smooth pixels. Prevent a jagged edge halfway through a fold."""
    h,w=lab.shape[:2]
    graph=np.zeros((2*h-1,2*w-1),np.uint8)
    graph[::2,::2]=1
    for axis,space in ((0,np.s_[1::2,::2]),(1,np.s_[::2,1::2])):
        d=np.diff(lab,axis=axis)
        graph[space]=(np.abs(d[:,:,0])<1.6)&(d[:,:,1]**2+d[:,:,2]**2<1.1**2)
    _,ids=cv2.connectedComponents(graph,connectivity=4)
    return ids[::2,::2].copy()


def absorb(labels,components,forbidden):
    """Require one unambiguous colour decision per visually smooth component at its boundary."""
    active=labels>0
    size=np.bincount(components.ravel())
    votes=np.bincount(components[active],minlength=len(size))
    protected=np.bincount(components[forbidden],minlength=len(size))>0
    selected=np.zeros(len(size),labels.dtype)
    selected[components[active]]=labels[active]
    multiple=np.zeros(len(size),bool)
    different=active&(labels!=selected[components])
    multiple[components[different]]=True
    partial=(votes<size)&(votes>0)
    grow=(votes>.75*size)&(size-votes<800)
    safe=partial&grow&~protected&~multiple
    # A pinhole between two seeds can otherwise undo a large panel of one flat
    # colour in settle(). Only fill unassigned pixels. Never relabel a seed.
    pinholes=partial&multiple&~protected&(size-votes<=2)&(votes>=2000)
    if pinholes.any():
        ids=components[pinholes[components]&active]
        marks=labels[pinholes[components]&active]
        stride=int(labels.max())+1
        keys,counts=np.unique(ids.astype(np.int64)*stride+marks,return_counts=True)
        major=counts>=.999*votes[keys//stride]
        chosen=keys[major]//stride
        selected[chosen]=keys[major]%stride
        safe[chosen]=True
    reject=protected|(partial&~safe&~(multiple&(votes>.98*size)))
    answer=labels.copy()
    part=safe[components]&~active
    answer[part]=selected[components[part]]
    answer[reject[components]]=0
    return answer


def matches_fold(gray,lab,labels,group,bounds,core):
    """Two original seeds must agree before rescuing a sliver near lettering or highlights."""
    pad=int(.108*min(gray.shape))
    y,x=(slice(max(0,s.start-pad),s.stop+pad) for s in bounds)
    ref=np.median(lab[bounds][core],axis=0)
    value=np.median(gray[bounds][core])
    if not 54<value<232 or np.linalg.norm(ref[1:])<5:
        return None
    agrees=[]
    for j in group:
        picked=(labels[y,x]==j)&(gray[y,x]>50)&(gray[y,x]<232)
        if picked.sum()<max(140,core.sum()*.45):
            continue
        colour=np.median(lab[y,x][picked],axis=0)
        if (np.linalg.norm(ref[1:]-colour[1:])<3.6 and abs(ref[0]-colour[0])<6
                and abs(float(value)-np.median(gray[y,x][picked]))<18):
            agrees.append(j)
    return agrees if len(agrees)>1 else None


def cloth_border(gray,lab,labels,zones,choices,owner):
    """Grow up to the ink. Thin gaps need the same garment on opposite sides."""
    vacant=labels==0
    open_space=vacant&(zones==0)&(gray>44)&(gray<238)
    d,idx=cv2.distanceTransformWithLabels(np.uint8(vacant),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    flat=np.r_[0,np.flatnonzero(~vacant)]
    footprint=np.uint8(~vacant)
    reachable=~vacant|open_space
    for _ in range(22):
        footprint=cv2.dilate(footprint,None)&reachable
    twin=np.zeros_like(vacant)
    groups=palette_groups(choices)
    width=min(55,2*round(.017*min(gray.shape))+1)
    nearest_label=labels.ravel()[flat[idx]]
    same_tone=np.zeros_like(vacant)
    for group in groups:
        if len(group)<2:
            continue
        seeds=np.uint8(np.isin(labels,group))
        inside=(seeds!=0)&(gray>54)&(gray<232)
        if not inside.any():
            continue
        nearby=np.zeros_like(vacant)
        for shape in [(1,width),(width,1)]:
            between=cv2.morphologyEx(seeds,cv2.MORPH_CLOSE,np.ones(shape,'u1'),borderType=cv2.BORDER_REPLICATE)
            nearby|=between>0
        nearby&=np.isin(nearest_label,group)&open_space
        twin|=nearby
        tint=np.median(lab[inside,1:],axis=0)
        same_tone[nearby]=np.linalg.norm(lab[nearby,1:]-tint,axis=-1)<5.5
    valid=open_space&(((footprint>0)&(d<=10))|twin)
    near=flat[idx[valid]]
    score=np.linalg.norm(lab[valid,1:]-lab.reshape(-1,3)[near,1:],axis=1)
    accept=((score<8.5)|((score<16)&(d[valid]<2.8)))&(owner[valid]==owner.ravel()[near])
    accept|=twin[valid]&((score<11.)|same_tone[valid])&(d[valid]<=18)&(owner[valid]==0)
    labels.ravel()[np.flatnonzero(valid)[accept]]=labels.ravel()[near[accept]]
    return (twin|((d<22)&(footprint>0)))&open_space


def agreement(labels,components,choices,relief):
    """Use only previously unclaimed pixels in a coherent crease with a shared palette."""
    n=1+int(components.max())
    active=labels>0
    size=np.bincount(components.ravel(),minlength=n)
    used=np.bincount(components[active],minlength=n)
    extra=np.bincount(components[relief&~active],minlength=n)
    candidates=(size>used)&(used>size*.40)&(size-used==extra)&(extra<800)
    if not candidates.any():
        return
    stride=len(choices)+1
    allowed=candidates[components]
    keys,counts=np.unique(components[allowed&active].astype('i8')*stride+labels[allowed&active],return_counts=True)
    top=np.zeros(n,'i4')
    np.maximum.at(top,keys//stride,counts)
    best=np.zeros(n,'u1')
    winners=keys[counts==top[keys//stride]]
    np.maximum.at(best,winners//stride,(winners%stride).astype('u1'))
    users=np.array([-1]+[rec['track'] for _,rec in choices])
    tint=np.float32([[0.,0.]]+[row['curve'][2] for p,row in choices])
    same=users[keys%stride]==users[best[keys//stride]]
    same&=np.linalg.norm(tint[keys%stride]-tint[best[keys//stride]],axis=1)<6
    best[keys[~same]//stride]=0
    rest=allowed&~active
    labels[rest]=best[components[rest]]


def soften(assigned,labels,components,blocked,relief):
    """Where the original tone continues into an unverified region, stop at its edge."""
    s=1+int(components.max())
    active=labels>0
    size=np.bincount(components.ravel(),minlength=s)
    rejected=np.bincount(components[active&(assigned==0)],minlength=s)
    beyond=np.bincount(components[(~active)&~relief],minlength=s)
    bad=np.bincount(components[blocked],minlength=s)>0
    problem=(rejected>300)&(size>2000)&(beyond>150)&~bad
    if not problem.any():
        return None
    along=problem[components]
    support=along&active
    width=max(25,round(.028*min(labels.shape)))
    d=cv2.distanceTransform(np.uint8(~(along&~active)),cv2.DIST_L2,5)
    amount=np.clip((d-2)/width,0,1)
    assigned[support]=labels[support]
    return np.where(support,amount,1.)


def palette_groups(choices):
    """An occluded wearer can have more than one visible garment."""
    groups=[]
    for j,(part,record) in enumerate(choices,1):
        if part.owner:
            continue
        colour=np.float32(record['curve'][2])
        for group in groups:
            if all(choices[k-1][1]['track']==record['track'] and
                   np.linalg.norm(np.float32(choices[k-1][1]['curve'][2])-colour)<6 for k in group):
                group.append(j)
                break
        else:
            groups.append([j])
    return groups


def fragments(gray,lab,labels,planes,choices):
    """Follow shallow creases between aligned pieces behind an occluder. No recursive spread."""
    zones,stats,per,scores=planes
    claimed={}
    for group in palette_groups(choices):
        if len(group)<2:
            continue
        seeds=np.isin(labels,group)
        d,nearest=cv2.distanceTransformWithLabels(np.uint8(~seeds),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
        origin=np.r_[0,np.flatnonzero(seeds)]
        close=d<min(gray.shape)*.043
        for n in np.unique(zones[d<min(gray.shape)*.095]):
            if not n or not max(50,.00003*gray.size)<stats[n,4]<.00138*gray.size:
                continue
            bounds=pieces.box(stats[n])
            core=zones[bounds]==n
            if np.any(labels[bounds][core]) or (np.mean(per[bounds][core]==0)<.31 and scores[n,3]<.22):
                continue
            if scores[n,1]>.145 or scores[n,2]>.03:
                continue
            samples=origin[nearest[bounds][core]]
            ranks=np.bincount(labels.ravel()[samples])
            label=int(ranks.argmax())
            region=lab[bounds][core]
            match=lab.reshape(-1,3)[samples]
            if (np.mean(close[bounds][core])<.46 or
                np.median(np.linalg.norm(region[:,1:]-match[:,1:],axis=-1))>4.5 or
                abs(np.median(region[:,0])-np.median(match[:,0]))>9 or
                abs(float(np.median(gray[bounds][core]))-np.median(gray.ravel()[samples]))>18
                or np.median(gray[bounds][core])>239):
                possible=matches_fold(gray,lab,labels,group,bounds,core)
                if not possible:
                    continue
                if label not in possible:
                    label=possible[0]
            claimed.setdefault(n,[]).append(label)
    for n,possible in claimed.items():
        if len(possible)==1:
            labels[zones==n]=possible[0]


def small_parts(gray,lab,labels,planes,choices,printed):
    """Recover folds and split sleeves. Never let a secondary piece nominate yet another one."""
    zones,stats,owner,scores=planes
    if not printed:
        fragments(gray,lab,labels,planes,choices)
        return cloth_border(gray,lab,labels,zones,choices,owner)
    margins=confidence(scores)
    occupied=set(p.number for p,_ in choices)
    claims={}
    radius=max(8,round(.053*min(gray.shape)))
    for j,(part,_) in enumerate(choices,1):
        m=labels==j
        tint=np.median(lab[m,1:],axis=0)
        band=cv2.dilate(np.uint8(m),np.ones((2*radius+1,)*2,np.uint8))
        neighbours,counts=np.unique(zones[band>0],return_counts=True)
        hull=None
        for n,count in zip(neighbours,counts):
            if (not n or n in occupied or count<65 or stats[n,4]<95
                    or stats[n,4]>max(.46*part.pixels,.008*gray.size if part.owner else 0)):
                continue
            bounds=pieces.box(stats[n])
            inside=zones[bounds]==n
            if np.mean(owner[bounds][inside]==part.owner)<.88:
                continue
            level=np.median(gray[bounds][inside])
            close=abs(level-part.grays[2])<11
            if part.owner:
                near=np.median(lab[bounds][inside,1:],axis=0)
                valid=(scores[n].argmax()==3 and margins[n]>.17 and np.linalg.norm(near-tint)<7.8
                       and (stats[n,4]<.46*part.pixels or (margins[n]>.26 and close)))
            else:
                if hull is None:
                    shape=cv2.convexHull(cv2.findNonZero(m.astype('u1')))
                    hull=cv2.fillConvexPoly(np.zeros_like(gray),shape,1)
                valid=close and np.mean(hull[bounds][inside])>.91 and margins[n]<.20
            if valid:
                claims.setdefault(n,[]).append((float(count),j))
    for n,options in claims.items():
        labels[zones==n]=max(options)[1]
    # Fill narrow contour gaps, never jump into another enclosed shape.
    vacant=labels==0
    distance,indices=cv2.distanceTransformWithLabels(np.uint8(vacant),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    valid=vacant&(zones==0)&(gray>44)&(distance<=15)
    if not valid.any():
        return
    nearest=np.r_[0,np.flatnonzero(~vacant)][indices[valid]]
    delta=np.linalg.norm(lab[valid,1:]-lab.reshape(-1,3)[nearest,1:],axis=1)
    near=(delta<8.5)|((delta<16)&(distance[valid]<2.8))
    where=np.flatnonzero(valid)[near&(owner[valid]==owner.ravel()[nearest])]
    labels.ravel()[where]=labels.ravel()[np.r_[0,np.flatnonzero(~vacant)][indices.ravel()[where]]]


def violations(old,new):
    a,b=[],[]
    for k in (0,1):
        d=np.diff(old,axis=k)
        t=np.diff(new,axis=k)
        smooth=(abs(d[:,:,0])<1.6)&(d[:,:,1]**2+d[:,:,2]**2<1.1**2)
        y,x=np.where(smooth&(t[:,:,1]**2+t[:,:,2]**2>2.1**2))
        a.append(y*old.shape[1]+x)
        b.append(a[-1]+(old.shape[1]if k==0 else 1))
    return np.concatenate(a),np.concatenate(b)


def settle(src,dest,active,components):
    """Reduce integer RGB rounding seams by local, fixed-luma updates on a checkerboard.

    If some incompatible colour targets remain, roll back just the affected
    smooth islands, never reduce the strength on the entire page.
    """
    base=colour.linear_lab(src)
    end=colour.linear_lab(dest)
    a,b=violations(base,end)
    first=len(a)
    if not first:
        return dest,dict(initial=0,reverted=0)
    h,w=src.shape[:2]
    original=src.reshape(-1,3)
    final=dest.reshape(-1,3).copy()
    old=base.reshape(-1,3)
    current=end.reshape(-1,3)
    desired=current.copy()
    values=moss_light.luma(src).ravel()
    offsets=np.array([-w,-1,1,w])
    def distance(x,z):
        return (x[...,1]-z[...,1])**2+(x[...,2]-z[...,2])**2
    def neighbours(p):
        dest=p[:,None]+offsets
        ok=(dest>=0)&(dest<len(values))&(np.abs(dest%w-p[:,None]%w)<=1)
        dest=np.clip(dest,0,len(values)-1)
        smooth=ok&(np.abs(old[p,None,0]-old[dest,0])<1.6)&(distance(old[p,None],old[dest])<1.1**2)
        return dest,smooth
    eligible=active.ravel()
    for step in range(18):
        if not len(a):
            break
        indices=np.unique(np.concatenate((a,b)))
        valid=indices[eligible[indices]]
        p=valid[(valid//w+valid%w+step)%2==0]
        if not len(p):
            continue
        nb,ok=neighbours(p)
        diff=distance(current[p,None],current[nb])
        fail=(diff>2.1**2)&ok
        strength=np.where(fail,np.where(eligible[nb],1.2,3.),.4)*ok
        avg=(strength[:,:,None]*current[nb,1:]).sum(1)/np.maximum(strength.sum(1,keepdims=True),.01)
        keep=np.clip(1.-step/15.,0,1)*.18
        target=avg*(1-keep)+current[p,1:]*keep
        shot=cloth_raster._project(original[p],target.astype('f'))
        near=nb[np.arange(len(nb)),np.argmax(np.where(ok,diff,-1),axis=1)]
        shift=final[near].astype('i2')+(values[p].astype('i2')-values[near])[:,None]
        copy=press_light.exact(np.uint8(np.clip(shift,0,255))[None],values[p][None])[0]
        samples=np.stack((shot,copy,final[p],original[p]),axis=1)
        labs=colour.linear_lab(samples)
        excess=np.maximum(distance(labs[:,:,None],current[nb][:,None])-2.1**2+.005,0)*ok[:,None]
        cost=excess.sum(2)+(excess>0).sum(2)*.07+distance(labs,desired[p,None])*.00075
        pick=np.argmin(cost,axis=1)
        final[p]=samples[np.arange(len(p)),pick]
        current[p]=labs[np.arange(len(p)),pick]
        nb,ok=neighbours(indices)
        wrong=ok&(distance(current[indices,None],current[nb])>2.1**2)
        a=np.broadcast_to(indices[:,None],nb.shape)[wrong]
        b=nb[wrong]
    removed=0
    if len(a):
        drop=np.zeros(1+components.max(),bool)
        drop[components.ravel()[a]]=True
        undo=drop[components.ravel()]
        removed=int((undo&eligible).sum())
        final[undo]=original[undo]
    return final.reshape(src.shape),dict(initial=first,reverted=removed)


def apply(gray,rgb,block,planes,choices,*,printed=False):
    check(gray.shape==block.shape==planes[0].shape==rgb.shape[:2] and
          gray.dtype==rgb.dtype==np.uint8 and rgb.shape[2:]==(3,) and block.dtype==bool and
          gray.size<=4200000 and len(choices)<=96)
    result=rgb.copy()
    labels=np.zeros_like(gray)
    summary=dict(version=VERSION,pixels=0,proposals=[])
    if not choices or block.all():
        return result,labels,summary
    blocked=block|(gray<14)|(moss_light.luma(rgb)<12)
    lab=colour.linear_lab(rgb)
    for i,(piece,record) in enumerate(choices,1):
        check(record['segment']==piece.number and piece.number>0)
        labels[planes[0]==piece.number]=i
    relief=small_parts(gray,lab,labels,planes,choices,printed)
    components=coherent(lab)
    if not printed:
        agreement(labels,components,choices,relief)
    prior=labels
    labels=absorb(prior,components,blocked)
    weight=soften(labels,prior,components,blocked,relief) if not printed else None
    for i,(part,rec) in enumerate(choices,1):
        mask=labels==i
        if mask.sum()<part.pixels*.65:
            labels[mask]=0
            continue
        curve=np.float32(rec['curve'])
        check(curve.shape==(5,2) and np.isfinite(curve).all())
        tone=np.median(curve[2:],axis=0)
        shade=curve[0]
        low,high=part.grays[[0,3]]
        if high-low<=27 or np.linalg.norm(tone-shade)>18:
            shade=tone
        ab=lab[mask,1:]
        mix=np.clip((high-gray[mask].astype('f'))/max(32,high-low),0,1)
        target=tone+(shade-tone)*mix[:,None]
        detail=ab-np.median(ab,axis=0)
        gain=np.minimum(.55,4./np.maximum(np.linalg.norm(detail,axis=1),1))
        target+=detail*gain[:,None]
        amount=(.90 if np.linalg.norm(tone)>5 else .84)*np.clip((lab[mask,0]-8)/6,0,1)
        if weight is not None:
            amount*=weight[mask]
        proposal=ab+(target-ab)*amount[:,None]
        result[mask]=cloth_raster._project(rgb[mask],proposal)
        summary['proposals'].append(dict(rec,mask=i))
    result,stats=settle(rgb,result,labels>0,components)
    changed=np.any(result!=rgb,axis=2)
    check(not (changed&((labels==0)|blocked)).any()
          and np.array_equal(moss_light.luma(rgb),moss_light.luma(result))
          and not len(violations(lab,colour.linear_lab(result))[0]))
    labels[~changed]=0
    summary.update(pixels=int(changed.sum()),smoothing=stats)
    for entry in summary['proposals']:
        entry['pixels']=int((labels==entry['mask']).sum())
    return result,labels,summary
