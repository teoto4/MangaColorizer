"""Hair-only correspondences. No face association ever changes a figure's body or clothes."""
import numpy as np
import cv2
from .wardrobe import check
from .cloth_colour import linear_lab
from . import cloth_balance as balance,cloth_memory as cm

VERSION='moss-head-colour-1'


def hairs(gray,scores,head,box,parses,nearby=()):
    """Two independent scales: rotated local part labels and a whole-scan semantic field."""
    l,t,r,b=head
    x,y,v,w=box
    check(0<=x<=l<r<=v<=gray.shape[1] and 0<=y<=t<b<=w<=gray.shape[0]
          and parses.shape==(4,w-y,v-x) and scores.shape==(*gray.shape,4))
    region=np.s_[y:w,x:v]
    prior=scores[region]
    g=gray[region]
    a,c=np.mgrid[y:w,x:v]
    square=(c>=l)&(c<r)&(a>=t)&(a<b)
    visible=((c-l)/(r-l)-.5)**2+(((a-t)/(b-t)-.53)/1.13)**2<1.
    for l2,t2,r2,b2 in nearby:
        if [l2,t2,r2,b2]!=list(head):
            visible&=~((c>=l2)&(c<r2)&(a>=t2)&(a<b2))
    counts=(parses==3).sum(0)
    other=np.isin(parses,[1,2,4,5,6,7,8,9,10]).sum(0)
    proposal=prior[:,:,2]-prior[:,:,[0,1,3]].max(2)
    strong=(counts>=2)&(other<=1)&(proposal>.055)&visible
    extent=max(130,.045*(r-l)*(b-t))
    key=strong&square
    if key.sum()<extent:
        return None
    candidate=visible&(other<2)&(((counts>=2)&(proposal>-.16))|
             ((counts>=3)&(proposal>-.30))|((counts==1)&(proposal>.19)))
    _,labels,stats,_=cv2.connectedComponentsWithStats(candidate.astype('uint8'),connectivity=8)
    hits=np.bincount(labels[key],minlength=len(stats))
    valid=(hits>max(50,.014*key.sum()))&(stats[:,4]>126)
    valid[0]=False
    valid=valid[labels]
    if valid.sum()<extent:
        return None
    # Admit fine highlighted strands across parser disagreements only within closed ink cells.
    zones,area=cm.zones(cm.screen_structure(g))
    common=np.bincount(zones[valid],minlength=len(area))
    rivals=np.bincount(zones[(other>=2)|(proposal<-.19)],minlength=len(area))
    grow=(common>=.56*area[:,4])&(rivals<.13*area[:,4])&(common>28)
    grow[0]=False
    weft=valid|(grow[zones]&visible&(other<3))
    mask=np.zeros_like(gray,bool)
    mask[region]=weft
    core=np.zeros_like(gray,bool)
    core[region]=strong&square&weft
    return mask,core


def gray_profile(gray,core):
    values=gray[core]
    check(values.size>0)
    return dict(light=round(float(np.median(values)),2),deep=round(float(np.percentile(values,25)),2),
                dark=round(float((values<47).mean()),4),support=int(values.size))


def sample(rgb,core):
    check(core.any() and rgb.shape==(*core.shape,3))
    values=linear_lab(rgb[core].reshape(-1,1,3))[:,0]
    useful=values[(values[:,0]>12)&(values[:,0]<89)]
    if len(useful)<max(115,.28*len(values)):
        return None
    centre=np.median(useful,axis=0)
    spread=float(np.median(np.linalg.norm(useful[:,1:]-centre[1:],axis=-1)))
    return dict(ab=[round(float(t),3) for t in centre[1:]],light=round(float(centre[0]),3),
                spread=round(spread,3),support=len(useful))


def strand_vector(tokens,mask):
    """Match the actual visible hair, never the pose, condition or entire frame."""
    check(tokens.ndim==3 and np.isfinite(tokens).all() and mask.dtype==bool and bool(mask.any()))
    weight=cv2.resize(mask.astype('f'),tokens.shape[:2][::-1],interpolation=cv2.INTER_AREA)
    mean=np.average(tokens.reshape(-1,tokens.shape[2]),axis=0,weights=weight.ravel()**2)
    return mean/max(1.e-6,float(np.linalg.norm(mean)))


def candidate(row):
    seen=row['source']
    rgb=row['lab']
    return bool(rgb and row['aligned']>=.85 and row['head']['score']>=.68 and
                65<=seen['light']<=221 and seen['dark']<.42 and seen['support']>=239 and
                15<rgb['light']<85 and rgb['spread']<10 and np.linalg.norm(rgb['ab'])<=49)


def agree(a,b,subject,rows,distances):
    """Only direct matches vote. Hair-only witnesses from unrendered scans may support a weak view."""
    first=subject[a]
    second=subject[b]
    x,y=rows[a],rows[b]
    if x['page']==y['page'] or abs(first['source']['light']-second['source']['light'])>61:
        return
    median,worst=distances
    d=float(median[a,b])
    maximum=float(worst[a,b])
    affinity=float(first['vector']@second['vector'])
    if d>.104 or maximum>.135 or affinity<.50:
        return
    witnesses=set()
    for j,key in enumerate(rows):
        if (key['page'] not in (x['page'],y['page']) and key['score']>=.60 and
                max(median[j,a],median[j,b])<.095 and max(worst[j,a],worst[j,b])<.132):
            witnesses.add(key['page'])
    # Two independent views are sufficient for a very close pair. Otherwise
    # require agreement with two additional pages, not an indirect path.
    if not (d<.07 and maximum<.11 and affinity>.53) and len(witnesses)<2:
        return
    return dict(face=round(d,5),worst=round(maximum,5),texture=round(affinity,5),
                pages=sorted(witnesses))


def groups(rows,dists,subject):
    """Make disjoint, completely linked groups. Same-page duplicates need cross-page witnesses."""
    check(dists.shape==(4,len(rows),len(rows)) and np.isfinite(dists).all())
    check(all(0<=j<len(rows) and r['head']==rows[j] for j,r in subject.items()))
    eligible=sorted(j for j,r in subject.items() if candidate(r))
    med=np.median(dists,0)
    worst=dists.max(0)
    edges={}
    for n,a in enumerate(eligible):
        for b in eligible[n+1:]:
            obs=agree(a,b,subject,rows,(med,worst))
            if obs:
                edges[a,b]=obs
    def support(a,b):
        if rows[a]['page']==rows[b]['page']:
            frame=rows[a].get('frame')
            if frame is not None and frame==rows[b].get('frame'):
                return False
            if rows[a]['figure'] and rows[a]['figure']==rows[b]['figure']:
                return False
            return med[a,b]<.10 and worst[a,b]<.135 and subject[a]['vector']@subject[b]['vector']>.52
        return tuple(sorted((a,b))) in edges
    sets=[]
    for a,b in sorted(edges,key=lambda k:(edges[k]['face']-.05*edges[k]['texture'],k)):
        if any(a in g or b in g for g in sets):
            continue
        selected=[a,b]
        for j in sorted(eligible,key=lambda v:(max(med[a,v],med[b,v]),v)):
            if (j in selected or any(j in g for g in sets) or not all(support(j,k) for k in selected)):
                continue
            selected.append(j)
        # Reject a portrait with an equally plausible, incompatible rival in the same chapter.
        uncertain=False
        for j in selected:
            voted=[k for k in selected if rows[j]['page']!=rows[k]['page']]
            if not voted:
                uncertain=True
                break
            for other in eligible:
                if other in selected or not support(j,other) or rows[j]['page']==rows[other]['page']:
                    continue
                if med[j,other]<min(med[j,k] for k in voted)+.013:
                    uncertain=True
        if not uncertain:
            sets.append(selected)
    return sets,edges


def palette(group,subject):
    """One vote per page for saturation. Prefer the less ambiguous rendered colour over weak tint."""
    check(len(group)==len(set(group)) and len({subject[j]['head']['page'] for j in group})>=2)
    by_page={}
    for j in group:
        row=subject[j]
        check(candidate(row))
        by_page.setdefault(row['head']['page'],[]).append(row)
    chart=[]
    for page,records in sorted(by_page.items()):
        ab=np.float32([s['lab']['ab'] for s in records])
        centre=np.median(ab,0)
        if np.max(np.linalg.norm(ab-centre,axis=1))>13:
            return
        chart.append(centre)
    points=np.array(chart)
    intensity=np.linalg.norm(points,axis=1)
    useful=intensity>10
    if not useful.any():
        return
    if sum(useful)>=2:
        angles=points[useful]/intensity[useful,None]
        if (angles@angles.T).min()<.15:
            return
    votes=points[useful]
    average=np.median(votes,axis=0)
    length=np.linalg.norm(average)
    if length<7:
        return
    # Keep variation but do not amplify an isolated neon guess.
    amount=np.clip(np.median(intensity[useful]),9,29)
    tone=average*(amount/length)
    return dict(ab=[round(float(t),3) for t in tone],pages=len(chart),samples=sorted(group),
                observed=points.round(4).tolist(),hypothesis=True)


def harmonise(rgb,mask,measured,proposal):
    """Preserve shading and reject ink, paper, unregistered regions and extreme colour disagreement."""
    check(rgb.dtype==np.uint8 and mask.shape==rgb.shape[:2] and mask.dtype==bool and proposal['pages']>=2)
    start=linear_lab(rgb)
    a=start[:,:,1:]
    basis=np.float32(measured['ab'])
    goal=np.float32(proposal['ab'])
    check(goal.shape==basis.shape==(2,) and np.linalg.norm(goal)<31)
    length=float(np.linalg.norm(goal-basis))
    if length<4.2 or length>33 or mask.sum()<210:
        return rgb.copy(),dict(pixels=0,reason='drift outside range')
    level=start[:,:,0]
    distance=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,3)
    residual=np.linalg.norm(a-basis,axis=2)
    limit=min(18.,max(9.,measured['spread']*2.7))
    alpha=np.clip((limit+8.-residual)/9.,0.,1.)
    alpha*=np.clip(.30+distance/2.5,0,1)*np.clip((level-6.)/18,0,1)*np.clip((94.-level)/18,0,1)
    alpha*=np.clip((53.-np.abs(level-measured['light']))/21.,0,1)
    # A near-neutral highlight has less chroma than the body of the lock.
    intensity=np.linalg.norm(a,axis=2)
    alpha*=np.clip((intensity+1.)/max(2.5,float(np.linalg.norm(basis))*.60),.32,1.)
    active=mask&(alpha>.04)
    if not active.any():
        return rgb.copy(),dict(pixels=0,reason='no support')
    requested=start[active]
    requested[:,1:]+=(goal-basis)*alpha[active,None]*.93
    changed=np.rint(cv2.cvtColor(requested[None],cv2.COLOR_LAB2RGB)[0]*255).clip(0,255).astype('uint8')
    observed=linear_lab(changed.reshape(-1,1,3))[:,0]
    valid=np.abs(observed[:,0]-requested[:,0])<=.54
    out=rgb.copy()
    changed[~valid]=out[active][~valid]
    out[active]=changed
    check((out[~mask]==rgb[~mask]).all())
    return out,dict(pixels=int(np.any(out!=rgb,2).sum()),gap=round(length,3),rejected=int((~valid).sum()))


def detail(gray,rgb,mask,core,head,box,parses,nearby,measured):
    """Grow over disputed fringes only when ink, paint, geometry and a local vote agree.

    Never use a generated colour to create a new region or make an identity match.
    """
    check(rgb.shape==(*gray.shape,3) and core.shape==mask.shape==gray.shape and
          mask.dtype==core.dtype==bool and not (core&~mask).any())
    l,t,r,b=head
    x,y,v,w=box
    area=np.s_[y:w,x:v]
    h=b-t
    g=gray[area]
    lab=linear_lab(rgb[area])
    light=lab[:,:,0]
    c=core[area]
    local=mask[area]
    yy,xx=np.mgrid[y:w,x:v]
    eligible=(xx>=l-.12*(r-l))&(xx<r+.12*(r-l))&(yy>=t-.12*h)&(yy<b+.05*h)
    for l2,t2,r2,b2 in nearby:
        if [l2,t2,r2,b2]!=list(head):
            eligible&=~((xx>=l2)&(xx<r2)&(yy>=t2)&(yy<b2))
    distance=np.linalg.norm(lab[:,:,1:]-np.asarray(measured['ab'],'f'),axis=2)
    spread=max(5.5,min(9.5,2.2*measured['spread']))
    same=(distance<spread)&(np.abs(light-measured['light'])<25)
    safe_band=(g>=max(16,np.percentile(g[c],8)-15.))&(g<=min(246,np.percentile(g[c],96)+12.))
    hair=(parses==3).sum(0)
    # A confident non-hair majority always wins. Two opposing votes can tie on a small face.
    veto=np.isin(parses,[1,2,4,5,6,7,8,9,10]).sum(0)
    support=(hair>=1)&(veto<=2)&eligible&same&safe_band
    item=local&same
    grow=support|item
    radius=max(1,min(4,round(h*.011)))
    bridge=cv2.dilate(np.uint8(grow),np.ones((2*radius+1,)*2,np.uint8))
    _,marks=cv2.connectedComponents(bridge,connectivity=8)
    hits=np.bincount(marks[item],minlength=int(marks.max()+1))
    hits[0]=0
    include=support&(hits[marks]>=max(23,.012*c.sum()))
    out=mask.copy()
    out[area]|=include
    return out


def strand_lock(gray,rgb,core,expanded,head,box,parses,measured):
    """Keep ambiguous facial features, lips, collars and unrelated shoulders out of the paint."""
    l,t,r,b=head
    x,y,v,w=box
    area=np.s_[y:w,x:v]
    h=b-t
    g=gray[area]
    lab=linear_lab(rgb[area])
    light=lab[:,:,0]
    c=core[area]
    local=expanded[area]
    yy,xx=np.mgrid[y:w,x:v]
    inside=(xx>=l)&(xx<r)&(yy>=t)&(yy<b)
    hair=(parses==3).sum(0)
    skin=(parses==1).sum(0)
    other=np.isin(parses,[2,4,5,6,7,8,9,10]).sum(0)
    distance=np.linalg.norm(lab[:,:,1:]-np.asarray(measured['ab'],'f'),axis=2)
    likely=(distance<=max(6.5,2.*measured['spread']))&(np.abs(light-measured['light'])<23.)
    # Preserve groups of facial features inside enclosed gaps. A foreground curl
    # crossing the face needs all four views and an in-family colour.
    border=inside&(skin>=2)
    points=cv2.findNonZero(np.uint8(border))
    if points is not None and len(points)>=max(.015*(r-l)*(b-t),32):
        face=np.zeros(g.shape,'uint8')
        cv2.fillConvexPoly(face,cv2.convexHull(points),1)
        radius=max(1,round(h*.022))
        face=cv2.dilate(face,np.ones((radius*2+1,)*2,np.uint8))>0
    else:
        face=border.copy()
    main=local&((~face&(skin==0))|((hair==4)&likely)|((hair>=3)&c&(skin==0)))
    strand=(hair>=3)&(other==0)&(skin<=1)&inside&likely&(g<210)&(light<measured['light']+9.)
    main|=strand&local
    # Conflicting person logits occur on fringes of very small heads.
    # Require proximity to an uncontested lock and close light as well as tint.
    uncertain=inside&local&~face&likely&(hair>=1)&(other==0)
    confident=likely&c
    distance2=cv2.distanceTransform(np.uint8(~confident),cv2.DIST_L2,3)
    main|=uncertain&(distance2<h*.18)
    # Distinctive hair colours are separable from the visible face even when
    # rotations disagree. Never use this exception for a similar skin palette.
    definite=(skin>=3)&inside&~local&(light>22)&(light<94)
    if definite.sum()>max(85,.02*inside.sum()):
        facial=np.median(lab[definite],axis=0)
        separation=np.linalg.norm(facial[1:]-measured['ab'])
        difference=np.linalg.norm(lab[:,:,1:]-facial[1:],axis=-1)
        if separation>14:
            main|=inside&local&(hair>=1)&(other==0)&(skin<3)&(distance<8)&(
                np.abs(light-measured['light'])<31)&(difference>distance+9)&(distance2<h*.28)
            # Individual stray votes on the interior of a lock must not
            # leave isolated pixels of the old colour. Require a local majority,
            # agreement with the generated hair and separation from facial skin.
            span=max(5,min(15,round(h*.022)*2+1))
            density=cv2.blur(main.astype('f'),(span,span))
            main|=inside&(hair>=1)&(skin<=3)&(distance<9.5)&(difference>distance+9)&(
                np.abs(light-measured['light'])<29)&(distance2<h*.31)&(density>.39)&(g<235)
    main&=inside|((other==0)&(hair>=2)&(skin==0)&
                  (distance<max(7.,measured['spread']*2.7))&(np.abs(light-measured['light'])<32.))
    main&=((g>15)|likely)&(g<252)
    # Keep detached specks out of nearby ink, ears and captions.
    _,components,stats,_=cv2.connectedComponentsWithStats(main.astype('uint8'),connectivity=8)
    keep=stats[:,4]>=max(12,round(h*.095))
    keep[0]=False
    main=keep[components]
    out=np.zeros_like(core)
    out[area]=main
    return out


def followers(groups,rows,dists,subject):
    """A repeated view in a separate panel may receive a palette but never vote twice."""
    known=set(j for g in groups for j in g)
    med=np.median(dists,0)
    worst=dists.max(0)
    result={}
    for j in sorted(subject):
        if j in known or not candidate(subject[j]):
            continue
        face=rows[j]
        answers=[]
        for i,group in enumerate(groups):
            same=[k for k in group if rows[k]['page']==face['page']]
            distant=[k for k in group if rows[k]['page']!=face['page']]
            if not same or not distant or face.get('frame') is None:
                continue
            if any(rows[k].get('frame') in (face['frame'],None) or
                   (face['figure'] and rows[k]['figure']==face['figure']) for k in same):
                continue
            sprite=subject[j]
            def affinity(k):
                return float(sprite['vector']@subject[k]['vector'])
            if not any(med[j,k]<.063 and worst[j,k]<.089 and affinity(k)>.74 and
                       np.linalg.norm(np.float32(sprite['lab']['ab'])-subject[k]['lab']['ab'])<9
                       for k in same):
                continue
            if not all(med[j,k]<.10 and worst[j,k]<.13 and affinity(k)>.52 and
                       abs(sprite['source']['light']-subject[k]['source']['light'])<53 for k in group):
                continue
            if any(med[j,k]<.083 for k in known if k not in group):
                continue
            answers.append(i)
        if len(answers)==1:
            result[j]=answers[0]
    return result


def exclusive(rows,shape):
    """An overlap belongs to neither portrait. Work only on bounded native rectangles."""
    count=np.zeros(shape,np.uint16)
    for row in rows:
        l,t,r,b=row['rect']
        check(0<=l<r<=shape[1] and 0<=t<b<=shape[0] and row['mask'].shape==(b-t,r-l)
              and row['mask'].dtype==bool)
        count[t:b,l:r]+=row['mask']
    return count==1
