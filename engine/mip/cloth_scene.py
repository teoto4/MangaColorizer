"""Cross-check a flat printed sleeve against another panel and the book's own cover.

Candidates must be found in the unmodified scan. All temporal and chromatic
votes refer to source measurements or the same unaltered MOSS result.
"""
import cv2
import numpy as np
from .wardrobe import check
from .cloth_colour import linear_lab
from .cloth_balance import aligned
from .cloth_relight import structure

VERSION='moss-flat-garment-1'


def area(rect):
    x,y,u,v=rect
    return max(0,u-x)*max(0,v-y)


def intersect(a,b):
    return area((max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])))


def local_frames(heads,boxes,shape):
    """Collapse overlapping detections, but leave a face out of ambiguous panel nests."""
    h,w=shape
    unique=[]
    for b in boxes:
        check(0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h)
        if all(intersect(a,b)<.85*max(area(a),area(b)) for a in unique):
            unique.append(list(b))
    result={}
    seen=set()
    for j,r in heads.items():
        who=r['figure']
        if who in seen:
            result.pop(who,None)
            continue
        seen.add(who)
        if not who or r['score']<.68:
            continue
        options=[(k,b) for k,b in enumerate(unique) if intersect(r['head'],b)>.70*area(r['head'])]
        if len(options)!=1:
            continue
        k,box=options[0]
        result[who]=dict(panel=k,box=box,index=j,head=r['head'])
    return result


def independent(a,b):
    return a['panel']!=b['panel'] and intersect(a['box'],b['box'])<.14*min(area(a['box']),area(b['box']))


def cut(gray,owner,tags,scores,who,frame,direct):
    """Find a uniform midtone in the shoulder area with independent cloth evidence."""
    x,y,u,b=frame['head']
    l,t,r,end=frame['box']
    long=max(u-x,b-y)
    yy,xx=np.ogrid[t:end,l:r]
    grid=scores[t:end,l:r]
    g=gray[t:end,l:r]
    print_margin=grid[:,:,3]-grid[:,:,:3].max(2)
    search=(yy>b-.14*(b-y))&(yy<b+1.74*(b-y))&(np.abs(xx-(x+u)/2)<1.17*long)
    where=search&(owner[t:end,l:r]==who)&(g>70)&(g<207)&(print_margin>.12)
    if direct:
        where&=tags[t:end,l:r]==3
    if where.sum()<840:
        return
    hist=np.bincount(g[where],minlength=256)
    tone=int(np.argmax(np.convolve(hist,[1,1,1,2,3,2,1,1,1],'same')))
    filled=np.abs(g.astype('f')-tone)<=5
    support=where&filled
    total=int(support.sum())
    if not 89<=tone<=186 or total<max(800,.54*where.sum()):
        return
    n,parts,stats,_=cv2.connectedComponentsWithStats(support.astype('u1'),connectivity=8)
    if stats[1:,4].max()<max(490,.37*total):
        return
    stable=stats[:,4]>=max(40,.018*total)
    stable[0]=False
    field=np.zeros_like(gray,bool)
    field[t:end,l:r]=stable[parts]
    return dict(tone=tone,coverage=round(float(total/where.sum()),4),pixels=int(field.sum()),seed=field)


def measure(lab,where,minimum):
    if where.sum()<minimum:
        return
    a=lab[where]
    power=np.linalg.norm(a[:,1:],axis=-1)
    useful=(a[:,0]>13)&(a[:,0]<88)&(power>6)&(power<61)
    if useful.sum()<.70*len(a):
        return
    center=np.median(a[useful],axis=0)
    c=float(np.linalg.norm(center[1:]))
    spread=float(np.median(np.linalg.norm(a[useful,1:]-center[1:],axis=1)))
    if not 9<c<56 or spread>min(.42*c,10):
        return
    return center


def agreement(a,b):
    return float(np.dot(a,b)/(np.maximum(np.linalg.norm(a),1.)*np.maximum(np.linalg.norm(b),1.)))


def spread(gray,lab,owner,tags,scores,who,frame,proposal,centre,direct,elsewhere=()):
    seed=proposal['seed']
    tone=proposal['tone']
    x,y,u,b=frame['head']
    l,t,r,end=frame['box']
    limit=max(u-x,b-y)
    rect=np.s_[t:end,l:r]
    yy,xx=np.ogrid[t:end,l:r]
    window=(yy>b-.18*(b-y))&(yy<b+1.85*(b-y))&(np.abs(xx-(x+u)/2)<1.25*limit)
    g=gray[rect]
    grid=scores[rect]
    assigned=owner[rect]
    tag=tags[rect]
    L=lab[rect]
    ab=L[:,:,1:]
    power=np.linalg.norm(ab,axis=-1)
    norm=np.linalg.norm(centre[1:])
    cosine=(ab@centre[1:])/np.maximum(power*norm,1.)
    delta=np.linalg.norm(ab-centre[1:],axis=-1)
    like=(cosine>.75)&(power>max(5,.25*norm))&(delta<max(24,.81*norm))&(np.abs(L[:,:,0]-centre[0])<24)
    mass=grid[:,:,3]-grid[:,:,1]
    tissue=((assigned==who)|(assigned==0))&~np.isin(tag,[1,2])&(mass>-.09)
    # A borderless inset can overlap the next appearance of the same
    # character in the coarse ownership map. A different person remains a veto.
    if elsewhere:
        tissue|=np.isin(assigned,list(elsewhere))&(mass>.42)&(tag!=1)&(tag!=2)
    near=np.abs(g.astype('f')-tone)<=max(13,tone*.14)
    probed=seed[rect]&like
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    confirmed=window&tissue&near&like
    n,blobs,stats,_=cv2.connectedComponentsWithStats(confirmed.astype('u1'),connectivity=8)
    amount=np.bincount(blobs[probed],minlength=n)
    okay=(amount>30)&(amount>.075*stats[:,4])
    okay[0]=False
    keep=okay[blobs]
    # Seams can split one sleeve. A second piece needs the same print,
    # an adjacent contour, local ownership and the same hue, even in shadow.
    rad=max(4,round(.15*limit))
    close=cv2.distanceTransform((~keep).astype('u1'),cv2.DIST_L2,3)<=rad
    similar=window&like&near&((assigned==who)|(assigned==0))&~np.isin(tag,[1,2])
    if elsewhere:
        similar|=window&like&near&tissue
    n,blobs,stats,_=cv2.connectedComponentsWithStats(similar.astype('u1'),connectivity=8)
    second=close&similar&((grid.argmax(2)==3)|((assigned==who)&(delta<13)&(mass>-.46)))
    count=np.bincount(blobs[second],minlength=n)
    same=(count>.22*stats[:,4])&(stats[:,4]>18)
    same[0]=False
    keep|=same[blobs]
    # Only an edge strip may differ from the printed tone due to subpixel
    # displacement in the decoded RGB. Do not spread onto another object.
    outer=window&like&(tissue|similar)&(g>10)&(g<tone+42)
    for _ in range(3):
        keep|=outer&(cv2.dilate(keep.astype('u1'),kernel)>0)
    valid=np.zeros_like(gray,bool)
    valid[rect]=keep
    if valid.sum()<.72*seed.sum() or valid.sum()>seed.sum()*(2.5 if direct else 4.):
        return np.zeros_like(gray,bool)
    return valid


def tint(rgb,lab,mask,old,goal):
    """Rotate a coherent chromatic cloud to another view's hue, keeping value and shade."""
    src=lab[mask]
    prev=old[1:]
    tone=goal[1:]
    capacity=float(np.linalg.norm(tone))
    norm=float(np.linalg.norm(prev))
    delta=np.arctan2(tone[1],tone[0])-np.arctan2(prev[1],prev[0])
    co,si=np.cos(delta),np.sin(delta)
    basis=np.float32([[co,si],[-si,co]])
    gain=float(np.clip(capacity/norm,.43,1.64))
    distance=cv2.distanceTransform(mask.astype('u1'),cv2.DIST_L2,3)[mask]
    intensity=np.clip(.53+distance/2.2,0,1)*np.clip((src[:,0]-6.)/11,0,1)*np.clip((96.-src[:,0])/14,0,1)
    new=src.copy()
    new[:,1:]+=(src[:,1:]@basis*gain-src[:,1:])*intensity[:,None]
    candidate=np.uint8(np.rint(cv2.cvtColor(new[None],cv2.COLOR_LAB2RGB)[0]*255).clip(0,255))
    result=linear_lab(candidate[None])[0]
    safe=(np.abs(result[:,0]-src[:,0])<.54)&(np.linalg.norm(result[:,1:]-new[:,1:],axis=1)<2.2)
    out=rgb.copy()
    if safe.sum()<.9*len(src):
        return out
    candidate[~safe]=out[mask][~safe]
    out[mask]=candidate
    return out


def sources(track,rows,links,excluded,j,distances):
    """Compare a profile independently with original portraits in other non-cover panels."""
    q=rows[j]
    if q['score']<.76 or (q['page'],q['figure']) in links:
        return
    votes={}
    for k,item in enumerate(rows):
        if item['score']<.60 or item['page']==q['page'] or item['page'] in excluded:
            continue
        key=links.get((item['page'],item['figure']),{}).get('track')
        if not key:
            continue
        d=distances[:,j,k]
        value=.52*float(np.median(d))+.48*float(d[1])
        where=votes.setdefault(key,{})
        p=item['page']
        if value<where.get(p,(1.,))[0]:
            where[p]=(value,float(d.max()),float(d[1]))
    def cost(group):
        return float(np.median(sorted(x[0] for x in group.values())[:4]))
    pages=votes.get(track,{})
    good=[p for p,(v,m,d) in pages.items() if v<.081 and m<.14 and d<.086]
    if len(good)<6:
        return
    rivals=[cost(group) for key,group in votes.items() if key!=track and len(group)>=2]
    best=cost(pages)
    if best>.064 or (rivals and min(rivals)<best+.014):
        return
    return dict(pages=sorted(good),score=round(best,5),rival=round(min(rivals),5) if rivals else None)


def agree_portraits(a,b,distances):
    if not independent(a,b):
        return False
    d=distances[:,a['index'],b['index']]
    return bool(d[1]<.108 and np.median(d)<.103 and d.max()<.162)


def related(a,b):
    common={int(x[0]) for x in a['support']}&{int(x[0]) for x in b['support']}
    return (len(common)>=3 and abs(a['tone']-b['tone'])<=37 and
            len({x[0] for x in a['votes']}&{x[0] for x in b['votes']})>=2)


def correct(gray,rgb,owner,tags,scores,controls,spec,guide,ref,frames,match):
    """Verify repeated garments in *different* frames, without accepting a change of identity.

    One view must already agree with both the measured cover and a valid
    material control. A profile requires two additional independent portraits,
    support in the volume and a matching print and hue on this very page.
    """
    check(gray.shape==rgb.shape[:2]==owner.shape==tags.shape==scores.shape[:2]==controls.shape
          and scores.shape[2]==4 and rgb.shape[2]==3)
    output=rgb.copy()
    changes=np.zeros_like(gray,bool)
    report=[]
    if not ref or 'cloth' not in ref['tones'] or len(frames)<2:
        return output,changes,report
    track=ref['track']
    state={int(k):a for k,a in guide['figures'].items()}
    reference=np.float32(ref['tones']['cloth']['ab'])
    if not 8<np.linalg.norm(reference)<32:
        return output,changes,report
    known=[w for w,a in state.items() if w in frames and a.get('track')==track]
    if any(not independent(frames[k],frames[j]) for n,k in enumerate(known) for j in known[:n]):
        return output,changes,report
    direct={who for who in known if state[who]['mode']=='cloth' and state[who]['strong']>=5 and
            state[who]['score']<.078 and len({v[0] for v in state[who].get('support',[])})>=3 and
            spec.get('similarities',{}).get(str(who),0)>.50}
    if len(direct)<2:
        return output,changes,report
    lab=linear_lab(rgb)
    anchors={}
    assigned=set()
    for part in spec['targets']:
        if part.get('material')!='cloth' or part['person'] not in direct or part['track']!=track:
            continue
        who=part['person']
        assigned.add(who)
        mask=controls==part['key']
        check(mask.sum()==part['pixels'] and np.all(owner[mask]==who))
        if not np.allclose(reference,part['ab'],atol=.01):
            continue
        point=measure(lab,mask,2400)
        if point is None or agreement(point[1:],reference)<.84 or aligned(gray,rgb,mask)<.85:
            continue
        anchors[who]=point
    if not anchors or not direct-assigned:
        return output,changes,report
    centre=np.median(list(anchors.values()),axis=0)
    if any(np.linalg.norm(v[1:]-centre[1:])>8 for v in anchors.values()):
        return output,changes,report
    rows,links,excluded,distances=match
    eligible=[]
    flat={}
    for who in sorted(direct-assigned):
        paired=[k for k in anchors if related(state[k],state[who]) and
                agree_portraits(frames[who],frames[k],distances)]
        if not paired:
            continue
        info=cut(gray,owner,tags,scores,who,frames[who],True)
        if not info:
            continue
        old=measure(lab,info['seed'],580)
        if old is None:
            continue
        flat[who]=(info,old)
        eligible.append((who,info,old,dict(anchors=paired)))
    if not flat:
        return output,changes,report
    for who,f in frames.items():
        a=state.get(who)
        if not a or a.get('track') is not None or a['mode']!='unknown' or a['strong']<2:
            continue
        if not all(independent(frames[k],f) for k in known):
            continue
        first=[k for k in anchors if agree_portraits(f,frames[k],distances)]
        second=[k for k in flat if agree_portraits(f,frames[k],distances)]
        if not first or not second:
            continue
        support=sources(track,rows,links,excluded,f['index'],distances)
        if not support:
            continue
        info=cut(gray,owner,tags,scores,who,f,False)
        if not info:
            continue
        old=measure(lab,info['seed'],580)
        if old is None:
            continue
        witnesses=[]
        for k in second:
            other,color=flat[k]
            if (abs(info['tone']-other['tone'])<=12 and agreement(old[1:],color[1:])>.90 and
                    np.linalg.norm(old[1:]-color[1:])<21 and abs(old[0]-color[0])<20):
                witnesses.append(k)
        if witnesses:
            eligible.append((who,info,old,dict(anchors=first,printed=witnesses,portrait=support)))
    for who,prop,old,reason in eligible:
        if agreement(old[1:],centre[1:])>.59 or np.linalg.norm(old[1:]-centre[1:])<16:
            continue
        shared=[k for k in known if k!=who]
        where=spread(gray,lab,owner,tags,scores,who,frames[who],prop,old,who in direct,shared)
        if not where.any() or (changes&where).any() or (controls[where]>0).mean()>.04:
            continue
        where&=controls==0
        registered=structure(gray,rgb,where)
        if registered<.93:
            continue
        image=tint(rgb,lab,where,old,centre)
        moved=np.any(image!=rgb,axis=2)
        if moved.sum()<.8*prop['pixels']:
            continue
        after=linear_lab(image[moved][None])[0]
        if (np.max(np.abs(after[:,0]-lab[moved,0]))>.54 or
                agreement(np.median(after[:,1:],axis=0),centre[1:])<.97):
            continue
        output[moved]=image[moved]
        changes|=moved
        report.append(dict(figure=who,track=track,panel=frames[who]['panel'],proof=reason,registered=registered,
                           seed=prop['pixels'],tone=prop['tone'],pixels=int(moved.sum()),goal=centre.tolist(),
                           before=old.tolist(),after=np.median(after,axis=0).tolist()))
    check(np.array_equal(changes,np.any(rgb!=output,axis=2)))
    return output,changes,report
