"""Learn the author's facial accent from ink strokes on *training pages* only.

A candidate needs a coherent bundle of short parallel lines near an eye inside
a visible face, independent semantic evidence and a matching colour deficit.
We never use the colour target to position the effect or paint a new contour.
"""
import cv2
import numpy as np
from . import cloth_colour as col,cloth_memory as cm
from .wardrobe import check

VERSION='moss-portrait-hatching-1'


def ramp(x,a,b):
    return np.clip((x-a)/(b-a),0,1)


def soften(values,s):
    return cv2.GaussianBlur(np.float32(values),(0,0),s,borderType=cv2.BORDER_REPLICATE)


def disk(r):
    s=round(r)*2+1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(s,s))


def strokes(g):
    """LSD contours are observations only. Do not copy or render the line segments."""
    lines=cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE).detect(g)[0]
    if lines is None:
        return np.zeros((0,4),'f')
    lines=lines.reshape(-1,4)
    start,end=lines[:,:2],lines[:,2:]
    points=(start+end)/2
    length=np.linalg.norm(end-start,axis=1)
    dim=max(g.shape)
    keep=(length>max(5.5,.024*dim))&(length<.28*dim)
    angle=np.arctan2(end[:,1]-start[:,1],end[:,0]-start[:,0])%np.pi
    return np.column_stack((points,length,angle))[keep].astype('f')


def choose(g,labels,st):
    """Do not confuse an outer edge bordering dark hair with hatching on skin."""
    x,y,length,a=st.T
    dim=max(g.shape)
    px=np.rint(x).astype(int).clip(0,g.shape[1]-1)
    py=np.rint(y).astype(int).clip(0,g.shape[0]-1)
    offset=length[:,None]*np.linspace(-.27,.27,7).astype('f')
    u,v=np.cos(a)[:,None],np.sin(a)[:,None]
    xx=x[:,None]+offset*u
    yy=y[:,None]+offset*v
    def see(distance):
        return cv2.remap(g,xx-v*distance,yy+u*distance,cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    width=max(1.7,.007*dim)
    near=np.maximum(see(-width),see(-width*1.6))
    far=np.maximum(see(width),see(width*1.6))
    light=np.median(np.minimum(near,far),axis=1)
    skin=(labels==1).sum(0)
    hair=(labels==3).sum(0)
    eye=((labels==4)|(labels==5)).sum(0)
    def score(p):
        return soften(p,max(2,.015*dim))[py,px]
    gap=cv2.distanceTransform((eye<1).astype('uint8'),cv2.DIST_L2,5)[py,px]/dim
    valid=(light>151)&(score(skin)>.68)&(score(hair)<2.32)&(score(eye)<.50)&(gap<.19)
    return st[valid],gap[valid],skin,hair,eye


def neighbours(st,size):
    """Count transversely displaced line segments, not the two edges of a single stroke."""
    x,y,r,a=st.T
    dx,dy=x[:,None]-x,y[:,None]-y
    along=np.abs(dx*np.cos(a)+dy*np.sin(a))
    across=np.abs(dx*np.sin(a)-dy*np.cos(a))
    angle=np.abs(np.sin(a[:,None]-a))
    match=((angle<.22)&(across>max(2.6,.01*size))&(across<.14*size)&
           (along<np.minimum(.18*size,.38*(r[:,None]+r)+.020*size)))
    return match.sum(0)


def response(g,labels):
    dim=max(g.shape)
    if min(g.shape)<76 or dim>1024 or dim>2.25*min(g.shape):
        return
    st=strokes(g)
    if not 5<=len(st)<=2500:
        return
    st,gap,skin,hair,eye=choose(g,labels,st)
    if not 5<=len(st)<=800:
        return
    support=neighbours(st,dim)
    root=(support>=6)&(gap<.128)
    if not root.any():
        return
    power=support[root]**1.25
    direction=np.sum(power*np.exp(2j*st[root,3]))/np.sum(power)
    if np.abs(direction)<.56:
        return
    active=(np.abs(np.sin(st[:,3]-np.angle(direction)/2))<.255)&(support>=2)
    if active.sum()<5:
        return
    heat=np.zeros(g.shape,'f')
    for (x,y,length,theta),votes in zip(st[active],support[active]):
        p=np.array([x,y])
        d=np.array([np.cos(theta),np.sin(theta)])*length/2
        component=np.zeros(g.shape,np.uint8)
        cv2.line(component,tuple(np.rint(p-d).astype(int)),tuple(np.rint(p+d).astype(int)),1,1)
        heat+=component*np.clip(votes/7,.4,1.)
    weight=soften(heat,dim*.038)
    if weight.max()<.045:
        return
    weight=ramp(weight,.006,min(float(weight.max()),.20))
    if np.mean(labels[:,weight>.40]==9)>.021:
        return
    reserve=np.isin(labels,(9,8,4,5,10)).any(0)
    valid=(skin>=1)&(hair<=2)&(eye==0)&(soften(np.minimum(skin,2)/2,.014*dim)>.26)
    valid&=cv2.dilate(reserve.astype('uint8'),disk(max(1,.005*dim)))==0
    return weight,valid,int(active.sum())


def pupil_guard(g,mask):
    """Preserve simple, unparsed eyes with dark pupils on white paper."""
    sy,sx=g.shape
    dim=max(sy,sx)
    _,_,stats,pts=cv2.connectedComponentsWithStats((g<99).astype('uint8'),connectivity=8)
    stats,pts=stats[1:],pts[1:]
    _,_,w,h,area=stats.T
    ok=((np.minimum(w,h)>=max(.010*dim,3))&(np.maximum(w,h)<=.058*dim)&
        (area>.41*w*h)&(area<.96*w*h)&(np.minimum(w,h)>.61*np.maximum(w,h)))
    yy,xx=np.rint(pts.T[::-1]).astype(int)
    yy=yy.clip(0,sy-1)
    xx=xx.clip(0,sx-1)
    around=soften(g>244,dim*.025)
    near=soften(mask,.06*dim)
    accept=ok&(around[yy,xx]>.48)&(near[yy,xx]>.09)
    dots=np.flatnonzero(accept)
    if len(dots)>64:
        return np.ones(g.shape,bool)
    protect=np.zeros_like(g)
    for i in dots:
        dist=np.linalg.norm(pts[dots]-pts[i],axis=1)
        candidates=dots[(dist>=.14*dim)&(dist<=.63*dim)]
        theta=0.
        radii=(round(.068*dim),)*2
        if len(candidates)==1:
            j=candidates[0]
            u,v=pts[j]-pts[i]
            theta=float(np.degrees(np.arctan2(v,u)))
            radii=(round(.116*dim),round(.058*dim))
        cv2.ellipse(protect,(int(xx[i]),int(yy[i])),radii,theta,0,360,1,-1)
    return protect>0


def interior(g,initial,weight):
    """Reject detached tails of a blurred peak that cross onto an ear or hand."""
    dim=max(g.shape)
    within=initial&~pupil_guard(g,weight)&(weight>.012)
    count,labels,stats,_=cv2.connectedComponentsWithStats(within.astype('uint8'),connectivity=8)
    strong=np.bincount(labels.ravel(),weights=(weight>.20).ravel(),minlength=count)
    core=(strong>=max(8,dim*dim*.00025))&(stats[:,4]>=max(40,dim*dim*.00065))
    core[0]=False
    return core[labels]


def fields(gray,grid,portraits,protect):
    """Yield disjoint face support. All scanner coordinates are native pixels."""
    check(gray.ndim==2 and gray.dtype==np.uint8 and protect.shape==gray.shape and
          protect.dtype==bool and grid.ndim==3 and grid.shape[2]==4 and np.isfinite(grid).all())
    portraits=list(portraits)
    count=np.zeros(gray.shape,np.uint16)
    for m,parts in portraits:
        l,t,u,v=m['rect']
        x,y,r,b=m['head']
        check(0<=l<=x<r<=u<=gray.shape[1] and 0<=t<=y<b<=v<=gray.shape[0] and
              parts.shape==(4,v-t,u-l) and parts.dtype==np.uint8 and parts.max()<=11)
        count[y:b,x:r]+=1
    full=None
    for m,parts in portraits:
        l,t,_,_=m['rect']
        x,y,r,b=m['head']
        loc=np.s_[y:b,x:r]
        g=gray[loc]
        raw=response(g,parts[:,y-t:b-t,x-l:r-l])
        if raw is None:
            continue
        w,valid,num=raw
        if valid.sum()<270 or ((w>.35)&valid).sum()<90:
            continue
        if full is None:
            full=cv2.resize(grid,gray.shape[::-1])
        categories,_=cm.choose(full[loc],.035)
        if np.mean(categories[valid&(w>.35)]==1)<.70:
            continue
        source=valid&(categories==1)&(g>44)&~protect[loc]&(count[loc]==1)
        safe=interior(g,source,w)
        core=cv2.erode(safe.astype('uint8'),disk(1))==1
        boundary=soften(core,max(1.0,max(g.shape)*.007))
        safe&=boundary>.16
        if safe.sum()<90:
            continue
        yield dict(where=loc,box=m['head'],lines=num,safe=safe,weight=w*boundary,
                   measure=safe|((w<.009)&source),peak=w)


def measurement(lab,field):
    l,a,b=lab.transpose(2,0,1)
    ok=field['measure']&(l>=45)&(l<=98)&(b>=-6)&(b<=25)&(a>=-.5)&(a<=38)
    centre=(field['peak']>.35)&ok
    outside=(field['peak']<.045)&ok
    if centre.sum()<84 or outside.sum()<210:
        return
    return np.stack((np.median(lab[outside],axis=0),np.median(lab[centre],axis=0)))


def observations(gray,rgb,grid,portraits):
    check(rgb.dtype==np.uint8 and rgb.shape==gray.shape+(3,))
    evidence=[]
    for field in fields(gray,grid,portraits,np.zeros_like(gray,bool)):
        obs=measurement(col.linear_lab(rgb[field['where']]),field)
        if obs is not None:
            evidence.append(dict(head=field['box'],lines=field['lines'],
                                 colours=obs.astype(float).round(5).tolist()))
    return evidence


def validate(profile):
    check(profile['version']==VERSION and isinstance(profile['pages'],int)
          and isinstance(profile['votes'],int) and profile['pages']>=profile['votes']>=5)
    values=np.asarray(profile['tones'],'f')
    check(values.shape==(2,3) and np.isfinite(values).all())
    base,accent=values
    check(65<=base[0]<=98 and 0<=base[1]<=14 and -2<=base[2]<=20)
    check(49<=accent[0]<=94 and 10<=accent[1]<=28 and 0<=accent[2]<=21
          and 5<=accent[1]-base[1]<=22)
    return values


def fit(chapter):
    """One vote per independent training sheet, regardless of panel density."""
    values=[]
    for page in chapter:
        if not page:
            continue
        observations=np.asarray([h['colours'] for h in page],'f')
        check(observations.shape==(len(page),2,3) and np.isfinite(observations).all())
        values.append(np.median(observations,0))
    check(len(values)>=5)
    delta=np.array([v[1,1]-v[0,1] for v in values])
    check(np.mean(delta>4.)>=.75 and np.median(abs(delta-np.median(delta)))<6.)
    data=dict(version=VERSION,votes=len(values),pages=len(chapter),
              tones=np.median(values,axis=0).astype(float).round(5).tolist())
    validate(data)
    return data


def limit_transition(lab,after,source,candidate,active):
    """Contract colour deltas only at newly visible chroma steps on flat paper."""
    pairs=[]
    for a,b in [(np.s_[1:,:],np.s_[:-1,:]),(np.s_[:,1:],np.s_[:,:-1])]:
        prior=lab[a]-lab[b]
        flat=((np.abs(prior[:,:,0])<1.6)&(np.hypot(prior[:,:,1],prior[:,:,2])<1.1)
              &(active[a]|active[b]))
        if not flat.any():
            continue
        i,j=np.where(flat)
        step=(1,0)if a[0].start else (0,1)
        pairs.append(((i+step[0],j+step[1]),(i,j)))
    trial=candidate.copy()
    offset=candidate.astype('f')-source
    limit=np.max(np.abs(offset),axis=2)
    remain=limit.copy()
    for _ in range(26):
        shrink=np.zeros(source.shape[:2],bool)
        for a,b in pairs:
            today=after[a]-after[b]
            changed=np.hypot(today[:,1],today[:,2])>2.1
            if not changed.any():
                continue
            first=tuple(d[changed] for d in a)
            second=tuple(d[changed] for d in b)
            n1=np.linalg.norm((after[first]-lab[first])[:,1:],axis=-1)
            n2=np.linalg.norm((after[second]-lab[second])[:,1:],axis=-1)
            shrink[first]|=n1>=n2
            shrink[second]|=n2>=n1
        shrink&=remain>0
        if not shrink.any():
            break
        remain[shrink]=np.maximum(0,remain[shrink]-2)
        rate=remain[shrink]/limit[shrink]
        tone=np.rint(source[shrink]+offset[shrink]*rate[:,None]).clip(0,255).astype('uint8')
        now=col.linear_lab(tone[None])[0]
        bad=np.abs(now[:,0]-lab[shrink][:,0])>.57
        tone[bad]=source[shrink][bad]
        now[bad]=lab[shrink][bad]
        remain[shrink]=np.where(bad,0,remain[shrink])
        trial[shrink]=tone
        after[shrink]=now
    return trial


def tint(image,field,curve):
    lab=col.linear_lab(image)
    stats=measurement(lab,field)
    if stats is None:
        return
    base,tone=stats
    ref,accent=curve
    target=accent[1:]+.35*(base[1:]-ref[1:])
    da,db=target-tone[1:]
    if (base[0]<61 or base[1]>15 or tone[0]<53 or da<2.8 or
            tone[1]-base[1]>(accent[1]-ref[1])*.86):
        return
    l,a,b=lab.transpose(2,0,1)
    w=field['peak']
    h=field['weight']
    blur=max(1.,.013*max(w.shape))
    support=(ramp(l,28,66)*ramp(l,99,94)*ramp(a,-3,1.)*ramp(a,26,17)
             *ramp(b,-4,1)*ramp(b,24,16))
    goal=np.clip(target[0],13.,19.5)
    boost=np.clip((.45*min(da,14)+.55*(goal-soften(a,blur)))*1.03,0.,12)
    alpha=ramp(w,.010,.38)**.52*ramp(h,0,.54)**.68*ramp(h,0,.05)
    alpha*=soften(support,blur)*ramp(support,0,.67)*field['safe']
    step=np.stack([boost,np.full_like(a,np.clip(db,-2,3)*.65)],-1)*alpha[:,:,None]
    # Near white a large change may fall outside the sRGB gamut. Fit the
    # available colour rather than darkening the drawing or leaving holes.
    out=image.copy()
    pending=step[:,:,0]>.27
    for rate in (1.,.80,.61,.45,.32,.21,.13):
        if not pending.any():
            break
        target_lab=lab[pending].copy()
        target_lab[:,1:]+=step[pending]*rate
        rgb=cv2.cvtColor(target_lab[None],cv2.COLOR_LAB2RGB)[0]
        cand=np.rint(rgb*255).clip(0,255).astype('uint8')
        actual=col.linear_lab(cand[None])[0]
        ok=((np.abs(actual[:,0]-target_lab[:,0])<=.57)&
            (actual[:,1]>=lab[pending][:,1]))
        yy,xx=np.nonzero(pending)
        out[yy[ok],xx[ok]]=cand[ok]
        pending[yy[ok],xx[ok]]=False
    # A head rectangle can end in the middle of continuous skin.
    out[0,:]=image[0,:]
    out[-1,:]=image[-1,:]
    out[:,0]=image[:,0]
    out[:,-1]=image[:,-1]
    out=limit_transition(lab,col.linear_lab(out),image,out,np.any(image!=out,2))
    diff=np.any(image!=out,2)
    if diff.sum()<45:
        return
    after=measurement(col.linear_lab(out),field)
    if after is None or after[1,1]<tone[1]+.65 or after[1,1]>target[0]+2.7:
        return
    check(not (diff&~field['safe']).any())
    return out,dict(head=field['box'],lines=field['lines'],pixels=int(diff.sum()),
                    before=round(float(tone[1]),3),after=round(float(after[1,1]),3))


def apply(gray,rgb,grid,portraits,protect,profile):
    check(rgb.shape==(*gray.shape,3) and rgb.dtype==np.uint8)
    curve=validate(profile)
    out=rgb.copy()
    changed=np.zeros(gray.shape,bool)
    votes=[]
    for field in fields(gray,grid,portraits,protect):
        where=field['where']
        candidate=tint(rgb[where],field,curve)
        if candidate is None:
            continue
        proposal,note=candidate
        diff=np.any(proposal!=rgb[where],2)
        check(not (changed[where]&diff).any())
        out[where][diff]=proposal[diff]
        changed[where]|=diff
        votes.append(note)
    check(np.array_equal(changed,np.any(out!=rgb,2)) and not(changed&protect).any())
    total=int(changed.sum())
    check(total==sum(p['pixels'] for p in votes))
    light=0.
    if total:
        observed=col.linear_lab(out[changed][None])[0]
        prior=col.linear_lab(rgb[changed][None])[0]
        light=float(np.abs(observed[:,0]-prior[:,0]).max())
        check(light<=.58)
    return out,changed,dict(pixels=total,faces=votes,max_light=round(light,5))
