"""Learn how the artist shades warm skin. Only rotate existing skin colour inside source evidence."""
import cv2
import numpy as np
from . import cloth_colour as colour,cloth_memory as cm
from .wardrobe import check

VERSION='moss-complexion-3'
LEVELS=tuple(range(32,93,10))


def sample(rgb,grid):
    """One vote per page per lightness, irrespective of how much skin is visible."""
    h,w=rgb.shape[:2]
    check(rgb.shape==(h,w,3) and rgb.dtype==np.uint8 and min(h,w)>=24)
    y,x=h//3,w//3
    label,_=cm.choose(cv2.resize(grid,(x,y)),.32)
    lab=colour.linear_lab(rgb[:y*3:3,:x*3:3])
    l,a,b=lab.transpose(2,0,1)
    valid=((label==1)&(l>24)&(l<97)&(a>1.5)&(b>-4)&(b<23)&(a<30)&(np.hypot(a,b)>5.))
    c=np.hypot(a,b)
    hue=np.degrees(np.arctan2(b,a))
    stats=[]
    for level in LEVELS:
        where=valid & (np.abs(l-level)<7)
        n=int(where.sum())
        stats.append(None if n<100 else dict(pixels=n,c=float(np.median(c[where])),
                                             h=float(np.median(hue[where]))))
    return stats


def validate(profile):
    check(profile['version']==VERSION and profile['levels']==list(LEVELS))
    values=np.asarray(profile['curve'],np.float32)
    check(values.shape==(len(LEVELS),2) and np.isfinite(values).all() and
          np.all((values[:,0]>=5)&(values[:,0]<=32)&(values[:,1]>=0)&(values[:,1]<=75)) and
          np.all(np.abs(np.diff(values,axis=0))<np.float32([10,25])))
    votes=profile['votes']
    check(len(votes)==len(LEVELS) and all(type(n)==int and 5<=n<=profile['sources'] for n in votes))
    return values


def fit(rows):
    check(len(rows)>=5 and all(len(r)==len(LEVELS) for r in rows))
    curve=[]
    votes=[]
    for n in range(len(LEVELS)):
        samples=[(r[n]['c'],r[n]['h']) for r in rows if r[n] is not None and r[n]['pixels']>=100]
        check(len(samples)>=max(5,.40*len(rows)))
        values=np.asarray(samples,dtype='f')
        check(np.isfinite(values).all())
        med=np.median(values,axis=0)
        check(np.all(np.median(np.abs(values-med),axis=0)<[6,20]))
        curve.append([round(float(t),4)for t in med])
        votes.append(len(samples))
    profile=dict(version=VERSION,levels=list(LEVELS),curve=curve,votes=votes,sources=len(rows))
    validate(profile)
    return profile


def ramp(x,start,end):
    return np.clip((x-start)/(end-start),0.,1.)


def predict(values,curve,clear):
    """A bounded adjustment in LCh, with a gentler ceiling on desaturation than on colour recovery."""
    l,a,b=values.T
    c=np.hypot(a,b)
    h=np.degrees(np.arctan2(b,a))
    target,angle=[np.interp(l,LEVELS,x).astype('f') for x in curve.T]
    # Avoid ink, hits of white, near-neutral fabric and accent colours such as lipstick.
    hue=ramp(h,-16,8)*np.where(clear,ramp(h,95,74),ramp(h,84,55))
    blush=1.-.94*ramp(c,18,30)*ramp(h,15,2)
    light=ramp(l,22,36)*np.where(clear,ramp(l,97,93),ramp(l,97,90))
    quality=light*hue*blush*ramp(c,3.8,7)*ramp(c,32,25)
    # Allow a natural range of warm or cool skin inside a figure. The source
    # can be darker than the coloured edition, so do not impose an exact target.
    arc=angle-h
    turn=np.minimum(np.maximum(0,np.abs(arc)-3),24)*np.sign(arc)
    rotation=quality*turn*np.where(clear,.31,np.where(arc<0,.45,.74))
    hue_out=np.radians(h+rotation)
    delta=target-c
    change=np.where(delta>0,.36,np.where(clear,.48,.26))*np.clip(delta,-8,8)
    radius=c+quality*change
    return np.stack((np.cos(hue_out)*radius,np.sin(hue_out)*radius),axis=1).astype('f')


def support(gray,grid,exclude):
    """Reject paper, earlier corrections and contradicting material votes even within a large cell."""
    check(gray.ndim==2 and gray.dtype==np.uint8 and exclude.dtype==bool and exclude.shape==gray.shape and
          grid.ndim==3 and grid.shape[-1]==4 and np.isfinite(grid).all())
    mixed,ids,stats=cm.resolve(gray,grid,screen=True)
    label,margin=cm.choose(mixed,.13)
    direct,certainty=cm.choose(cv2.resize(grid,gray.shape[::-1]),.09)
    # Blank-looking paper may actually be the lit part of a face. Admit a white cell
    # only if most of the *whole* ink enclosure is clear, with strong skin support.
    area=stats[:,4]
    def share(m):
        return np.bincount(ids.ravel(),weights=m.ravel(),minlength=len(area))/np.maximum(area,1)
    ok=((area>=300)&(area<.15*gray.size)&(share(gray>=253)>.55)&
        (share(direct==1)>.57)&(share((direct==1)&(certainty>.24))>.45))
    # Printed dots can merge into the ink barrier. A run of grey midtones
    # with a confident independent surface vote may cross it, but never a
    # stroke, a highlight, or the boundary of the face or paper.
    kernel=np.ones((5,5),np.uint8)
    dots=((ids==0)&(cv2.erode(gray,kernel)>65)&(cv2.dilate(gray,kernel)<248)&
          (certainty>.21)&(margin>.22))
    allow=((label==1)&(direct==1)&((ids!=0)|dots)&(gray>28)&((gray<253)|ok[ids])&~exclude)
    strength=ramp(margin,.13,.36)*ramp(certainty,.09,.26)
    dist=cv2.distanceTransform(allow.astype('uint8'),cv2.DIST_L2,3)
    return (strength*allow*ramp(dist,.3,5.5)).astype('f'),ok[ids]


def presence(owner,weights,areas,lab,curve):
    """Keep distinct figures independent. Avoid correcting a lone object or a plausible colour."""
    check(owner.ndim==2 and owner.dtype.kind in 'ui')
    full=cv2.resize(owner,areas.shape[::-1],interpolation=cv2.INTER_NEAREST_EXACT)
    who=full[areas]
    light,a,b=lab.T
    c=np.hypot(a,b)
    h=np.degrees(np.arctan2(b,a))
    radius,angle=[np.interp(light,LEVELS,x).astype('f') for x in curve.T]
    good=((weights[areas]>.29)&(c>5)&(c<40)&(h>-15)&(h<85)&(light>22)&(light<97))
    result=np.zeros_like(weights)
    accepted=[]
    for k in np.unique(who):
        if not k:
            continue
        pick=(who==k)&good
        if pick.sum()<max(270,.0009*areas.size):
            continue
        hue=float(np.median((h-angle)[pick]))
        density=float(np.median((c-radius)[pick]))
        # A page may be stylized already. Avoid suppressing intentional differences.
        score=max(float(ramp(abs(hue),9.,19.)),float(ramp(abs(density),2.6,6.)))
        if score<=.04:
            continue
        result[full==k]=score
        accepted.append(dict(figure=int(k),pixels=int(pick.sum()),angle=round(hue,3),
                             chroma=round(density,3),strength=round(score,3)))
    # Taper from the inside only. A touching shirt cannot borrow a nearby figure's gain.
    inner=cv2.GaussianBlur(result,(0,0),3.0)
    return np.minimum(result,inner)[areas],accepted


def details(shape,portraits):
    """Keep ambiguous hairlines, features, unparsed eyes and overlapping heads unchanged."""
    guard=np.zeros(shape,np.uint8)
    for meta,parses in portraits:
        x,y,v,w=meta['rect']
        l,t,r,b=meta['head']
        check(0<=x<=l<r<=v<=shape[1] and 0<=y<=t<b<=w<=shape[0] and
              parses.shape==(4,w-y,v-x) and parses.dtype==np.uint8)
        local=guard[y:w,x:v]
        # Inside a detected head three independent rotations must agree on skin.
        inner=np.s_[t-y:b-y,l-x:r-x]
        face=(parses==1).sum(axis=0)>=3
        local[inner]|=~face[inner]
        local|=((parses>1).sum(0)>=2)
    return cv2.dilate(guard,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0


def apply(gray,rgb,grid,exclude,profile,owner):
    """Preserve native L*, never force a clothing decision or recolour an unclassified area."""
    check(rgb.dtype==np.uint8 and rgb.shape==gray.shape+(3,))
    curve=validate(profile)
    weights,clear=support(gray,grid,exclude)
    active=weights>.04
    out=rgb.copy()
    report=dict(candidates=int(active.sum()),pixels=0,max_light=0.,figures=[])
    if not active.any():
        return out,np.zeros_like(exclude),report
    original=rgb[active]
    lab=colour.linear_lab(original[None])[0]
    gain,report['figures']=presence(owner,weights,active,lab,curve)
    if not report['figures']:
        return out,np.zeros_like(exclude),report
    goal=predict(lab,curve,clear[active])
    proposed=(goal-lab[:,1:])*weights[active,None]*gain[:,None]
    # Smooth the correction field, not the artwork. Never light up an ineligible
    # pixel on the far side of the border or amplify a weak local decision.
    field=np.zeros((*gray.shape,2),np.float32)
    field[active]=proposed
    smooth=cv2.GaussianBlur(field,(0,0),3.3)[active]
    projection=(proposed*smooth).sum(1)/np.maximum(.01,(proposed*proposed).sum(1))
    step=proposed*np.clip(.27+.73*projection,0.,1.)[:,None]
    lab2=lab.copy()
    lab2[:,1:]+=step
    result=np.uint8(np.rint(cv2.cvtColor(lab2[None],cv2.COLOR_LAB2RGB)[0]*255).clip(0,255))
    candidate=colour.linear_lab(result[None])[0]
    delta=np.abs(candidate[:,0]-lab[:,0])
    shift=np.linalg.norm(candidate[:,1:]-lab[:,1:],axis=-1)
    valid=((np.linalg.norm(step,axis=1)>.55)&(shift<=9.)&(delta<=.58)&
           (np.linalg.norm(candidate[:,1:]-lab2[:,1:],axis=-1)<.9))
    output=original.copy()
    output[valid]=result[valid]
    out[active]=output
    changed=np.any(out!=rgb,axis=2)
    check(not (changed&exclude).any())
    report.update(pixels=int(changed.sum()),max_light=round(float(delta[valid].max(initial=0)),5),
                  clear=int((changed&clear).sum()),
                  max_colour=round(float(shift[valid].max(initial=0)),5))
    return out,changed,report
