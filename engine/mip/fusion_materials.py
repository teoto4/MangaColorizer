"""Separate material colour from local light on the original drawing grid."""
import cv2
import numpy as np
from . import moss_light as ml, fusion_light as first, moss_direct as direct
from .press_light import exact

VERSION = 'fusion-material-2'
ramp,blur = first.ramp,first.blur
WEIGHT = np.float32([.299,.587,.114])


def zones(gray, lock, fg):
    """Include pale antialiased creases that a single threshold would omit."""
    radius = max(2,min(6,round(max(gray.shape)/500)))
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2)
    ridge = cv2.morphologyEx(gray,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))-gray
    barriers = (gray<64)|lock|(fg<.5)|(ridge>=32)
    closed = cv2.morphologyEx(np.uint8(barriers),cv2.MORPH_CLOSE,brush)
    _,ids,stats,_ = cv2.connectedComponentsWithStats(1-closed,connectivity=4)
    return ids,stats


def owners(fields, shape):
    if not len(fields):
        return np.zeros(shape,np.uint16)
    if not np.isfinite(fields).all():
        raise ValueError('Non-finite figure evidence')
    best = np.maximum(0,fields.max(0).astype('f'))
    labels = (fields.argmax(0)+1).astype('uint16')
    labels[best<.12] = 0
    return cv2.resize(labels,shape[::-1],interpolation=cv2.INTER_NEAREST)


def warm(v):
    r,g,b = v.T
    return (r-g>=10)&(r-b>=23)&(g-b>=-9)&(r>=89)&(g>44)


def pigment(v):
    v = np.asarray(v,np.float32)
    return v-(v@WEIGHT)[...,None]


def med(v):
    return np.median(v,axis=0).astype('f')


def figures(gray, moss, flux, fg, lock, fields, heads):
    """Sample each bounded region once. Do not equate all pixels of a person."""
    ids,stats = zones(gray,lock,fg)
    labels = owners(fields,gray.shape)
    rows = []
    which = np.flatnonzero(stats[1:,4]>=max(220,gray.size*.00048))+1
    for i in which:
        x,y,w,h,area = map(int,stats[i])
        if min(w,h)<9:
            continue
        yy,xx = np.nonzero(ids[y:y+h,x:x+w]==i)
        step = max(1,len(xx)//4000)
        yy,xx = yy[::step]+y,xx[::step]+x
        bins = np.bincount(labels[yy,xx],minlength=len(fields)+1)
        if len(bins)<2:
            continue
        owner = int(1+bins[1:].argmax())
        support = float(bins[owner]/len(xx))
        if support<.42:
            continue
        purity = float(bins[owner]/max(1,bins[1:].sum()))
        m,f = moss[yy,xx].astype('f'),flux[yy,xx].astype('f')
        a,b = warm(m),warm(f)
        cm,cf = med(m),med(f)
        blue = (f[:,2]-f[:,0]>22)&(f[:,2]>=f[:,1]-10)
        head = 0.
        for face in heads:
            if face['figure']==owner:
                l,t,r,d = face['head']
                head=max(head,float(np.mean((xx>=l)&(xx<r)&(yy>=t)&(yy<d))))
        rows.append(dict(zone=int(i),figure=owner,area=area,rect=[x,y,x+w,y+h],
                         support=round(support,3),purity=round(purity,3),head=round(head,3),
                         mono=int(np.median(gray[yy,xx])),moss=cm.tolist(),flux=cf.tolist(),
                         warm=[round(float(p.mean()),3) for p in (a,b)],cool=round(float(blue.mean()),3)))
    return ids,rows

def chroma(c):
    return float(np.ptp(c))


def hue(a,b):
    x,y = pigment(a),pigment(b)
    return float(np.dot(x,y)/max(1.,np.linalg.norm(x)*np.linalg.norm(y)))


def classify(row):
    """Cold shadows on a warm MOSS arm are not evidence of sleeves."""
    m,f = map(np.float32,(row['moss'],row['flux']))
    mw,fw = row['warm']
    if row.get('hair',0)>.18 or row.get('crown',0)>.69:
        return 'protected-head'
    if row['purity']<.76 or row['support']<.62 or min(m@WEIGHT,f@WEIGHT)<36:
        return 'uncertain'
    if (row.get('cloth',0)>.49 and row.get('skin',1)<.12 and row['cool']>.92
        and chroma(m)<46 and row['head']<.18 and m@WEIGHT>99):
        return 'textile'
    if mw>.78 and fw>.52 and m[0]-m[1]>=17 and m[1]-m[2]>-4:
        return 'warm'
    if mw>.8 and m[0]-m[1]>=23 and m[0]-m[2]>=28 and row['cool']>.50:
        return 'conflict'
    if row['head']>.40 and (row['mono']>178 or row['cool']<.91):
        return 'uncertain'
    if row['mono']<83 or m@WEIGHT<44 or m@WEIGHT>237:
        return 'uncertain'
    if (fw>.92 and mw<.14 and chroma(m)<19 and f[0]>184 and
            13<f[1]-f[2]<72 and 17<f[0]-f[1]<94 and row['mono']>=170):
        return 'possible-skin'
    if (mw<.43 and fw<.21 and chroma(f)>26 and
            (row['cool']>.58 or chroma(m)>24 and hue(m,f)>.69)):
        return 'colour'
    return 'uncertain'


def anchor(rows,figure):
    """A person's own head is the first source for skin. No external swatches."""
    skin = [r for r in rows if r['figure']==figure and r['area']>=1500 and
            r['head']>.37 and classify(r)=='warm' and 28<chroma(r['moss'])<108]
    if not skin:
        return None
    best=max(skin,key=lambda r:r['area']*r['head'])
    m,f=map(np.float32,(best['moss'],best['flux']))
    return pigment(.82*m+.18*f)


def fabric(rows,figure):
    items=[r for r in rows if r['figure']==figure and classify(r) in ('colour','textile') and
           (r['mono']>=110 or r['head']<.18) and r['area']>=3300]
    if not items:
        return None
    top=max(items,key=lambda r:r['area'])
    return pigment(top['flux'])


def references(book,index,figure,links,tracks=None):
    """A page contributes at most one vote per material, even in a montage."""
    local=book[index]
    palettes={}
    for role,fn in [('skin',anchor),('fabric',fabric)]:
        own=fn(local,figure)
        samples={}
        for match in sorted(links.get(figure,[]),key=lambda l:l['distance']):
            page=match['page']
            if page in samples:
                continue
            sample=fn(book[page],match['figure'])
            if sample is None:
                continue
            if own is not None and (hue(own,sample)<.75 or
                    (role=='skin' and abs(chroma(own)-chroma(sample))>45)):
                continue
            samples[page]=sample
        # A second view can support an already observed colour. It may
        # never assign a missing colour or become a new identity edge.
        if role=='fabric' and tracks is not None and own is not None:
            for first_link in links.get(figure,[]):
                if first_link['distance']>.072:
                    continue
                page1=first_link['page']
                for peer in tracks[page1].get(first_link['figure'],[]):
                    k=peer['page']
                    if k==index or k in samples or abs(k-index)>4 or peer['distance']>.07:
                        continue
                    sample=fn(book[k],peer['figure'])
                    if sample is not None and hue(own,sample)>.87:
                        samples[k]=sample
        if not samples or (own is None and len(samples)<2):
            continue
        votes=list(samples.values())
        if own is not None:
            votes.append(own)
        middle=med(votes)
        if chroma(middle)<16 or min(hue(v,middle) for v in votes)<.68:
            continue
        key=med([z/max(1,chroma(z)) for z in votes])
        span=float(np.percentile([chroma(z) for z in votes],65))
        palettes[role]=dict(pages=sorted(samples),pigment=(pigment(key)*span).round(3).tolist())
    if 'fabric' not in palettes:
        # Parallel folds and sleeves are useful even when there is no second
        # appearance. Require at least two same-owner votes and compatible ink.
        items=[r for r in local if r['figure']==figure and classify(r)=='textile']
        if len(items)>=2:
            ref=max(items,key=lambda r:r['area'])
            similar=[r for r in items if abs(r['mono']-ref['mono'])<28 and hue(r['flux'],ref['flux'])>.92]
            if len(similar)>=2 and sum(r['area'] for r in similar)>6500:
                centre=pigment(med([r['flux'] for r in similar]))
                palettes['fabric']=dict(pages=[],pigment=centre.tolist(),local=True)
    return palettes


def adjacent(a,b,r):
    x,y,u,v = a
    l,t,w,h = b
    return max(l-u,t-v,x-w,y-h)<=r


def resolve(rows,refs):
    """Only override a neutral area when a warm witness, owner and seam coincide."""
    plan=[]
    for row in rows:
        kind=classify(row)
        owner=row['figure']
        own=[r for r in rows if r['figure']==owner and r is not row]
        skin=anchor(rows,owner)
        profile=refs.get(owner,{})
        role=None
        if kind in ('warm','conflict') and (skin is not None or 'skin' in profile):
            if hue(row['moss'],skin if skin is not None else profile['skin']['pigment'])>.86:
                role='skin'
        if kind=='possible-skin' and skin is not None and row['area']>=3100:
            neighbour=any(adjacent(row['rect'],o['rect'],22) and classify(o)=='colour' and
                          o['area']>.48*row['area'] for o in own)
            if (neighbour and hue(row['flux'],skin)>.85 and row['purity']>.86 and
                    ('skin' in profile or any(classify(o)=='warm' and o['head']<.22 for o in own))):
                role='skin-recovery'
        if kind in ('colour','textile') and 'fabric' in profile:
            center=profile['fabric']['pigment']
            if hue(center,row['flux'])>.75 and row['mono']>=100:
                role='fabric'
        if kind=='uncertain' and not role and 'fabric' in profile and row['head']<.35 and row['mono']>112:
            m,f=np.float32(row['moss']),np.float32(row['flux'])
            # A near-white collar, backlit cloth or a partly missing sleeve can
            # carry a slight tint. Reject independent strong hues and flesh.
            if (max(row['warm'])<.38 and row['purity']>.81 and row['support']>.76
                and chroma(m)<24 and (chroma(f)<24 or row['cool']>.32)
                and max(m)<232 and min(m)>74):
                role='pale-cloth'
        if role:
            plan.append(dict(zone=row['zone'],role=role,figure=owner,kind=kind))
    return plan

def soften_field(values, radius):
    """Coarse illumination. The original drawing and MOSS keep fine detail."""
    h,w=values.shape[:2]
    grid=max(8,w//7),max(8,h//7)
    small=cv2.resize(values,grid,interpolation=cv2.INTER_AREA)
    return cv2.resize(blur(small,radius/7),(w,h),interpolation=cv2.INTER_LINEAR)


def colours(gray, base, flux, fg, lock, ids, rows, refs, plan):
    """Transfer reflectance separately from a low-frequency adjustment to light."""
    y = ml.luma(base)
    fy = ml.luma(flux)
    tint = base.astype('f')-y[...,None]
    shade = np.zeros_like(y)
    change = np.zeros_like(tint)
    kinds = np.zeros(gray.shape,np.uint8)
    if not plan:
        return change,shade,kinds
    # Propagate at most a few pixels into anti-aliasing. A different component
    # always wins over a nearby colour and no overlay can cross a text lock.
    dist,near=cv2.distanceTransformWithLabels(np.uint8(ids==0),cv2.DIST_L2,5,
                                              labelType=cv2.DIST_LABEL_CCOMP)
    lookup=np.zeros(int(near.max())+1,np.int32)
    lookup[near[ids>0]]=ids[ids>0]
    filled=np.where(ids>0,ids,lookup[near])
    amount=(1-ramp(dist,1.,4.5))*ramp(fg,.54,.93)*ramp(gray,52,119)
    amount[lock]=0.
    by_zone={r['zone']:r for r in rows}
    exposure=soften_field(np.clip(fy-y,-68,96),max(19,gray.shape[0]/52))
    for job in plan:
        row=by_zone[job['zone']]
        x,t,r,b=row['rect']
        sl=np.s_[max(0,t-6):b+6,max(0,x-6):r+6]
        mask=(filled[sl]==job['zone']) & (amount[sl]>.001)
        if not mask.any():
            continue
        def put(dst,value):
            dst[sl][mask]=value
        def take(src):
            return src[sl][mask]
        local=take(tint)
        old=take(y)
        on=take(amount)
        light=take(exposure)
        span=np.ptp(local,axis=1)
        role=job['role']
        profile=refs.get(row['figure'],{})
        if role in ('fabric','pale-cloth'):
            pigment_base=np.float32(profile['fabric']['pigment'])
            # Normalise the material colour in diffuse midtones, then put
            # coloured highlights and transmitted light back on the cloth.
            target=chroma(pigment_base)
            strength=np.clip(.87*target,28,108)
            strength*=.74+.26*min(1,row['area']/10000)
            normal=pigment_base/max(1,target)
            if job['kind']=='textile' and profile['fabric'].get('local'):
                strength*=.77
            if role=='pale-cloth':
                strength*=.44 if row['cool']<.28 else .66
            level=(.70+.30*ramp(old,26,143))*(1-.73*ramp(old,180,254))
            projected=local@normal/max(.05,normal@normal)
            reflected=local-projected[:,None]*normal
            base_strength=np.maximum(level*strength,.93*projected)
            goal=base_strength[:,None]*normal+.25*reflected
            # Hue change is permitted only close to the observed family or
            # in a faint, broken part of the same originally connected sheet.
            allowed=(1-ramp(-projected,10,38))*(1-.43*ramp(span,73,118))
            if job['kind']=='textile':
                allowed=np.maximum(allowed,.96*(1-ramp(span,41,68)))
            weight=on*(.85-.15*ramp(span,37,95))*allowed
            gain=np.clip(light,0,74)*(.24+.33*(1-ramp(old,55,121)))
            if role=='pale-cloth':
                weight*=1-ramp(span,30,68)
                gain*=.71
            put(kinds,2)
        else:
            local_skin=anchor(rows,row['figure'])
            sample=profile.get('skin',{}).get('pigment',local_skin)
            if sample is None:
                continue
            sample=np.float32(sample)
            if local_skin is not None:
                sample=.63*sample+.37*local_skin
            amt=.66+.34*ramp(old,48,152)
            if role=='skin-recovery':
                # Same person's face + garment seam + warm donor, without
                # copying fingers, ink, or highlights from the generator.
                goal=(.86*sample+.14*pigment(row['flux']))*amt[:,None]
                weight=on*(1-ramp(span,21,62))
                gain=np.clip(light*.39,-5,19)
                put(kinds,3)
            else:
                goal=sample*amt[:,None]
                if job['kind']=='conflict':
                    gain=np.clip(light*.21,0,13)
                    weight=.69*on
                else:
                    gain=np.clip(light*.13,-3,9)
                    weight=.37*on
                weight*=(1-ramp(span,80,113))*ramp(local[:,0]-local[:,1],4,17)
                put(kinds,1)
        weight*=ramp(old,36,85)*(1-ramp(old,221,248))
        put(change,(goal-local)*weight[:,None])
        put(shade,gain*weight)
    # A thin crease can split a surface. Attach only small, colour-verified
    # islands adjacent to a recovered patch, and never propagate twice.
    if np.any(kinds==3):
        recovery=kinds==3
        ring=cv2.dilate(recovery.astype('uint8'),np.ones((17,17),np.uint8))>0
        unique,counts=np.unique(ids[ring&~recovery],return_counts=True)
        for k,count in zip(unique,counts):
            if k==0 or count<23:
                continue
            inside=ids==k
            n=inside.sum()
            if n<90 or n>min(2300,.26*recovery.sum()) or np.any(kinds[inside]):
                continue
            r=cv2.dilate(inside.astype('uint8'),np.ones((17,17),np.uint8))>0
            near=r&recovery
            if (near.sum()<28 or np.mean(warm(flux[inside].astype('f')))<.80 or
                abs(float(np.median(gray[inside]))-float(np.median(gray[near])))>18 or
                np.mean(fg[inside]>.75)<.83 or hue(med(flux[inside]),med(flux[near]))<.93):
                continue
            ref=med(tint[near]+change[near])
            if np.mean(np.ptp(tint[inside],axis=1)<27)<.68:
                continue
            patch=(filled==k)&(amount>.01)&(kinds==0)
            change[patch]=(ref-tint[patch])*amount[patch,None]
            shade[patch]=np.median(shade[near])*amount[patch]
            kinds[patch]=3
    return change,shade,kinds


def weave(gray,moss,flux,base,fg,lock,fields,refs,heads=()):
    """Continue confirmed cloth into neighbouring screentone, leaving highlights.
    This uses texture continuity in addition to the flat ink components.
    """
    if not any('fabric' in profile for profile in refs.values()):
        return None
    own=owners(fields,gray.shape)
    m=moss.astype('f')
    y=ml.luma(base)
    neutral=(np.ptp(m,axis=2)<35)&(m[:,:,0]-m[:,:,1]<24)&(m[:,:,0]-m[:,:,2]<28)
    warm=flux[:,:,0].astype('f')-flux[:,:,2]
    region=neutral&(fg>.90)&~lock&(warm<12)&(y>78)&(gray>76)
    # Bridge printed dots, not continuous lines or a high-frequency face.
    radius=max(4,round(max(gray.shape)/200))
    valid=(ml.mean(region.astype('f'),radius)>.63)&(ml.mean(np.float32(gray<72),radius)<.095)
    ridge=(cv2.morphologyEx(gray,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))-gray)>40
    textured=ml.mean(ridge.astype('f'),14)>.086
    def correction(delta,shade,classes):
        for who,profile in refs.items():
            if 'fabric' not in profile:
                continue
            center=np.float32(profile['fabric']['pigment'])
            seeds=(own==who)&(classes==2)
            if np.count_nonzero(seeds)<1800:
                continue
            n,ids,stats,_=cv2.connectedComponentsWithStats(np.uint8(valid&(own==who)),connectivity=4)
            votes=np.bincount(ids[seeds],minlength=n)
            grain=np.bincount(ids[textured],minlength=n)
            ok=(votes>500)&(grain>1100)&(votes>.048*stats[:,4])
            reach=cv2.distanceTransform(np.uint8(~seeds),cv2.DIST_L2,5)
            # Dense halftone may split the cloth away from the fastener.
            # Require several neighbouring pixels, consistent chroma on the
            # weaker side, and exclude all head boxes (including missed faces).
            contact=np.bincount(ids[reach<radius*4],minlength=n)
            cloth=flux[...,1].astype('f')-flux[...,0]
            green=np.bincount(ids[(cloth>12)&(warm<0)],minlength=n)
            candidate=((contact>68)&(grain>.68*stats[:,4])&(green>.36*stats[:,4])&
                       (stats[:,4]>1600)&(stats[:,4]<.018*gray.size))
            for a in heads:
                l,t,r,b=a['head']
                candidate[np.unique(ids[t:b,l:r])]=False
            ok |= candidate
            ok[0]=False
            if not ok.any():
                continue
            # Keep the new tint within a short walk from a verified fabric core.
            p=blur(np.float32(ok[ids]),4.)*(1-ramp(reach,80,208))
            allowed=(p>.025)&region&(classes==0)&(y<237)
            tint=base[allowed].astype('f')-y[allowed,None]
            span=np.ptp(tint,axis=1)
            gain=.75*p[allowed]*ramp(y[allowed],88,144)*(1-ramp(y[allowed],184,232))
            gain*=(1-ramp(span,30,55))
            delta[allowed]=(center*.54-tint)*gain[:,None]
            classes[allowed]=2
    return correction


def joined_fabric(gray,moss,base,flux,fg,seg,lock,fields,refs,delta,light,marks):
    """Cover folds together when several large regions support one local palette.
    Roll back an incomplete proposal instead of leaving islands on the same shirt.
    """
    profiles={k:r['fabric'] for k,r in refs.items() if r.get('fabric',{}).get('local')}
    if not profiles:
        return
    owner=owners(fields,gray.shape)
    garment=(seg==10).any(0)
    other=np.isin(seg,[1,2,4,5,6,7,8,9]).any(0)
    bg=(fg<.67)|lock
    y=ml.luma(base)
    tint=base.astype('f')-y[...,None]
    raw=flux.astype('f')-ml.luma(flux)[...,None]
    span=np.ptp(raw,axis=2)
    neutral=np.ptp(moss,axis=2)<53
    for who,palette in profiles.items():
        seed=(marks==2)&(owner==who)
        if not seed.any():
            continue
        # Reconstruct the garment using the combined support or abstain.
        delta[seed]=0
        light[seed]=0
        marks[seed]=0
        tone=np.float32(palette['pigment'])
        unit=tone/np.linalg.norm(tone)
        similarity=(raw@unit)/np.maximum(2,np.linalg.norm(raw,axis=2))
        family=(similarity>.82)&(span>20)
        region=(owner==who)&~bg&~other&(marks==0)&neutral&(gray>62)
        # A nearby fold may lose the semantic label, not the hue or wearer.
        can=region&family
        brush=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13))
        joined=cv2.morphologyEx(np.uint8(can),cv2.MORPH_CLOSE,brush)
        n,ids,stats,_=cv2.connectedComponentsWithStats(joined,connectivity=4)
        counts=np.bincount(ids[seed],minlength=n)
        material=np.bincount(ids[garment],minlength=n)
        ok=(counts>400)&(material>.34*stats[:,4])
        ok[0]=False
        inside=ok[ids]&region
        if np.count_nonzero(inside&seed)<.86*seed.sum():
            continue
        support=blur(np.float32(inside&family),3.25)
        inside&=(support>.17)&(similarity>.4)
        if not inside.any():
            continue
        v=y[inside]
        pigment_now=tint[inside]
        scale=(.65+.35*ramp(v,46,142))*(1-.83*ramp(v,174,245))
        amount=(.50+.32*ramp(support[inside],.2,.89))*ramp(gray[inside],60,140)
        goal=tone*.74*scale[:,None]+.17*pigment_now
        delta[inside]=(goal-pigment_now)*amount[:,None]
        marks[inside]=2


def safe_light(gray,y,offset,panels,lock):
    """Relax only newly introduced conflicts, strictly towards the saved print."""
    from . import press_edges
    base=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
    ref=press_edges.geometry(gray,base,base)
    delta=offset.copy()
    delta[lock]=0.
    for radius in (4,8,14,24,42,72,112,148):
        probe=np.rint(y+delta).clip(0,255)
        bad=press_edges.blocked(ref,probe) | first.panel_conflicts(gray,probe,panels)
        if not bad.any():
            return probe
        if np.count_nonzero(bad)<=60000:
            candidate,_=press_edges.project(ref,y,probe,lock|(offset==0),lambda:False)
            bad=press_edges.blocked(ref,candidate) | first.panel_conflicts(gray,candidate,panels)
            if not bad.any():
                return candidate
            delta=candidate-y
        # Freeze the failed 3x3 neighbourhood to a verified reference.
        distance=cv2.distanceTransform(np.uint8(~bad),cv2.DIST_L2,5)
        delta*=ramp(distance,2.,radius+3.)
    return y.copy()


def relief(gray,moss,base,flux,fg,lock):
    """Reuse the previous gallery's bounded, flat recovery, not its mistaken sky."""
    Y=ml.luma(base)
    layers,notes=first.pale_objects(gray,moss,flux,fg,lock)
    fy=ml.luma(flux)
    result=[]
    for (mask,shade,tint),note in zip(layers,notes):
        printed=base[mask].astype('f') - Y[mask,None]
        # Never touch a different source or a hand-corrected patch.
        if (np.mean(np.max(np.abs(printed-tint),1)<3.)<.92 or
                np.std(Y[mask]-shade)>6.):
            continue
        r,g,b=cv2.split(flux.astype('f'))
        support=mask&(r-b>12)&(r-g>6)&(g-b>-6)&(fy>45)&(fy<214)&(fg>.78)
        if support.sum()<.1*mask.sum():
            continue
        center=float(np.median(fy[support]))
        coarse=np.clip(fy-center,-38,55)*support
        radius=max(21,min(gray.shape)/20)
        amount=soften_field(support.astype('f'),radius)
        light=soften_field(coarse,radius)/np.maximum(.06,amount)
        # Borrow the broad falloff across the same sheet only. A dark edge
        # of the object provides an occlusion cue even where the donor failed.
        distance=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)
        edge=soften_field(np.exp(-distance/max(8,radius*.65))*mask,radius*.31)
        change=(.64*light-13.*edge).clip(-19,25)
        result.append((mask,change,dict(role='relief',rect=note['rect'],status='hypothesis',
                      support=round(float(support.sum()/mask.sum()),3))))
    return result


def apply(gray, base, flux, fg, lock, panels, ids, rows, refs, plan, extras=None, surfaces=()):
    if (base.shape!=(*gray.shape,3) or flux.shape!=base.shape or fg.shape!=gray.shape
        or gray.dtype!=np.uint8 or base.dtype!=np.uint8 or flux.dtype!=np.uint8 or
        ids.shape!=gray.shape or lock.shape!=gray.shape or lock.dtype!=np.bool_ or
        not np.isfinite(fg).all()):
        raise ValueError('Incompatible material layers')
    delta,shade,classes=colours(gray,base,flux,fg,lock,ids,rows,refs,plan)
    if extras:
        extras(delta,shade,classes)
    fixed_back=fg<=.54
    for mask,relight,_ in surfaces:
        fixed_back[mask]=False
        shade[mask]=relight[mask]
        delta[mask]=np.float32([6.,-.9,-11.])+relight[mask,None]*np.float32([.16,.00,-.41])
        classes[mask]=5
    frozen=lock | (gray<=52) | fixed_back
    y=ml.luma(base)
    value=safe_light(gray,y,shade,panels,frozen)
    active=~frozen&((np.abs(delta).max(2)>.01)|(value!=y))
    image=base.copy()
    if active.any():
        tint=base.astype('f')-y[...,None]+delta
        out=exact(ml.gamut_map(value,tint),value)
        image[active]=out[active]
    original=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
    checks=direct.audit(gray,original,image,lock,panels)
    if any(p['edges']!=p['retained'] for p in checks):
        raise ValueError('Material pass damaged a line')
    if not np.array_equal(image[frozen],base[frozen]):
        raise ValueError('Unexpected background change')
    changed=np.any(image!=base,axis=2)
    classes[~changed]=0
    return image,classes,dict(version=VERSION,checks=checks,changed=int(changed.sum()),
        adjusted_light=int((value!=y).sum()),frozen=int(frozen.sum()),
        planned=plan,review=[p['panel'] for p in checks if not p['passed']])
