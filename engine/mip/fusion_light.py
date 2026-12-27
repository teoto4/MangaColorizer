"""One source grid, two independent colour donors. Experimental offline comparator."""
import cv2
import numpy as np

from . import moss_direct as direct, moss_light as ml, moss_detail, press_edges as edges, instance_person
from .press_light import exact
from .runtime import digest

VERSION = 'fusion-light-1'
blur = direct.blur
ramp = direct.ramp


def blend(a,b,weight):
    return a+(b-a)*weight


def protect_chapters(gray,mask,texts):
    """Grow a text lock to a fully ruled caption, including one cut by a page edge."""
    h,w = gray.shape
    ink = gray<=64
    out = mask.copy()
    for x,y,r,b in texts:
        tw,th = r-x,b-y
        if tw<32 or th<16 or tw*th>.12*gray.size:
            continue
        def around(test,pos,step,reach):
            for i in range(reach+1):
                k = pos+i*step
                if k<0 or k>=len(test):
                    break
                if test[k]:
                    return k
        vertical = np.all(ink[y:b],axis=0)
        l = around(vertical,x,-1,max(9,tw//6))
        right = around(vertical,r-1,1,max(9,tw//6))
        if l is None or right is None:
            continue
        horizontal = np.all(ink[:,l:right+1],axis=1)
        reach = min(h//5,max(th,tw))
        top = around(horizontal,y,-1,reach)
        bottom = around(horizontal,b-1,1,reach)
        if top is None and y<=reach and bottom is not None:
            top = 0
        if bottom is None and h-b<=reach and top is not None:
            bottom = h-1
        if top is None or bottom is None:
            continue
        rect = np.s_[top:bottom+1,l:right+1]
        if ((bottom-top)*(right-l)<min(.13*gray.size,4*tw*th)
                and ink[top:bottom+1,[l,right]].all()
                and np.mean(gray[rect]>185)>.59):
            out[rect] = True
    return out


def bodies(root, gray, cache):
    items, info = instance_person.detect(root,gray,cache)
    support = np.zeros_like(gray,'f')
    for box,score,field in items:
        prob = 1/(1+np.exp(-field.astype('f').clip(-30,30)))
        np.maximum(support,cv2.resize(prob,gray.shape[::-1]),out=support)
    return support,dict(info,instances=len(items))


def evidence(root, gray, donors, cache, stop):
    import json
    import onnxruntime as rt
    import surfaces
    model = root/'models/foreground.onnx'
    if 'foreground' not in cache:
        spec = next(row for row in json.loads((root/'artifacts.json').read_bytes()) if row['name']==model.name)
        if digest(model)!=spec['sha256']:
            raise ValueError('Foreground model hash mismatch')
        opts = rt.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        cache['foreground'] = rt.InferenceSession(str(model),opts,providers=['CPUExecutionProvider'])
        cache['fg_sha'] = spec['sha256']
    support,info = bodies(root,gray,cache)
    mattes = []
    for layer in (gray,*donors):
        if stop():
            raise InterruptedError('Fusion stopped')
        values = surfaces.foreground(cache['foreground'],layer)
        if not np.isfinite(values).all():
            raise ValueError('Invalid foreground probabilities')
        mattes.append(cv2.resize(values,gray.shape[::-1]).clip(0,1))
    return np.stack(mattes),support,dict(info,foreground=cache['fg_sha'])


def silhouette(gray, mattes, body):
    """Combine line-art evidence, foreground agreement and the original figure detector."""
    if (mattes.shape!=(3,*gray.shape) or body.shape!=gray.shape or
        not np.isfinite(mattes).all() or not np.isfinite(body).all()):
        raise ValueError('Incompatible masks')
    fg = np.median(mattes,axis=0)
    # An entire colour page may be labelled foreground by one model.
    fg = np.maximum(fg,.64*mattes[0])
    alpha = ramp(np.maximum(fg,body),.16,.64)
    y = gray.astype('f')
    k = max(3,round(max(gray.shape)/205))
    # Edge-aware sampling in the original grey coordinate system.
    alpha = ml.guided(y,np.repeat(alpha[:,:,None],3,axis=2),k,96)[:,:,0]
    return ramp(blur(alpha.clip(0,1),1.25),.025,.94)


def extend_surface(moss, fg, lock):
    """Stop a missing cheek inside a continuous warm object from admitting scenery."""
    r,g,b = cv2.split(moss.astype('f'))
    support = (r-b>19)&(r-g>7)&(g-b>-12)&(g>52)&(r>92)&~lock
    n,ids,stats,_ = cv2.connectedComponentsWithStats(np.uint8(support),connectivity=4)
    area = stats[:,4]
    hits = np.bincount(ids[fg>.89],minlength=n)
    ok = (area>=300)&(area<.31*fg.size)&(hits>.51*area)
    ok[0] = False
    inside = ok[ids]
    if not inside.any():
        return fg
    # Keep narrow original strokes between two parts of the same region.
    attached = cv2.morphologyEx(np.uint8(inside),cv2.MORPH_CLOSE,np.ones((7,7),'uint8'))
    return np.maximum(fg,blur(attached.astype('f'),1.8))


def light_field(gray, donor):
    """Estimate colour and local irradiance. Suppress unsupported narrow donor strokes."""
    src = gray.astype('f')
    radius = np.clip(max(gray.shape)/1600,.7,1.5)
    y = ml.luma(donor)
    k = 2*round(3*radius)+1
    pen = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
    clean = cv2.morphologyEx(y,cv2.MORPH_CLOSE,pen)
    sy = cv2.morphologyEx(src,cv2.MORPH_CLOSE,pen)
    # Estimate a slowly varying difference on continuous surfaces. Preserve
    # chromatic structure without using a generated pixel as linework.
    reliability = (.035+.965*ramp(y-clean,-70,-8))*(.04+.96*ramp(src,12,110))
    reliability *= .1+.9*ramp(y,7,60)
    pigment = donor.astype('f') - y[...,None]
    signal = np.dstack((.64*(clean-sy)+.36*(y-src),pigment))
    def estimate(r):
        total = blur(reliability,r)
        return blur(signal*reliability[...,None],r)/np.maximum(total,.025)[...,None]
    fine = estimate(1.48*radius)
    broad = estimate(5.2*radius)
    # If only the donor has a dark narrow line, favour the surrounding light.
    thin = ramp(clean-y,13,56)*(1-ramp(sy-src,12,54))
    frac = .12+.86*blur(cv2.dilate(thin,pen),1.65*radius)
    f = blend(fine,broad,frac[...,None])
    f = ml.guided(src, f, max(2,round(2.5*radius)),300.)
    f[...,0] = f[...,0].clip(-187,106)
    return f


def panel_conflicts(gray, y, panels):
    """Sobel at a crop perimeter has reflected samples, unlike the whole page."""
    bad = np.zeros_like(gray,bool)
    def row(a,b):
        x = cv2.Sobel(a,cv2.CV_32F,1,0)[0]
        u = cv2.Sobel(b,cv2.CV_32F,1,0)[0]
        return (np.abs(x)>310.) & (u*x <= .46*x*x)
    for panel in panels:
        x,t,r,b = panel['rect']
        if not (0<=x<r<=gray.shape[1] and 0<=t<b<=gray.shape[0]):
            raise ValueError('Bad panel coordinates')
        if min(b-t,r-x)<2:
            continue
        for g,v,m in ((gray[t:b,x:r],y[t:b,x:r],bad[t:b,x:r]),
                      (gray[t:b,x:r].T,y[t:b,x:r].T,bad[t:b,x:r].T)):
            m[0] |= row(g[:2],v[:2])
            m[-1] |= row(g[:-3:-1],v[:-3:-1])
    return bad


def rim(gray,body,field,tint,lum,lock):
    """Estimate reflected colour just inside a silhouette from nearby lit background."""
    size = max(6,round(max(gray.shape)/108))
    bg = (1-ramp(body,.02,.28))*np.float32((gray>70)&~lock)
    light = np.clip(gray.astype('f')+field[...,0],0,255)
    valid = bg*ramp(light,103,214)
    samples = ml.mean(valid,size)
    surround = ml.mean(field[...,1:]*valid[...,None],size)/np.maximum(.04,samples)[...,None]
    # The darkest strokes stay exactly as supplied by the print.
    strength = ramp(samples,.035,.43)*body*ramp(lum,22,66)*(1.-ramp(lum,180,244))
    target = tint+strength[...,None]*(np.clip(surround,-48,48)*.35)
    return target,lum+strength*(10+np.minimum(14,np.ptp(surround,axis=2)*.24))


def texture_light(gray, target):
    """Use a locally affine print on dense screentones, with a contrast reserve."""
    src = gray.astype('f')
    sx,sy = moss_detail._sobel(src)
    pattern = ml.mean(np.float32(sx*sx+sy*sy>76**2),9)
    amount = ramp(pattern,.105,.36)
    diff = ml.mean(target-src,6)
    paper = np.maximum(0,src-32.)
    dark = np.clip(diff/np.maximum(28,ml.mean(paper,6)),-.417,0)
    light = np.clip(diff/np.maximum(28,ml.mean(255.-src,6)),0,.39)
    affine = src + dark*paper + light*(255.-src)
    return blend(target,affine,amount)


def consistent_field(src, y, mp, fp, body, lock):
    """Sample a dominant family of donor hues in large connected neutral fabric.

    If the monochrome drawing splits materials or several hues are strongly
    supported, abstain. No palette or coordinates are specific to a chapter.
    """
    r,g,b = cv2.split(mp)
    sheet = (body>.76)&~lock&(src>68)&(y+r>53)&(r-b<12)&(g-b<18)&(b-r<80)
    n,ids,stats,_ = cv2.connectedComponentsWithStats(np.uint8(sheet),connectivity=4)
    result = fp.copy()
    minimum = max(1200,.015*src.size)
    for k in np.flatnonzero(stats[1:,4]>=minimum)+1:
        x,t,w,h,area = map(int,stats[k])
        sl = np.s_[t:t+h,x:x+w]
        which = ids[sl]==k
        samples = fp[sl][which]
        chroma = np.ptp(samples,axis=1)
        valid = chroma>23
        if valid.sum()<.5*area:
            continue
        a = samples[:,0]-samples[:,1]
        baxis = .57735*(samples[:,0]+samples[:,1]-2*samples[:,2])
        hue = np.arctan2(baxis,a)
        votes = np.exp(1j*hue[valid])
        center = np.angle(np.mean(votes))
        # One refinement pass discounts a minority colour cast.
        agree = np.cos(hue-center)>.82
        if (agree & valid).sum()<.59*valid.sum():
            continue
        center = np.angle(np.mean(np.exp(1j*hue[agree&valid])))
        sim = np.cos(hue-center)
        core = (sim>.92)&valid
        if core.sum()<.61*valid.sum():
            continue
        ref = np.median(samples[core],axis=0)
        ref -= np.dot(ref,np.float32([.299,.587,.114]))
        q = (1-ramp(sim,.60,.92))*ramp(chroma,9,23)
        result[sl][which] = blend(samples,ref,q[:,None])
    return result


def palette_bias(src,y,mp,fy,fp,body,lock):
    """Use only slowly varying, compatible palette estimates on figures.

    Averaging in a coarse grid prevents donor eyes, folds and clouds from
    leaking into the geometry of the MOSS foreground. Never use a red/blue
    average when the donors disagree about skin vs cloth.
    """
    h,w = src.shape
    grid = (max(12,round(w/9)),max(12,round(h/9)))
    sigma = max(3.2,max(h,w)/280)
    def average(data):
        small = cv2.resize(data,grid,interpolation=cv2.INTER_AREA)
        return cv2.resize(blur(small,sigma),(w,h),interpolation=cv2.INTER_LINEAR)
    def warmth(p):
        return ramp(p[...,0]-p[...,2],11,27)*ramp(p[...,0]-p[...,1],4,15)
    mc,fc = np.ptp(mp,axis=2),np.ptp(fp,axis=2)
    warm = warmth(mp)*ramp(y,54,112)
    neutral = (1-ramp(mc,9,24))*(1-warm)
    cool = ramp(mp[...,2]-mp[...,0],9,26)*(1-warm)*(1-neutral)
    # A missing donor figure cannot contribute a background to a cheek.
    reliable = body**2*(~lock)*ramp(src,55,115)*ramp(y,47,105)*ramp(src+fy,42,102)
    reliable *= 1.-ramp(np.abs(fy+src-y),62,126)
    relight = np.zeros_like(y)
    tint = mp*(1.09-.065*warm)[...,None]
    for kind,trust,amount,limit in (
            (warm,warmth(fp),.29,30.),
            (cool,ramp(fp[...,2]-fp[...,0],6,24),.62,48.),
            (neutral,(1.-warmth(fp))*ramp(fc,10,26),.83,71.)):
        valid = kind*trust*reliable
        weight = average(valid)
        bias = average(np.clip(fp-mp,-limit,limit)*valid[...,None])/np.maximum(.024,weight)[...,None]
        light = average(np.clip(fy+src-y,-49,48)*valid)/np.maximum(.024,weight)
        use = kind*ramp(weight,.018,.12)*ramp(y,32,89)
        relight += use*light*.28
        tint += bias*(amount*use)[...,None]
    return tint,relight


def targets(gray, moss, flux, fg, lock):
    """Use MOSS detail and colour on figures, FLUX low frequencies on the set."""
    src = gray.astype('f')
    y = ml.luma(moss)
    mp = moss.astype('f')-y[...,None]
    field = light_field(gray,flux)
    fp = field[...,1:]
    fy = field[...,0]
    # Keep coloured highlights inside heavy original black fills on the MOSS path.
    body = fg.clip(0,1)
    screen = ramp(src,32,115)
    swatches = consistent_field(src,y,mp,fp,body,lock)
    person,relight = palette_bias(src,y,mp,fy,swatches,body,lock)
    amt = (1.-body)*screen
    # A thin black stroke on lit paper carries a fraction of that light.
    # Preserve its original opacity instead of restoring a white fringe.
    base = cv2.morphologyEx(src,cv2.MORPH_CLOSE,np.ones((9,9),'uint8'))
    opacity = src / np.maximum(base,1.)
    floor = .535*src
    shade = src+fy*opacity
    floor_zone = ramp(blur((src<92).astype('f'),9),.0005,.075)
    shade += np.maximum(floor-shade,0)*floor_zone
    target = blend(y+relight,shade,amt)
    tint = blend(fp*1.025*ramp(src,28,76)[...,None],person,body[...,None])
    tint,target = rim(gray,body,field,tint,target,lock)
    # Keep room for colour in bright paper and deep shadow.
    room = np.maximum(0,tint.max(2))
    foot = np.maximum(0,-tint.min(2))
    target = np.minimum(target,255.-room*.988)
    target = np.maximum(target,foot*.94)
    target = blend(target,texture_light(gray,target),1.-body).clip(0,255)
    return target,tint


def local_repair(gray, target, fixed, stop, panels):
    """Relax only the neighbourhood of failed stencils, never reset the entire page."""
    source = gray.astype('f')
    original = cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
    ref = edges.geometry(gray,original,original)
    y = np.rint(target.clip(0,255))
    y[fixed] = source[fixed]
    before = y.copy()
    trace = []
    soft = source + np.maximum(source-32.,0.)*np.clip(ml.mean(y-source,18)/np.maximum(30.,ml.mean(source,18)-32.),-.345,0.)
    for radius,weight in ((11,.16),(16,.36),(21,.55),(32,.78),(48,1.),(82,1.),(105,1.)):
        if stop():
            raise InterruptedError('Fusion stopped')
        bad = edges.blocked(ref,y) | panel_conflicts(gray,y,panels)
        if not bad.any():
            break
        if bad.sum()<=80000:
            y,steps = edges.project(ref,source,y,fixed,stop)
            bad = edges.blocked(ref,y) | panel_conflicts(gray,y,panels)
        else:
            steps = []
        trace.append(dict(steps=steps,remaining=int(bad.sum()),radius=radius))
        if not bad.any():
            break
        # A hard switch to paper on a failing 3x3 neighbourhood creates a new
        # seam. Blend back gradually, then project just the remaining conflicts.
        distance = cv2.distanceTransform(np.uint8(~bad),cv2.DIST_L2,5)
        coverage = 1.-ramp(distance,2.,radius+2.)
        smooth = coverage*coverage*(3.-2.*coverage)
        toward = soft if radius<48 else source
        y = np.rint(y+(toward-y)*(weight*smooth))
        y[fixed] = source[fixed]
    if edges.blocked(ref,y).any() or panel_conflicts(gray,y,panels).any():
        raise ValueError('Local line protection failed. Keep the two original layers.')
    return y,dict(passes=trace,adjusted=int((y!=before).sum()))


def pale_objects(gray,moss,donor,fg,lock):
    """Recover a continuous light-tone surface split between sky and warm shadow.

    The foreground decision may itself have a hole. Require a single ink-bounded
    source tone, a coherent warm vote inside the person, and an independent
    nearby MOSS palette. Ambiguous white paper and text must abstain.
    """
    y = ml.luma(moss)
    candidates = (gray>198)&(np.ptp(moss,axis=2)<14)&(y>195)&~lock
    n,ids,stats,_ = cv2.connectedComponentsWithStats(np.uint8(candidates),connectivity=4)
    state = []
    changes = []
    for k in np.flatnonzero(stats[1:,4]>.01*gray.size)+1:
        x,t,w,h,area = map(int,stats[k])
        if area>.22*gray.size or min(w,h)<.07*min(gray.shape):
            continue
        mask = ids==k
        tone = gray[mask]
        if (tone.std()>11 or np.mean(tone>=250)>.09 or np.mean(fg[mask]>.82)<.32):
            continue
        witness = mask & (fg>.82)
        pixels = donor[witness].astype('f')
        r,g,b = pixels.T
        warm = (r-b>12)&(r-g>6)&(g-b>-6)
        if warm.mean()<.68 or np.median(pixels)>165:
            continue
        radius = round(min(gray.shape)*.17)
        nearby = cv2.distanceTransform(np.uint8(~mask),cv2.DIST_L2,5)<radius
        r,g,b = cv2.split(moss.astype('f'))
        support = nearby&~mask&(fg>.8)&(r-b>20)&(r-g>7)&(g-b>-8)&(r<253)&(b>70)&~lock
        if support.sum()<max(256,.055*area):
            continue
        samples = moss[support].astype('f')
        median = np.median(samples,axis=0)
        if np.percentile(np.linalg.norm(samples-median,axis=1),65)>43:
            continue
        # A thin crease or a speech tail may cut off a small piece. Join
        # only adjacent islands of the same original tone, with compatible
        # foreground and donor evidence. Never grow into the white lettering.
        ring = cv2.dilate(np.uint8(mask),np.ones((17,17),'uint8'))>0
        neighbours,counts = np.unique(ids[ring&~mask],return_counts=True)
        for part,count in zip(neighbours,counts):
            if part==0 or count<20 or not 150<=stats[part,4]<.22*area:
                continue
            px,py,pw,ph = map(int,stats[part,:4])
            region = np.s_[py:py+ph,px:px+pw]
            patch = ids[region]==part
            values = gray[region][patch]
            if (np.mean(fg[region][patch]>.82)<.80 or abs(np.median(values)-np.median(tone))>8
                    or values.std()>13 or np.mean(values>=250)>.16):
                continue
            estimate = np.median(donor[region][patch],axis=0)
            if np.linalg.norm(estimate-np.median(pixels,axis=0))>40:
                continue
            mask[region] |= patch
        tone = gray[mask]
        # The donor chooses broad temperature, never a new mark on a blank object.
        color = .84*median+.16*np.median(pixels[warm],axis=0)
        luminance = float(np.dot(color,np.float32([.299,.587,.114])))
        shade = luminance+tone.astype('f')-np.median(tone).astype('f')
        changes.append((mask,shade,color-luminance))
        xx,yy,ww,hh = cv2.boundingRect(mask.astype('uint8'))
        state.append(dict(rect=[xx,yy,xx+ww,yy+hh],pixels=int(mask.sum()),agreement=round(float(warm.mean()),4),
                          anchor=np.rint(color).astype(int).tolist(),status='hypothesis'))
    return changes,state


def render(gray, moss, flux_raw, mattes, body, lock, panels, stop=lambda:False):
    if (gray.dtype!=np.uint8 or gray.ndim!=2 or moss.shape!=(*gray.shape,3) or
        moss.dtype!=np.uint8 or lock.shape!=gray.shape or lock.dtype!=np.bool_):
        raise ValueError('Incompatible source and MOSS print')
    flux, alignment = direct.align(gray,flux_raw)
    fg = extend_surface(moss,silhouette(gray,mattes,body),lock)
    target,tint = targets(gray,moss,flux,fg,lock)
    changes,state = pale_objects(gray,moss,flux,fg,lock)
    for mask,shade,color in changes:
        target[mask] = shade
        tint[mask] = color
    original = cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
    fixed = lock | (gray<=32)
    y = ml.luma(moss)
    y[lock] = gray[lock]
    target[fixed] = y[fixed]
    # Existing verified reflections are retained inside solid fills.
    adjustable = lock | ((gray<=32)&(y==gray))
    value, repair = local_repair(gray,target,adjustable,stop,panels)
    result = exact(ml.gamut_map(value,tint),value)
    keep = (gray<=32)&(value==y)
    result[keep] = moss[keep]
    result[adjustable] = original[adjustable]
    audit = direct.audit(gray,original,result,adjustable,panels)
    if any(p['retained']!=p['edges'] for p in audit):
        raise ValueError('A panel lost a stroke')
    # Preserve the original Direct verdict as a separate review flag. A lit
    # sky can legitimately deviate from the luminance of blank white paper.
    return result, fg, dict(version=VERSION,alignment=alignment,repair=repair,checks=audit,pale_objects=state,
                            paper_pixels=int(lock.sum()),paper_errors=int(np.any(result[lock]!=original[lock],axis=1).sum()),
                            direct_review=[p['panel'] for p in audit if not p['passed']])
