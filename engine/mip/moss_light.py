"""Lift only illumination and chroma from an optional illustrated draft.

All operations retain the source grid. No pixels of the new drawing, glyphs,
contours or landmarks are pasted into the output.
"""
import cv2
import numpy as np

import registration
import semantic
from .context_color import lerp, smooth
from .portrait_context import features


def luma(x):
    return cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32)


def mean(x, r):
    return cv2.boxFilter(x, -1, (2*r+1, 2*r+1))


def guided(y, field, r=5, eps=340.):
    """Local linear fit regularized in 8-bit source intensity units."""
    y = y[:,:,None]
    mx = mean(y,r)[:,:,None]
    mf = mean(field,r)
    slope = (mean(y*field,r)-mx*mf)/(mean(y*y,r)[:,:,None]-mx*mx+eps)
    return y*mean(slope,r)+mean(mf-slope*mx,r)


def donor_field(gray, raw, *, include_rgb=False, retry=None):
    if (gray.ndim!=2 or raw.ndim!=3 or raw.shape[2]!=3 or
            min(raw.shape[:2])<96 or abs(gray.shape[1]/gray.shape[0]-raw.shape[1]/raw.shape[0])>.035):
        raise ValueError('MOSS aspect ratio mismatch')
    rgb, info = registration.align(gray,raw)
    if info['selected'] < .52 and retry is not None:
        attempt = retry(gray,raw,info)
        if attempt is not None:
            rgb,info = attempt
    if info['selected'] < .52:
        raise ValueError('MOSS не удержал геометрию исходника')
    h,w = rgb.shape[:2]
    y = luma(rgb)
    source = cv2.resize(gray,(w,h),interpolation=cv2.INTER_AREA).astype('f')
    a,b = registration.gradients(source),registration.gradients(y)
    def energy(x):
        return mean((x*x).sum(2),18)
    error = energy(a-b)/(energy(a)+energy(b)+.03)
    quality = smooth(np.clip((.83-error)*2.35,0,1),6)
    # Estimate illumination on paper after suppressing thin dark strokes.
    # This rejects most new eyelashes, strands, folds, panel lines and lettering.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
    def close(x):
        return cv2.morphologyEx(x,cv2.MORPH_CLOSE,kernel)
    clean = close(y)
    density = np.clip((y-20)/65,.08,1.)*np.clip((source-22)/75,.2,1.)
    delta = smooth(clean-close(source),3.7)
    pigment = rgb.astype('f')-y[:,:,None]
    chroma = smooth(pigment*density[:,:,None],3.7)/smooth(density,3.7)[:,:,None].clip(.05)
    # Medium-size light on a bright surface may be a leaf reflection. Copy only
    # positive soft energy where it cannot create a new dark edge.
    highlights = np.clip(smooth(clean,1.9)-smooth(clean,10)-5,0,27)
    delta += highlights*np.clip((source-120)/110,0,1)*.52
    field = guided(source,np.dstack([delta,chroma]))
    # Keep broad reflected light in smooth paper interiors. Do not copy any
    # dark residuals or cut-outs around new lines in the proposed drawing.
    mid = smooth(clean,1.14)-smooth(clean,10.5)
    supported = smooth(source>183,3.6)
    floor = smooth(y>123,5.2)
    paper = np.clip((supported-.86)/.13,0,1)*np.clip((floor-.7)/.24,0,1)
    glow = np.clip((mid-6)*1.5,0,52)*np.clip((y-151)/74,0,1)
    field = np.dstack([field,glow*np.clip((source-158)/84,0,1)*smooth(paper,2.4)])
    scale = gray.shape[::-1]
    result = cv2.resize(field,scale),cv2.resize(quality,scale),info
    return (*result, rgb) if include_rgb else result


def gamut_map(target, tint):
    """Preserve luminance without hard clipping a single colour channel."""
    gain = np.minimum((255-target)/np.maximum(1,tint.max(2)),target/np.maximum(1,-tint.min(2)))
    return np.rint(target[:,:,None]+tint*gain.clip(0,1)[:,:,None]).clip(0,255).astype('uint8')


def ink_floor(gray, before, target):
    """Reduce only shading that opposes a strong source stroke."""
    def slope(a):
        return cv2.Sobel(a,cv2.CV_32F,1,0),cv2.Sobel(a,cv2.CV_32F,0,1)
    x,y = slope(gray)
    a,b = slope(target)
    u,v = slope(before)
    energy = x*x+y*y
    strong = (energy>260.**2)&((x*u+y*v)>.63*energy)
    low = (.58*energy-a*x-b*y).clip(0)
    backoff = np.where(strong,low/np.maximum((u-a)*x+(v-b)*y,1),0)
    backoff = cv2.dilate(backoff.clip(0,1),np.ones((3,3),np.uint8))
    correction = smooth(backoff,1.58)
    return target+(before-target)*(correction*1.35).clip(0,1)


def pigments(gray, base, lock, field, q, rows):
    """Return luma, colour offsets and an upper bound on the new contribution."""
    if field.shape!=(*gray.shape,5) or q.shape!=gray.shape or not np.isfinite(field).all() or not np.isfinite(q).all():
        raise ValueError('Некорректная карта света')
    field = field.astype(np.float32,copy=False)
    q = np.clip(q.astype(np.float32,copy=False),0,1)
    y = gray.astype('f')
    old = luma(base)
    delta = (field[:,:,0]-old+y).clip(-125,42)
    raw_ab = field[:,:,1:4]
    orig = base.astype('f')-old[:,:,None]
    # Reduce fog across flat black hair and preserve white catchlights.
    detail = features(gray.shape,rows)
    factor = np.clip((y-33)/96,0,1)
    amount = factor*(.70+.30*q)*(1-.97*detail)
    amount[lock] = 0.
    # Never amplify an opposing artificial hue. The luma mapping remains separate
    # so dark objects need not become blue simply to appear to be in shade.
    saturation = np.linalg.norm(raw_ab,axis=2)
    gain = 1.16+.10*np.clip((24-saturation)/18,0,1)
    blend = lerp(orig,raw_ab*gain[:,:,None],np.minimum(1,1.08*amount))
    mapped = np.rint(old+amount*delta).clip(0,255)
    flare = np.clip((250-mapped)*.66,0,38)
    mapped += np.minimum(amount*field[:,:,4],flare)
    lift = smooth(np.clip((mapped-124)/112,0,1),2.5)
    mapped -= np.clip(amount*lift*6,0,6)
    mapped = ink_floor(gray,old,mapped)
    mapped[lock] = old[lock]
    return mapped, blend*1.08, amount


def draw(base, lock, mapped, tint, amount, strength):
    old = luma(base)
    target = np.rint(old+(mapped-old)*strength)
    # Preserve donor pigment on softer passes, subject to available brightness.
    old_rgb = base.astype('f')-old[:,:,None]
    colour = old_rgb + (tint-old_rgb)*min(1.,1.21*strength)
    result = gamut_map(target,colour)
    restore = lock | (amount<.012)
    result[restore] = base[restore]
    return result


def line_check(g, before, image):
    """Fraction of strong, directed pencil edges still present at the same pixels."""
    y = luma(image)
    def slope(a):
        return cv2.Sobel(a,cv2.CV_32F,1,0),cv2.Sobel(a,cv2.CV_32F,0,1)
    gx,gy = slope(g)
    norm2 = gx*gx+gy*gy
    strong = norm2 > 310.**2
    bx,by = slope(luma(before))
    strong &= gx*bx+gy*by > .65*norm2
    dx,dy = slope(y)
    kept = strong & (gx*dx+gy*dy > .46*norm2)
    count = int(strong.sum())
    return count, int(kept.sum())


def inspect(gray, base, result, lock, panels):
    if result.dtype!=np.uint8 or result.shape!=base.shape:
        raise ValueError('MOSS output mismatch')
    if not np.array_equal(result[lock],base[lock]) or np.any(result[gray<=32]!=gray[gray<=32,None]):
        raise ValueError('MOSS нарушил защиту оригинала')
    checks = []
    for panel in [*panels, dict(id='whole-page',rect=[0,0,*gray.shape[::-1]])]:
        cut = lambda a: semantic.crop(a,panel['rect'])
        g,old,new = cut(gray),cut(base),cut(result)
        prior = registration.match_score(g,old)
        score = registration.match_score(g,new)
        edges,kept = line_check(g,old,new)
        diff = np.abs(luma(new)-g)
        page = panel['id']=='whole-page'
        okay = (score>=prior-(.024 if page else .032) and
                (edges<160 or kept>=edges*.988) and float(diff.mean())<=(36 if page else 52))
        checks.append(dict(panel=panel['id'],source_match=prior,candidate_match=score,
                           edges=edges,retained=kept,luma_error=round(float(diff.mean()),3),passed=okay))
    return checks


def render(gray, base, lock, panels, lights, *, stop=lambda:False):
    trials = []
    for gain in (1.,.88,.75,.60,.44,.28):
        if stop():
            raise InterruptedError('MOSS остановлен')
        candidate = draw(base,lock,*lights,gain)
        checks = inspect(gray,base,candidate,lock,panels)
        failed = [p['panel'] for p in checks if not p['passed']]
        trials.append(dict(gain=gain,rejected=failed))
        if not failed:
            return candidate,dict(checks=checks,trials=trials,gain=gain)
    raise ValueError('MOSS не прошёл контроль штрихов и света')
