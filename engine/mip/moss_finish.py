"""Final, vetoable colour pass on an already checked MOSS result.

Two different errors require different evidence. Saturated leftovers from an
earlier generator need only chroma correction. A highlight requires both a
bright original mark and a corresponding local light peak in the aligned draft.
"""
import cv2
import numpy as np

from . import moss_light as ml, portrait_context as pc
from .context_color import lerp, smooth


def _ramp(x, offset, width):
    return np.clip((x-offset)/width,0.,1.)


def residual(gray, image, aligned, quality, shield):
    """Estimate conflicting pigmentation. Never copy a donor edge or brightness."""
    value = ml.luma(image)
    tint = image.astype('f')-value[:,:,None]
    pigment = aligned.astype('f')-ml.luma(aligned)[:,:,None]
    target = cv2.resize(smooth(pigment,3.8),gray.shape[::-1])*1.28
    distance = np.linalg.norm(tint-target,axis=2)
    strength = np.linalg.norm(tint,axis=2)
    excess = strength-np.linalg.norm(target,axis=2)
    weight = _ramp(distance,9,20)*(.4+.6*_ramp(excess,-2,12))*_ramp(strength,8,18)
    weight *= _ramp(value,30,36)*(.42+.58*quality)
    weight = smooth(weight,2.1)*_ramp(gray.astype('f'),32,23)
    weight *= 1.-shield
    return lerp(tint,target,weight),weight


def highlights(gray, aligned, lock, rows):
    level = ml.luma(aligned)
    spread = (aligned.max(2)-aligned.min(2)).astype('f')
    near_white = _ramp(level,173,65)*(1.-_ramp(spread,10,36))
    local = _ramp(level-smooth(level,9.2),12,34)
    halo = cv2.dilate(near_white*local,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    # Source evidence. Width is relative to the original page, never the draft.
    y = gray.astype('f')
    r = int(np.clip(round(min(gray.shape)/95.),6,18))
    compact = (gray>=228)&~lock
    _,indices,stats,_ = cv2.connectedComponentsWithStats(compact.astype('uint8'),8)
    area = stats[:,cv2.CC_STAT_AREA]
    scale = (min(gray.shape)/1120.)**2
    keep = (area>6*scale)&(area<2000*scale)
    keep[0] = False
    dots = keep[indices]*_ramp(y-ml.mean(y,r),12,44)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
    background = cv2.morphologyEx(gray,cv2.MORPH_OPEN,kernel)
    # Reject the perimeter of a large white field even if a small part of it is narrow.
    widths = cv2.distanceTransform(compact.astype('uint8'),cv2.DIST_L2,5)
    broad = cv2.dilate(widths,np.ones((2*r+1,2*r+1),np.uint8))
    narrow = _ramp(y-background,27,65)*(1.-_ramp(broad,.4*r,.6*r))
    ink = 1.-_ramp(ml.mean((y<65).astype('f'),3),.074,.136)
    faces = np.zeros_like(y)
    for row in rows:
        l,t,u,b = row['face']
        faces[t:b,l:u] = 1.
    weight = np.maximum(dots,narrow)*_ramp(y,224,26)*ink
    weight *= cv2.resize(halo,gray.shape[::-1])
    weight *= 1.-smooth(faces,4.).clip(0,1)
    weight[(faces>0)|lock] = 0.
    return weight.clip(0,1)


def finish(gray, base, image, lock, panels, draft, quality, rows, claims, stop):
    """An appearance match or an edit lock takes precedence over this pass."""
    if stop():
        raise InterruptedError('MOSS остановлен')
    if gray.shape!=quality.shape or gray.shape!=claims.shape or not np.isfinite(quality).all():
        raise ValueError('Некорректная карта уверенности MOSS')
    protected = lock|(claims!=0)
    # Avoid hard colour steps at the boundary of the matched hair.
    shield = np.maximum(pc.features(gray.shape,rows),smooth(claims!=0,2.6)).clip(0,1)
    shield[protected] = 1.
    tone,move = residual(gray,image,draft,quality,shield)
    shine = highlights(gray,draft,protected,rows)*(1.-shield)
    tone *= 1.-.95*shine[:,:,None]
    lum = ml.luma(image)
    lift = shine*np.clip(gray.astype('f')-lum,0,41)
    candidates = []
    audit = dict(pigment_pixels=int((move>.20).sum()),glint_pixels=int((shine>.38).sum()),
                 trials=candidates)
    for ratio in (.60,.36,.15,0.):
        if stop():
            raise InterruptedError('MOSS остановлен')
        target = np.rint(lum+lift*ratio)
        out = ml.gamut_map(target,tone)
        untouched = protected|((move<.01)&(shine<.01))
        out[untouched] = image[untouched]
        tests = ml.inspect(gray,base,out,lock,panels)
        rejected = [item['panel'] for item in tests if not item['passed']]
        candidates.append(dict(gain=ratio,rejected=rejected))
        if not rejected:
            audit.update(gain=ratio,changed=int(np.any(out!=image,axis=2).sum()))
            return out,tests,audit
    audit.update(gain=None,changed=0)
    return image,None,audit
