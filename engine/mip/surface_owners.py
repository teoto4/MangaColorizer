"""Link visible materials to a specific portrait in this scan.

Owner numbers are 1-based positions in the supplied portraits, not cast IDs.
A silhouette belongs to at most one portrait. Ambiguity is encoded as zero.
These links are hypotheses and never update an approved profile.
"""
import cv2
import numpy as np

from .instance_person import GRID
from .panel_structure import overlap

VERSION = 'surface-owners-1'
SKIN,HAIR,CLOTH = 1,3,10


def _crop(a, rect):
    l,t,r,b = rect
    return a[t:b,l:r]


def _area(box):
    return (box[2]-box[0])*(box[3]-box[1])


def _expand(box, shape):
    x,y,r,b = box
    h,w = shape
    dx,dy = round((r-x)*.16),round((b-y)*.16)
    return [max(0,x-dx),max(0,y-dy),min(w,r+dx),min(h,b+dy)]


def _frames(shape, layout):
    # A small inset takes precedence over the background panel that surrounds it.
    frames = layout['panels']
    ref = np.zeros(shape,np.int32)
    for i,r in sorted(enumerate(frames,1),key=lambda p:-_area(p[1]['rect'])):
        _crop(ref,r['rect'])[:] = i
    return ref,{p['id']:n for n,p in enumerate(frames,1)}


def _body(row, layout, rows):
    others = [p for p in rows if p is not row and not row.get('overlay')
              and p.get('frame')==row.get('frame')]
    possible = []
    for body in layout['bodies']:
        rect = body['rect']
        if body['score']<.52 or overlap(row['face'],rect)<.69:
            continue
        if not any(overlap(p['face'],rect)>.49 for p in others):
            possible.append(rect)
    return min(possible,key=_area,default=None)


def _prior(parts, layout, rows, frames, ids):
    # Rectangles give a weak prior. A tie must not depend on face ordering.
    assigned = np.zeros(parts.shape,np.uint8)
    done = np.zeros_like(assigned)
    for i,p in enumerate(rows,1):
        rank = np.zeros_like(done)
        body = _body(p,layout,rows)
        frame = ids.get(p.get('frame'))
        if body is not None:
            _crop(rank,body)[:] = 1
            if frame and not p.get('overlay'):
                rank[frames!=frame] = 0
        box = _expand(p['head'],parts.shape)
        v = _crop(parts,box)
        _crop(rank,box)[(v==HAIR)|(v==SKIN)] = 3
        _crop(rank,p['head'])[:] = 4
        assigned[(rank==done)&(rank>0)] = 0
        update = rank>done
        assigned[update] = i
        done[update] = rank[update]
    assigned[~np.isin(parts,(SKIN,HAIR,CLOTH))] = 0
    return assigned


def _coverage(z, rect, shape):
    h,w = shape
    target = [round(x*span/org) for x,span,org in zip(rect,GRID[::-1]*2,(w,h,w,h))]
    inside = _crop(z,target)
    return float((inside>0).mean()) if inside.size else 0.


def _match(shape, detections, rows):
    slots = [None]*len(rows)
    for j,(box,value,z) in enumerate(detections):
        if z.shape != GRID or not np.isfinite(z).all() or not 0<=value<=1:
            raise ValueError('Invalid figure proposal')
        if value<.39 or not rows:
            continue
        score = [.62*_coverage(z,p['face'],shape)+.38*_coverage(z,p['head'],shape) for p in rows]
        primary = int(np.argmax(score))
        other = max((v for i,v in enumerate(score) if i!=primary),default=0.)
        best = score[primary]
        if best<.43 or other>.44 or best-other<.31:
            continue
        quality = value*(.55+.45*best)*(1.-other*.5)
        if slots[primary] is None or quality>slots[primary][0]:
            slots[primary] = (quality,j,z)
    return slots


def _check(shape, layout, rows):
    if len(rows)>255 or len({r['id'] for r in rows})!=len(rows):
        raise ValueError('Too many or duplicate portraits')
    h,w = shape
    for boxes in ([r[k] for r in rows for k in ('head','face')],
                  [b['rect'] for b in layout['panels']+layout['bodies']]):
        if any(not (0<=x<r<=w and 0<=y<b<=h) for x,y,r,b in boxes):
            raise ValueError('Coordinates outside the original scan')


def attribute(parts, layout, rows, detections):
    """Return owner IDs, conservative evidence strength (0..255), and a trace.

    The ID map includes a weak single-body suggestion for unresolved skin.
    Its strength is zero. Consumers use only strong silhouettes for colour.
    """
    _check(parts.shape,layout,rows)
    frames,ids = _frames(parts.shape,layout)
    prior = _prior(parts,layout,rows,frames,ids)
    slots = _match(parts.shape,detections,rows)
    h,w = parts.shape
    assigned = np.zeros_like(prior)
    strength = np.zeros_like(prior)
    best = np.zeros(parts.shape,'f')
    second = best.copy()
    trace = []
    for i,(slot,p) in enumerate(zip(slots,rows),1):
        quality = 0.
        index = None
        if slot:
            quality,index,z = slot
            field = np.tanh(.55*z.astype('f'))
            score = cv2.resize(field,(w,h))
            reliable = np.clip(score,0.,quality)
        else:
            score = np.zeros_like(best)
            reliable = score.copy()
        score += np.float32(prior==i)*.16
        known = ((parts==CLOTH)&(quality>=.60))|(((parts==SKIN)|(parts==HAIR))&(quality>=.40))
        score *= known
        reliable *= known
        if quality<.40:
            score[(prior==i)&(parts==SKIN)] = .45
        core = _crop(parts,p['head'])
        take = (_crop(prior,p['head'])==i)&((core==HAIR)|(core==SKIN))
        _crop(score,p['head'])[take] = 2.1
        beat = score>best
        assigned[beat] = i
        strength[beat] = np.rint(reliable[beat]*255).astype('uint8')
        np.maximum(second,np.minimum(best,score),out=second)
        np.maximum(best,score,out=best)
        trace.append(dict(index=i,portrait=p['id'],figure=index,quality=round(quality,6),
                          frame=p.get('frame'),overlay=bool(p.get('overlay'))))
    margin = best-second
    assigned[margin<.09] = 0
    strength[margin<.30] = 0
    for i,(p,item) in enumerate(zip(rows,trace),1):
        here = ids.get(p.get('frame'))
        if here and not p.get('overlay'):
            assigned[(assigned==i)&(frames>0)&(frames!=here)] = 0
        item['pixels'] = int(np.count_nonzero(assigned==i))
        item['strong'] = int(np.count_nonzero((assigned==i)&(strength>=153)))
    strength[assigned==0] = 0
    report = dict(version=VERSION,status='hypothesis',rows=trace,
                  figures=[dict(rect=list(box),score=round(float(value),6)) for box,value,_ in detections])
    return assigned,strength,report
