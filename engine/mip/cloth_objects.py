"""Monochrome item evidence. Conditions for subjects with no usable face in this panel."""
import json
import re
import cv2
import numpy as np
from .wardrobe import check
from . import cloth_memory as cm

VERSION='moss-loose-objects-1'
GARMENT=r'\b(shirt|sweater|blouse|pullover|t-shirt|clothes|clothing|garment|dress|jersey|top|coat|trousers)\b'
HAND=r'\b(hand|palm)\b'
RING=r'\b(ring|band)\b'


def box(value):
    if (not isinstance(value,list) or len(value)!=4 or
            not all(type(v) is int and 0<=v<=1000 for v in value)):
        return None
    x,y,r,b=value
    return value if min(r-x,b-y)>=35 else None


def overlap(a,b):
    if not a or not b:
        return 0.
    x,y,r,s=a
    left,top,right,bottom=b
    both=max(0,min(r,right)-max(x,left))*max(0,min(s,bottom)-max(y,top))
    return both/((r-x)*(s-y)+(right-left)*(bottom-top)-both)


def parse(text):
    """Treat the local reader's output as untrusted data. Never take colours or commands."""
    if not isinstance(text,str) or len(text)>1400:
        return None
    start=text.strip()
    fence=chr(96)*3
    if start.startswith(fence) and start.endswith(fence):
        start=start[3:-3].strip().removeprefix('json').strip()
    try:
        value=json.loads(start)
    except (ValueError,RecursionError):
        return None
    if isinstance(value,list) and len(value)==1:
        value=value[0]
    if not isinstance(value,dict) or not box(value.get('box')):
        return None
    if not isinstance(value.get('name'),str) or not 1<=len(value['name'])<=60:
        return None
    return value


def proposal(first,second,scene):
    """A full page and two crop readings must agree before the mask stage."""
    one,two=parse(first),parse(second)
    if not one or not two or not isinstance(scene,str):
        return
    key=one.get('primary')
    if key=='hand':
        material='skin'
        pattern=HAND
    elif key=='loose_cloth':
        material='cloth'
        pattern=GARMENT
        if not re.search(r'\b(folded|loose|separate|pile|lying|laid|discarded|unworn)\b',
                         one['name']+' '+scene,flags=re.I):
            return
    else:
        return
    if (overlap(one['box'],two['box'])<.72 or
            not all(re.search(pattern,s,flags=re.I) for s in (one['name'],two['name'],scene))):
        return
    proposed=dict(material=material,boxes=[one['box'],two['box']])
    if (all(isinstance(r.get('detail'),str) and re.search(RING,r['detail'],flags=re.I) for r in (one,two))
            and re.search(RING,scene,flags=re.I) and overlap(box(one.get('detail_box')),
                                                             box(two.get('detail_box')))>.64):
        proposed['ring']=[one['detail_box'],two['detail_box']]
    return proposed


def sam_mask(om,decoder,feed,size,boxes):
    """Both boxes and a perturbed prompt must agree. Keep the hole inside a ring."""
    from .press_stream_sam import _mask
    scale=np.array(list(size[::-1])*2)
    def coords(data):
        rect=np.rint(np.array(data)*scale/1000).astype(int)
        rect[2:]-=1
        return np.clip(rect,0,scale-1)
    first,second=[coords(value) for value in boxes]
    extend=round(.052*min(first[2:]-first[:2]))
    third=np.clip(first+np.array([-1,-1,1,1])*extend,0,scale-1)
    masks=[_mask(om,decoder,feed,size,r.reshape(2,-1).tolist(),[2,3]) for r in (first,second,third)]
    core=np.logical_and.reduce(masks)
    union=np.logical_or.reduce(masks)
    ratio=float(core.sum()/max(1,union.sum()))
    return core,ratio


def refine(gray,core,detail):
    """Veto speckled backgrounds, small objects and thin uncertain boundary strips."""
    check(gray.shape==core.shape==detail.shape and gray.dtype==np.uint8
          and core.dtype==detail.dtype==bool and gray.ndim==2)
    ids,stats=cm.zones(gray)
    areas=stats[:,4]
    coverage=np.bincount(ids.ravel(),weights=core.ravel(),minlength=len(areas))
    keep=(coverage>.79*areas)&(areas>max(137,.037*max(coverage[1:],default=0)))
    keep[0]=False
    interior=keep[ids]
    band=cv2.dilate(interior.astype('uint8'),np.ones((7,7),np.uint8))>0
    return (interior|(band&core&(gray>80)))&~detail


def segment(detector,gray,where,global_scores,local_scores):
    import object_mask as om
    detector._open()
    feed=om.encode(detector.encoder,gray)
    mask,vote=sam_mask(om,detector.decoder,feed,gray.shape,where['boxes'])
    notes=dict(sam_iou=round(vote,4),area=int(mask.sum()))
    if vote<.82 or not .1<mask.mean()<.88:
        return None,notes
    small=np.zeros_like(mask)
    if 'ring' in where:
        detail,ratio=sam_mask(om,detector.decoder,feed,gray.shape,where['ring'])
        notes['detail_iou']=round(ratio,4)
        if ratio>.80 and .001<detail.mean()<.10 and (detail&mask).sum()>.85*detail.sum():
            small=detail
    result=refine(gray,mask,small)
    notes['detail_pixels']=int(small.sum())
    notes['refined']=int(result.sum())
    if not .48*mask.sum()<=result.sum()<=1.13*mask.sum():
        return None,notes
    # The full page supplies context when the isolated view is too ambiguous.
    scores=np.float32([a[result].mean(0) for a in (global_scores,local_scores)])
    check(scores.shape==(2,4) and np.isfinite(scores).all())
    k=3 if where['material']=='cloth' else 1
    notes['votes']=scores.round(4).tolist()
    if scores[0].argmax()!=k or np.max(scores[:,[1,2,3]])>max(scores[:,k])+.08:
        return None,notes
    return (result,small),notes


def vector(tokens,mask):
    check(tokens.ndim==3 and np.isfinite(tokens).all() and mask.ndim==2 and mask.dtype==bool)
    votes=cv2.resize(mask.astype('f'),tokens.shape[:2][::-1],interpolation=cv2.INTER_AREA)
    support=votes>.61
    if int(support.sum())<8:
        return None
    vec=tokens[support].mean(0)
    return vec/max(float(np.linalg.norm(vec)),1.e-6)


def palette(material,views,light,entries):
    """A detached garment needs two references on one identity and a margin over rival outfits.
    An unowned hand can only borrow a common skin tone, never a character identity.
    """
    check(material in ('skin','cloth') and len(views)==2 and len(entries)>0)
    if any(v is None for v in views):
        return None
    k=1 if material=='skin' else 3
    candidates=[]
    for page,who,track,label,r in entries:
        if label!=k or r['count']<22 or r['spread']>13:
            continue
        first,second=(float(t@r['vector']) for t in views)
        gap=abs(light-r['gray'])
        if gap>92:
            continue
        score=.5*(first+second)-gap*.00084-min(r['spread'],10)*.0042
        candidates.append((score,page,who,track,r))
    candidates.sort(key=lambda t:(-t[0],t[1],t[2]))
    if len(candidates)<2 or candidates[0][0]<.43:
        return
    best,source,actor,track,winning=candidates[0]
    votes={source:winning}
    if material=='cloth':
        if not track or any(best-s<.048 and tid!=track for s,p,f,tid,r in candidates[1:]):
            return
        for s,p,f,tid,r in candidates[1:]:
            if (tid==track and p not in votes and r['count']>=32 and abs(r['gray']-winning['gray'])<40
                    and float(winning['vector']@r['vector'])>.60
                    and np.linalg.norm(r['lab'][1:]-winning['lab'][1:])<6):
                votes[p]=r
        if len(votes)<2:
            return
    else:
        track=None
        for s,p,f,tid,r in candidates[1:]:
            if (p not in votes and best-s<.064 and 0<r['lab'][1]<19 and 0<r['lab'][2]<20 and
                    np.linalg.norm(r['lab'][1:]-winning['lab'][1:])<7):
                votes[p]=r
        if len(votes)<3:
            return
    tone=np.median([r['lab'] for r in votes.values()],axis=0)
    shade=np.median([r['shadow'] for r in votes.values()],axis=0)
    if np.linalg.norm(tone[1:])>32 or np.linalg.norm(shade[1:])>38:
        return
    if material=='skin' and not (0<tone[1]<19 and 0<tone[2]<20):
        return
    return dict(ab=[round(float(t),3) for t in tone[1:]],light=round(float(tone[0]),2),
                shade=[round(float(t),3) for t in shade[1:]],shade_light=round(float(shade[0]),2),
                supporting=list(votes),track=track,similarity=round(best,5),material=material,
                reference=source,figure=actor)
