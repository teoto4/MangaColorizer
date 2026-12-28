"""Local multi-scale QA on the original drawing. Boxes and masks are hypotheses.

The independent locator can raise a review flag even if the image segmenter
fails entirely. Neither a rectangle nor a colour anomaly grants edit permission.
"""
from dataclasses import dataclass
import cv2
import numpy as np
from .ink_locator import Witness,THRESHOLD
from .ink_parts import Detection
from .cloth_book import ensure

VERSION='illustrated-review-1'
TARGET=(2,3)


def area(box):
    a,b,c,d=box
    return (c-a)*(d-b)


def overlap(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))


def iou(a,b):
    common=overlap(a,b)
    return common/max(1,area(a)+area(b)-common)


def window(shape,box,ratio):
    h,w=shape[:2]
    l,t,r,b=box
    radius=max(145,round(.5*max(r-l,b-t)*ratio))
    left=max(0,min(w-2*radius,(l+r)//2-radius))
    top=max(0,min(h-2*radius,(t+b)//2-radius))
    return left,top,min(w,left+radius*2),min(h,top+radius*2)


def views(gray,locate):
    result=[]
    width=gray.shape[1]
    for side in (640,960):
        for mirror in (False,True):
            for item in locate(gray[:,::-1] if mirror else gray,side):
                if item.category not in TARGET or item.score<THRESHOLD:
                    continue
                a,b,c,d=item.box
                box=(width-c,b,width-a,d) if mirror else item.box
                result.append(((side,mirror),Witness(item.category,item.score,box)))
    return result


@dataclass
class Proposal:
    category:int
    box:tuple
    votes:int
    score:float
    conflict:bool=False


def propose(calls):
    # A mirrored detection cannot create an object. Multiple scales/views of
    # one classifier remain a single family of evidence.
    proposals=[]
    for tag,obj in sorted(calls,key=lambda p:-p[1].score):
        if tag[1] or obj.category not in TARGET or obj.score<THRESHOLD:
            continue
        if any(obj.category==p.category and iou(obj.box,p.box)>.35 for p in proposals):
            continue
        group={}
        for key,p in calls:
            if p.category==obj.category and p.score>=THRESHOLD and iou(p.box,obj.box)>.35:
                if key not in group or p.score>group[key].score:
                    group[key]=p
        if len(group)<2 and obj.score<.30:
            continue
        box=tuple(int(n) for n in np.rint(np.median([p.box for p in group.values()],axis=0)))
        proposals.append(Proposal(obj.category,box,len(group),max(p.score for p in group.values())))
    for a in proposals:
        a.conflict=any(a.category!=b.category and
                       overlap(a.box,b.box)>.18*min(area(a.box),area(b.box)) for b in proposals)
    return proposals


def dark_bar(image):
    """Also recognise narrow dark rectangles that a generative mask might straddle."""
    if max(image.shape)>384:
        image=cv2.resize(image,(max(1,round(384*image.shape[1]/max(image.shape))),
                                max(1,round(384*image.shape[0]/max(image.shape)))),interpolation=cv2.INTER_AREA)
    binary=np.uint8(image<18)
    short=min(binary.shape)
    if short<15:
        return False
    binary=cv2.morphologyEx(binary,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    count,labels,stats,_=cv2.connectedComponentsWithStats(binary)
    for k in range(1,count):
        x,y,w,h,n=stats[k]
        if n<max(35,.009*image.size):
            continue
        points=cv2.findNonZero(np.uint8(labels[y:y+h,x:x+w]==k))
        _,size,_=cv2.minAreaRect(points)
        s,l=sorted(size)
        if l>max(16,short*.28) and s>=2 and l>=3*s and n>.68*(l+1)*(s+1):
            return True
    # Also look for strips that join a silhouette. Genuine black backgrounds
    # lack two parallel contrasting edges. Transform only this small test crop.
    h,w=image.shape
    for angle in range(-24,25,4):
        trial=cv2.warpAffine(image,cv2.getRotationMatrix2D((w/2,h/2),angle,1.),(w,h),borderValue=127)
        for arr in (trial,trial.T):
            length=max(16,round(arr.shape[0]*.47))
            for width in range(max(3,round(short*.045)),max(5,round(short*.21)),2):
                n=arr.shape[1]-width-4
                core=cv2.boxFilter(np.float32(arr<=12),-1,(width,1),anchor=(0,0),borderType=cv2.BORDER_CONSTANT)
                sides=np.minimum(arr[:,:n],arr[:,4+width:])>=22
                stripe=np.float32(core[:,2:2+n]>.9)*(1.+sides.astype('f'))
                support=cv2.boxFilter(stripe,-1,(1,length),borderType=cv2.BORDER_CONSTANT)
                if support.max()>1.4:
                    return True
    return False


def veto(gray,proposal,guards):
    box=proposal.box
    for hit in guards:
        if hit.score>=.24 and overlap(box,hit.box)>.10*min(area(box),area(hit.box)):
            return 'protected'
    a,b,c,d=box
    if dark_bar(gray[b:d,a:c]):
        return 'protected'
    return 'conflict' if proposal.conflict else ''


def local_masks(gray,box,segment):
    for side,ratio in ((640,4.5),(960,6.)):
        x,y,r,d=window(gray.shape,box,ratio)
        for obj in segment(gray[y:d,x:r],side):
            a,b,c,e=obj.box
            yield ('crop',side),Detection(obj.category,obj.score,(x+a,y+b,x+c,y+e),obj.probability)


def combine(query,calls):
    """One vote per view. A mask is always clipped to the independent search box."""
    box=query.box
    x,y,r,d=box
    matching={}
    opponent=0.
    for view,part in calls:
        match=iou(box,part.box)
        if match<.20:
            continue
        if part.category!=query.category:
            if part.category in (0,1,2,3,4,5) and match>.38:
                opponent=max(opponent,part.score)
            continue
        if part.score>=.16 and (view not in matching or part.score>matching[view].score):
            matching[view]=part
    heat=np.zeros((d-y,r-x),'f')
    total=0.
    for part in matching.values():
        u,v,w,h=part.box
        a,b,c,e=max(u,x),max(v,y),min(w,r),min(h,d)
        heat[b-y:e-y,a-x:c-x]+=part.probability[b-v:e-v,a-u:c-u]*part.score
        total+=part.score
    confidence=max([p.score for p in matching.values()] or [0.])
    if not matching or confidence<.24:
        return 'box',None,len(matching),confidence
    if opponent>=max(.4,confidence-.05):
        return 'conflict',None,len(matching),confidence
    support=heat>=total*128
    if support.sum()<max(14,.05*support.size):
        return 'box',None,len(matching),confidence
    # A weak locator or a single segmenter view cannot establish good boundaries.
    strong=(query.votes>=2 and query.score>=.46 and confidence>=.36 and len(matching)>=2)
    item=Detection(query.category,confidence,box,np.uint8(np.rint(heat/total).clip(0,255)))
    return ('candidate' if strong else 'uncertain'),item,len(matching),confidence


def review(gray,locate,segment,protect):
    """Return reports and optional masks. The procedure never writes to the original."""
    ensure(gray.dtype==np.uint8 and gray.ndim==2 and min(gray.shape)>=32 and gray.size<=12000000,
           'Диагностика рассчитана на исходные сканы до 12 Мп.')
    options=propose(views(gray,locate))
    if not options:
        return []
    guards=[part for side in (640,960) for part in protect(gray,side)]
    full=None
    results=[]
    for index,obj in enumerate(options):
        reason=veto(gray,obj,guards)
        if not reason and index>=12:
            reason='limit'
        votes=0
        score=0.
        region=None
        if not reason:
            if full is None:
                full=[(('page',side),part) for side in (960,1280) for part in segment(gray,side)]
            calls=full+list(local_masks(gray,obj.box,segment))
            reason,region,votes,score=combine(obj,calls)
        results.append((dict(category=obj.category,box=list(obj.box),status=reason,
                             views=obj.votes,locator=obj.score,segments=votes,segmenter=score),region))
    return results
