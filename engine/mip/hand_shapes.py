"""Candidate outlines from the original scan, with independent scale and point cues."""
import json
from pathlib import Path

import cv2
import numpy as np

from . import portrait_context as pc
from .runtime import digest,local


VERSION = 'hand-shapes-1'
FILE = 'anime_hand_v1_s.onnx'
MODEL = '408750ad39645fcdc0c5e774aa45a73941b2e785fc5611fb7d3d9790a41899c0'
SUPPORT = ('skin.onnx','sam2.1_hiera_tiny.encoder.onnx','sam2.1_hiera_tiny.decoder.onnx')


def weights(root):
    path = local(root,Path('models/hands')/FILE)
    spec = json.loads((root/'Config/hand-weights.json').read_text('utf-8-sig'))['hand']
    if (spec['name']!=FILE or spec['sha256']!=MODEL or path.stat().st_size!=spec['bytes']
            or digest(path)!=MODEL):
        raise ValueError('Изменились веса поиска кистей')
    return path


def auxiliaries(root):
    table = json.loads((root/'artifacts.json').read_text('utf-8-sig'))
    known = {w['name']:w['sha256'] for w in table if w['name'] in SUPPORT}
    paths = [local(root,Path('models')/name) for name in SUPPORT]
    if not all(digest(path)==known[path.name] for path in paths):
        raise ValueError('Изменились модели для уточнения ладоней')
    return paths,known


def windows(shape,panels):
    h,w = shape
    yield 'page640',(0,0,w,h),640
    yield 'page960',(0,0,w,h),960
    if not 0<len(panels)<=64:
        raise ValueError('Некорректное число панелей')
    for item in panels:
        x,y,r,b = item['rect']
        if not (0<=x<r<=w and 0<=y<b<=h):
            raise ValueError('Панель за границами рисунка')
        pad = round(min(b-y,r-x)*.05)
        yield 'panel',(max(0,x-pad),max(0,y-pad),min(w,r+pad),min(h,b+pad)),640
    span = max(1,round(min(w,h)*.76))
    step = max(1,round(span*.59))
    def positions(length):
        n = min(9,1+int(np.ceil((length-span)/step)))
        return np.linspace(0,length-span,n,dtype=np.int32).tolist()
    for y in positions(h):
        for x in positions(w):
            yield 'tile',(x,y,x+span,y+span),640


def detect(det,gray,rect,side):
    x,y,r,b = rect
    h,w = b-y,r-x
    scale = side/max(h,w)
    crop = cv2.resize(gray[y:b,x:r],(max(1,round(w*scale)),max(1,round(h*scale))),
                      interpolation=cv2.INTER_AREA)
    t,l = ((side-s)//2 for s in crop.shape)
    image = np.full((side,side),114,np.uint8)
    image[t:t+crop.shape[0],l:l+crop.shape[1]] = crop
    v = det.run(None,{'images':np.tile(image.astype('f')/255,(1,3,1,1))})[0][0].T
    if v.ndim!=2 or v.shape[-1]!=5 or not np.isfinite(v).all():
        raise ValueError('Некорректный выход поиска кистей')
    candidates = v[v[:,4]>=.18]
    scores = candidates[:,4]
    cx,cy,rw,rh = (candidates[:,:4]/scale).T
    boxes = np.stack([cx-l/scale-rw/2+x,cy-t/scale-rh/2+y,rw,rh],1)
    for i in cv2.dnn.NMSBoxes(boxes.tolist(),scores.tolist(),.18,.45)[:48]:
        left,top,width,height = map(float,boxes[i])
        bounds = [max(x,left),max(y,top),min(r,left+width),min(b,top+height)]
        if min(bounds[2]-bounds[0],bounds[3]-bounds[1])>=8:
            yield dict(score=round(float(scores[i]),5),rect=[round(z,2) for z in bounds])


def iou(a,b):
    x,y,r,t = a
    l,u,j,v = b
    overlap = max(min(r,j)-max(x,l),0)*max(min(t,v)-max(y,u),0)
    return overlap/max((r-x)*(t-y)+(j-l)*(v-u)-overlap,1)


def fuse(rows):
    """Several overlapping tiles count as just one view of a candidate."""
    hits = sorted(rows,key=lambda r:-r['score'])
    groups = []
    while hits and len(groups)<32:
        anchor = hits[0]
        if anchor['score']<.5:
            break
        rest,group = [],[anchor]
        for item in hits[1:]:
            if iou(anchor['rect'],item['rect'])>.32:
                group.append(item)
            else:
                rest.append(item)
        hits = rest
        views = sorted({q['view'] for q in group})
        if len(views)<2:
            continue
        rect = np.average([q['rect'] for q in group],axis=0,weights=[q['score']**2 for q in group])
        groups.append(dict(rect=np.rint(rect).astype(int).tolist(),score=anchor['score'],views=views))
    return groups


def survey(root,gray,panels,stop):
    det = pc.detector(weights(root))
    hits = []
    for view,rect,side in windows(gray.shape,panels):
        if stop():
            raise InterruptedError('Поиск кистей остановлен')
        hits.extend(dict(item,view=view) for item in detect(det,gray,rect,side))
    return fuse(hits)


def grown(shape,box,pad):
    x,y,r,b = box
    h,w = shape
    return max(0,x-pad),max(0,y-pad),min(w,r+pad),min(h,b+pad)


def detail(net,gray,box):
    from semantic import segment
    x,y,r,b = box
    pad = min(round(max(gray.shape)*.18),round(.58*max(r-x,b-y)))
    a,t,j,u = grown(gray.shape,box,pad)
    mask = np.zeros_like(gray)
    mask[t:u,a:j] = segment(net,np.ascontiguousarray(gray[t:u,a:j]))
    return mask


def select_mask(box,agreement,candidates):
    ref = agreement&box
    best,choice = -float('inf'),None
    for i,(mask,confidence) in enumerate(candidates):
        if not np.isfinite(confidence) or not np.isfinite(mask).all():
            raise ValueError('Неверные оценки границы кисти')
        ratio = mask.sum()/max(1,box.sum())
        cover = (mask&box).sum()/max(1,mask.sum())
        overlap = (mask&ref).sum()/max(1,ref.sum())
        score = confidence+.14*cover+.18*overlap-.55*max(0.,ratio-.9)-.8*max(0.,.29-ratio)
        if score>best:
            best = score
            choice = mask,dict(index=i,confidence=round(float(confidence),5),
                               area=round(float(ratio),5),support=round(float(overlap),5),
                               inside=round(float(cover),5))
    if choice is None:
        raise ValueError('Нет контуров кисти')
    return choice


def outline(nets,gray,hand,old,crop):
    """The detector supplies a centre. SAM sees the hand and part of the arm."""
    import object_mask as om
    x,y,r,b = hand
    span = max(r-x,b-y)
    a,t,j,u = grown(gray.shape,hand,round(2.25*span))
    tile = np.ascontiguousarray(gray[t:u,a:j])
    enc,dec = nets
    source = om.encode(enc,tile)
    centre = [(x+r-1)*.5-a,(y+b-1)*.5-t]
    masks,probs = om.decode(dec,source,[[centre,[0.,0.]]],[[1,-1]],tile.shape)
    fields = masks.reshape(-1,256,256)
    if not np.isfinite(fields).all() or len(probs.ravel())!=len(fields):
        raise ValueError('Неверное число контуров кисти')
    l,v,right,bottom = grown(gray.shape,hand,round(.25*span))
    roi = np.s_[v:bottom,l:right]
    near = np.s_[v-t:bottom-t,l-a:right-a]
    box = np.zeros_like(gray[roi],bool)
    box[y-v:b-v,x-l:r-l] = True
    pairs = ((cv2.resize(m,tile.shape[::-1])[near]>=.0625,float(q)) for m,q in zip(fields,probs.ravel()))
    best,report = select_mask(box,(old[roi]==1)&(crop[roi]==1),pairs)
    full = np.zeros_like(gray,bool)
    full[roi] = best
    return full,report


def surface(gray,hand,old,crop,lock,sam):
    """Permit one more boundary pixel only on a connected, corroborated light surface."""
    x,y,r,b = hand
    span = max(r-x,b-y)
    l,t,j,u = grown(gray.shape,hand,round(.21*span))
    q = np.s_[t:u,l:j]
    xx,yy = np.meshgrid(np.arange(l,j),np.arange(t,u))
    roi = (xx>=x)&(xx<r)&(yy>=y)&(yy<b)
    pad = .115*span
    close = (xx>=x-pad)&(xx<r+pad)&(yy>=y-pad)&(yy<b+pad)
    g,point = gray[q],sam[q]
    joint = (old[q]==1)&(crop[q]==1)
    seeds = (joint|point)&roi
    if not seeds.any():
        return q,np.zeros_like(point)
    level = np.clip(float(np.median(g[seeds]))*.72,85.,202.)
    _,cc = cv2.connectedComponents(np.uint8(g>=level),connectivity=4)
    size = np.bincount(cc.ravel())
    support = np.bincount(cc[seeds],minlength=len(size))
    ok = (support>=.55*size)&(support>=max(2,round(span*span*.0012)))
    ok[0] = False
    edge = cv2.dilate(np.uint8(point),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))>0
    return q,(point|(edge&ok[cc]))&~lock[q]&(g>65)&close
