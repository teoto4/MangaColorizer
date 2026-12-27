"""Local manga head crops and instance masks. Everything here is a hypothesis."""
import json
import cv2
import numpy as np
import semantic
from . import context_backends, instance_person, portrait_context as pc
from .runtime import digest

VERSION = 'fusion-portraits-1'


def verify(root, cache, names):
    registry = json.loads((root/'artifacts.json').read_bytes())
    for name in names:
        path = root/'models'/name
        expected = next(row['sha256'] for row in registry if row['name']==name)
        stamp = (name,path.stat().st_mtime_ns,expected)
        if stamp not in cache:
            if digest(path)!=expected or path.resolve().parent!=semantic.MODELS.resolve():
                raise ValueError('Invalid portrait model')
            cache[stamp] = True
        yield name,expected


def overlap(box, rect):
    return semantic.intersection(box,rect)/max(1,semantic.area(box))


def heads(net, gray):
    h,w = gray.shape
    items = list(pc.detect(net,gray,.465))
    if not items:
        # Give a cropped close-up a frame. Do not retry every detected portrait.
        scale = .82
        mat = cv2.getRotationMatrix2D((w*.5,h*.5),0,scale)
        canvas = cv2.warpAffine(gray,mat,(w,h),borderValue=255)
        for (x,y,r,b),score in pc.detect(net,canvas,.41):
            sx,sy = mat[:,2]
            box = [max(0,round((x-sx)/scale)),max(0,round((y-sy)/scale)),
                   min(w,round((r-sx)/scale)),min(h,round((b-sy)/scale))]
            if min(box[2]-box[0],box[3]-box[1])>=.21*min(w,h):
                items.append((box,score))
    return [(rect,conf) for rect,conf in items
            if max(rect[2]-rect[0],rect[3]-rect[1])>=min(64,.1*min(w,h))][:24]


def bind(gray, items, fields, panels):
    h,w = gray.shape
    heads = []
    for box,score in items:
        x,y,r,b = box
        a,d = r-x,b-y
        probs = []
        for field in fields:
            v,u = field.shape
            # Pixel ownership in the centre of a head is more useful than bounding-box IoU.
            sub = field[int((y+.25*d)*v/h):int((b-.25*d)*v/h),int((x+.25*a)*u/w):int((r-.25*a)*u/w)]
            probs.append(float(np.mean(1/(1+np.exp(-sub.astype('f').clip(-25,25))))) if sub.size else 0.)
        rank = sorted(probs+[0.,0.],reverse=True)
        owner = int(np.argmax(probs))+1 if rank[0]>.46 and rank[0]-rank[1]>.19 else 0
        parts = [(semantic.area(p['rect']),p['id']) for p in panels if overlap(box,p['rect'])>.64]
        heads.append(dict(head=box,score=score,face=[x+a//8,y+d//6,r-a//8,b],
                          figure=owner,frame=min(parts)[1] if parts else None))
    # A merged instance is not an identity witness.
    counts = [p['figure'] for p in heads]
    for row in heads:
        if counts.count(row['figure'])>1:
            row['figure'] = 0
    return heads


def detect(root, gray, panels, cache):
    path = context_backends.weights(root,('head',),cache,pack='portraits')['head']
    if 'head_net' not in cache:
        cache['head_net'] = pc.detector(path)
    items = heads(cache['head_net'],gray)
    detections,person = instance_person.detect(root,gray,cache)
    manifest = dict(verify(root,cache,('identity.onnx','distance.onnx')))
    manifest.update(person=person['sha256'],head=digest(path))
    fields = np.asarray([t for _,_,t in detections],dtype='float16')
    rows = bind(gray,items,fields,panels)
    vectors = np.array(pc.describe(gray,rows),dtype='f')
    if not np.isfinite(vectors).all():
        raise ValueError('Invalid identity descriptor')
    return dict(heads=rows,figures=[dict(rect=b,score=float(p)) for b,p,_ in detections],
                weights=manifest,version=VERSION),fields,vectors


def links(rows, dists):
    """Only direct matches within a chapter. Never transitive across ambiguous faces."""
    if len(rows)<2:
        return [[] for row in rows]
    if dists.shape!=(4,len(rows),len(rows)) or not np.isfinite(dists).all():
        raise ValueError('Incompatible identity scores')
    dist = np.median(dists,axis=0)
    result = [[] for _ in rows]
    for i,a in enumerate(rows):
        if not a['figure']:
            continue
        for j,b in enumerate(rows):
            gap = abs(a['page']-b['page'])
            if j==i or not b['figure'] or gap>4:
                continue
            if not gap and (a['frame']==b['frame'] or a['figure']==b['figure']):
                continue
            score = dist[i,j]
            if score>.078 or np.max(dists[:,i,j])>.128:
                continue
            if (score>.055 and min(a['score'],b['score'])<.53) or (gap>2 and score>.054):
                # A rotated or partial head must also match another appearance on
                # a third page. This allows a bridge only with three direct edges.
                if not any(k not in (i,j) and c['page'] not in (a['page'],b['page'])
                           and abs(c['page']-a['page'])<=3 and abs(c['page']-b['page'])<=3
                           and c['figure'] and c['score']>=.61 and
                           max(dist[i,k],dist[j,k])<.077 and min(dist[i,k],dist[j,k])<.055
                           for k,c in enumerate(rows)):
                    continue
            ambiguous = False
            for k,c in enumerate(rows):
                if k in (i,j):
                    continue
                # A lookalike visible next to either subject makes the link unsafe.
                if (c['page']==a['page'] and c['frame']==a['frame'] and dist[k,j]<score+.032 or
                    c['page']==b['page'] and c['frame']==b['frame'] and dist[k,i]<score+.032):
                    ambiguous = True
                    break
            if not ambiguous:
                result[i].append(dict(page=b['page'],figure=b['figure'],distance=round(float(score),5)))
    return result


def chapter(pages):
    """The caller supplies pages from one work only, in reading order."""
    rows,features = [],[]
    for i,(data,vectors) in enumerate(pages):
        if len(data['heads'])!=len(vectors):
            raise ValueError('Missing portrait descriptors')
        rows.extend(dict(h,page=i) for h in data['heads'])
        features.extend(vectors)
    dists = pc.affinity([],features)
    paths = links(rows,dists)
    tracks = [{} for page in pages]
    for row,paths_for_head in zip(rows,paths):
        if row['figure']:
            tracks[row['page']][row['figure']] = paths_for_head
    return tracks,dists,rows
