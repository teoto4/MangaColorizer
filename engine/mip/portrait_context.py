"""Additional portrait evidence on the full page, including borderless panels.

Rows remain local to the job. A detection does not imply a known identity.
"""
import cv2
import numpy as np
from PIL import Image

import semantic
from . import context_backends, understanding
from .runtime import fingerprint

VERSION = 'portrait-evidence-2'


def detector(path):
    import onnxruntime as rt
    options = rt.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    return rt.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])


def detect(net, gray, threshold, side=1056):
    if side%32 or not 320<=side<=1600:
        raise ValueError('Detector side must be a multiple of 32 in 320..1600')
    h, w = gray.shape
    scale = side / max(h, w)
    scaled = cv2.resize(gray, (max(1, round(scale*w)), max(1, round(scale*h))), interpolation=cv2.INTER_AREA)
    y, x = [(side-v)//2 for v in scaled.shape]
    canvas = np.full((side, side), 114, np.uint8)
    canvas[y:y+scaled.shape[0], x:x+scaled.shape[1]] = scaled
    data = np.tile(canvas.astype('f') / 255, (1, 3, 1, 1))
    out = net.run(None, {'images': data})[0][0].T
    if out.ndim != 2 or out.shape[1] != 5 or not np.isfinite(out).all():
        raise ValueError('Bad detection tensor')
    cand = out[out[:, 4] > threshold]
    rect = cand[:, :4].copy()
    rect[:, :2] -= rect[:, 2:]/2
    keep = cv2.dnn.NMSBoxes(rect.tolist(), cand[:, 4].tolist(), threshold, .47)
    for i in keep:
        l, t, u, v = rect[i]
        l, t, r, b = np.round((np.array([l,t,l+u,t+v]) - [x,y,x,y])/scale).astype(int).tolist()
        box = [max(l,0), max(t,0), min(w,r), min(h,b)]
        if min(box[2]-box[0], box[3]-box[1]) >= 28:
            yield box, round(float(cand[i,4]), 3)


def pair(faces, heads, panels, page):
    """Match one face to one head. A panel miss never creates a new full-page frame."""
    used = set()
    for face, score in faces:
        if score < .45:
            continue
        proposals = []
        for i, (head, probability) in enumerate(heads):
            if i in used or not .72 <= semantic.area(head)/semantic.area(face) <= 14:
                continue
            overlap = semantic.intersection(head, face)/semantic.area(face)
            if overlap < .69:
                continue
            proposals.append((overlap * probability, i))
        if not proposals:
            continue
        _, i = max(proposals)
        used.add(i)
        head, probability = heads[i]
        panel = understanding.panel_index(face, panels)
        yield dict(id='portrait-' + fingerprint([page, face])[:16],
                   status='hypothesis', face=face, head=head,
                   frame=panels[panel]['id'] if panel is not None else None,
                   face_score=score, head_score=probability)


def portraits(root, gray, panels, page, cache):
    paths = context_backends.weights(root, ('face','head'), cache, pack='portraits')
    net = detector(paths['face'])
    faces = list(detect(net, gray, .307))
    heads = list(detect(detector(paths['head']), gray, .383))
    rows = list(pair(faces, heads, panels, page))
    # Retry only small, unassigned heads. Confine the extra expensive scale
    # to the face detector. Do not change established face coordinates.
    missed = [(b,v) for b,v in heads if v>.62 and
              semantic.area(b)<.022*gray.size and not any(b==r['head'] for r in rows)]
    if missed and len(rows)<24:
        close = detect(net,gray,.52,1472)
        for row in pair(close,missed,panels,page):
            if not any(semantic.intersection(row['face'],r['face'])>.32*min(
                    semantic.area(row['face']),semantic.area(r['face'])) for r in rows):
                row['face_scale'] = 1472
                rows.append(row)
    return rows[:24]


def keypoints(root, folder, gray, rows):
    """Run the same CPU landmark model used by Studio on unmodified drawing crops."""
    if not rows:
        return
    from .studio_acting import landmarks
    source = folder/'scan.png'
    if not source.exists():
        Image.fromarray(gray).save(source)
    boxes = [dict(image=source.name,box=r['face']) for r in rows]
    pts = landmarks(root,folder,boxes)
    if pts.shape != (len(rows),28,3) or not np.isfinite(pts).all():
        raise ValueError('Invalid portrait points')
    for row, points in zip(rows, pts):
        row['points'] = points.round(4).tolist()


def features(shape, rows):
    """Only high-confidence eyes and lips, with a brush width tied to face scale."""
    alpha = np.zeros(shape,np.float32)
    for row in rows:
        if 'points' not in row:
            continue
        pts = np.array(row['points'],'f')
        l,t,r,b = row['face']
        span = min(r-l,b-t)
        for start,end,strength in [(11,17,1.),(17,23,1.),(24,28,.79)]:
            group = pts[start:end]
            group = group[group[:,2]>.37,:2]
            if len(group)<3 or np.ptp(group,axis=0).max()>.60*span:
                continue
            x,y = np.mean(group,axis=0)
            if not (l-span*.1<=x<=r+span*.1 and t-span*.1<=y<=b+span*.1):
                continue
            radius = max(2, round(.042*span))
            x1,y1 = np.maximum(0,group.min(0).astype(int)-3*radius)
            x2,y2 = group.max(0).astype(int)+3*radius+1
            view = alpha[y1:y2,x1:x2]
            if view.size==0:
                continue
            layer = np.zeros_like(view)
            hull = cv2.convexHull(np.rint(group-[x1,y1]).astype('int32'))
            cv2.fillConvexPoly(layer,hull,strength)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2)
            feather = cv2.GaussianBlur(cv2.dilate(layer,kernel),(0,0),max(1.,radius*.62))
            np.maximum(view,feather,out=view)
    return alpha


def describe(gray, rows):
    """Four original crops, independent of both proposed and corrected colours."""
    h,w = gray.shape
    def expand(rect, scale):
        x,y,u,v = rect
        dx,dy = round((u-x)*scale),round((v-y)*scale)
        return [max(0,x-dx),max(0,y-dy),min(w,u+dx),min(h,v+dy)]
    if not rows:
        return []
    crops = [semantic.crop(gray,box) for row in rows
             for box in (row['head'],row['face'],expand(row['face'],.40),expand(row['head'],.28))]
    return semantic.identity_features(crops).reshape((len(rows),4,-1))


def affinity(previous, current):
    if len(previous)+len(current)<2:
        return None
    samples = np.stack([*previous,*current]).astype('f')
    net = semantic.session('distance')
    return np.stack([net.run(None,{'input':samples[:,i].copy()})[0] for i in range(4)])


def compatible(a,b,distance):
    if a['id']==b['id'] or a['page']==b['page'] and a['frame'] and a['frame']==b['frame']:
        return False
    if a['page']==b['page'] and semantic.intersection(a['head'],b['head'])>.14*min(
            semantic.area(a['head']),semantic.area(b['head'])):
        return False
    if min(a['face_score'],b['face_score'])<.62 or min(a['head_score'],b['head_score'])<.56:
        return False
    if not np.isfinite(distance).all():
        return False
    return (np.median(distance)<.054 and np.count_nonzero(distance<.052)>=2 and distance.max()<.085)


def link(rows, distances, prior_count):
    """Conservative direct evidence only. Two confusable alternatives veto transfer."""
    if distances is None:
        return []
    result = []
    for i in range(prior_count,len(rows)):
        row = rows[i]
        options = []
        for j,other in enumerate(rows):
            if not compatible(row,other,distances[:,i,j]):
                continue
            if row.get('light') and other.get('light') and row['light']!=other['light']:
                continue
            if not (row.get('pigment') and other.get('pigment')):
                continue
            if abs(row['tone']-other['tone'])>61:
                continue
            rank = (j<prior_count,int(other['pixels']),other['id'])
            options.append((rank,j))
        if not options:
            continue
        _,j = max(options)
        if j>=prior_count and (rows[j]['pixels'],rows[j]['id'])<=(row['pixels'],row['id']):
            continue
        # A match cannot bridge two unrelated, independently visible people.
        if any(other!=j and not compatible(rows[other],rows[j],distances[:,other,j])
               for _,other in options):
            continue
        result.append((i,j))
    return result


def ensemble(rows, distances, split):
    """Unambiguous *different* returning faces can corroborate a change in pose.

    Never rely on reciprocal nearest neighbours alone. Require another person,
    a common known lighting regime and a margin over every distinct alternative
    on both sides. A silhouette without a pigment can still veto a link.
    """
    if distances is None or min(split,len(rows)-split)<2 or not np.isfinite(distances).all():
        return []
    d = np.median(distances,axis=0)

    def unique(i,targets):
        j = min(targets,key=lambda k:d[i,k])
        if any(other!=j and d[i,other]<d[i,j]+.04 and
               not compatible(rows[other],rows[j],distances[:,other,j]) for other in targets):
            return None
        return j

    old, new = range(split),range(split,len(rows))
    pairs = []
    for i in new:
        j = unique(i,old)
        if j is None or unique(j,new)!=i or d[i,j]>.1 or distances[:,i,j].max()>.12:
            continue
        a,b = rows[i],rows[j]
        if (a['page']==b['page'] or not a.get('light') or a['light']!=b.get('light') or
                not all(r.get('pigment') and r['pixels']>=500 and r['head_score']>=.72 and
                        r['face_score']>=.68 for r in (a,b)) or abs(a['tone']-b['tone'])>45):
            continue
        pairs.append((i,j))
    return [(i,j) for i,j in pairs if any(
        u!=i and v!=j and rows[i]['light']==rows[u]['light'] and
        min(d[i,u],d[j,v])>.135 and min(d[i,j],d[u,v])<.075 for u,v in pairs)]


def hair_transfer(here,anchor,distance,source,mode):
    """Subdue a strong cast while retaining neutral speculars and local texture."""
    own = np.asarray(here['pigment'],'f')
    other = np.asarray(anchor['pigment'],'f')
    delta = other-own
    delta -= np.dot(delta,np.array([.299,.587,.114],'f'))
    shift = float(np.linalg.norm(delta))
    if not 1<=shift<=100:
        return None
    if mode=='ensemble':
        if shift>38:
            return None
        return shift,delta,min(.77,20/shift)
    if shift<=58:
        return shift,delta,min(.89,32/shift)
    # A large correction is only justified if *all four* crops agree. Pull
    # back the excess colour along its own axis. Avoid adding its complement
    # on white strands, the eyes or nearby ornaments.
    if (here['page']==anchor['page'] or max(distance)>=.05 or
            min(here['pixels'],anchor['pixels'])<2000 or
            abs(here['tone']-anchor['tone'])>18 or max(here['scatter'],anchor['scatter'])>20 or
            np.linalg.norm(own)<2*np.linalg.norm(other) or min(here['tone'],anchor['tone'])<150):
        return None
    projection = np.clip(source@own/max(1,np.dot(own,own)),0,1.3)
    return shift,projection[:,None]*delta,min(.89,74/shift)


def hair_claims(gray, materials, rows):
    """Keep connected plaits and locks. Reject detached patches inside a face."""
    claims = np.zeros(gray.shape,np.int16)
    if not rows:
        return claims
    labels = (materials==3).astype('uint8')
    count,ids,areas,_ = cv2.connectedComponentsWithStats(labels,8)
    # A mouth or a pupil confused with hair must have support outside the
    # face as well. A connected fringe is still eligible.
    for row in rows:
        semantic.crop(labels,row['face'])[:] = 0
    outer = np.bincount(ids[labels>0],minlength=count)
    external = outer>=np.maximum(8,.10*areas[:,4])
    for i,row in enumerate(rows,1):
        l,t,r,b = row['head']
        dx,dy = round(.44*(r-l)),round(.51*(b-t))
        box = [max(0,l-dx),max(0,t-dy),min(gray.shape[1],r+dx),min(gray.shape[0],b+dy)]
        view = semantic.crop(ids,box)
        support = np.bincount(ids[t:b,l:r].ravel(),minlength=count)
        local = np.bincount(view.ravel(),minlength=count)
        keep = (support>=max(12,round(.0011*semantic.area(row['head'])))) & external
        keep &= (support>=.51*areas[:,4]) & (local>=.97*areas[:,4])
        keep[0] = False
        active = keep[view]
        dst = semantic.crop(claims,box)
        dst[active] = np.where(dst[active]==0,i,-1)
    claims[claims<0] = 0
    return claims


def stabilize(gray, rows, page, materials, lights, history, routes):
    """Match uncorrected pigments. Never propagate an already modified result."""
    mapped, tint, amount = lights
    claims = hair_claims(gray, materials, rows)
    recent = [(r,vec) for r,vec in history if r['page']!=page]
    previous = [r for r,_ in recent]
    vectors = describe(gray,rows)
    distances = affinity([v for _,v in recent],vectors)
    for i,row in enumerate(rows,1):
        mask = (claims==i)&(gray>=52)&(gray<248)&(amount>.2)&(mapped>35)
        light = routes.get(row['frame'])
        row.update(page=page,pixels=int(mask.sum()),light=light if light!='unknown' else None)
        if row['pixels'] < 85:
            continue
        mid = np.median(tint[mask],axis=0)
        scatter = np.median(np.linalg.norm(tint[mask]-mid,axis=1))
        if scatter>22:
            continue
        row.update(pigment=mid.tolist(),tone=float(np.median(gray[mask])),scatter=round(float(scatter),3))
    records = previous+rows
    changes = []
    output = tint.copy()
    strong = link(records,distances,len(previous))
    targets = {i for i,j in strong}
    pairs = [(i,j,'direct') for i,j in strong]
    pairs.extend((i,j,'ensemble') for i,j in ensemble(records,distances,len(previous)) if i not in targets)
    details = features(gray.shape,rows) if pairs else None
    for i,j,mode in pairs:
        here,anchor = records[i],records[j]
        mask = (claims==(i-len(previous)+1)) & (amount>.035)
        if not mask.any():
            continue
        transfer = hair_transfer(here,anchor,distances[:,i,j],tint[mask],mode)
        if transfer is None:
            continue
        shift,delta,strength = transfer
        shade = np.clip((mapped[mask]-26)/56,0,1)
        taper = cv2.GaussianBlur(mask.astype('f'),(0,0),2.1)[mask]
        weight = shade*taper*strength*(1-details[mask])
        output[mask] += weight[:,None]*delta
        changes.append(dict(target=here['id'],source=anchor['id'],method=mode,
                            source_page=anchor['page'],distance=distances[:,i,j].tolist(),
                            shift=round(shift,3),affected=int((weight>.2).sum())))
    # Keep only the previous page. The caller clears these between works and cuts.
    next_history = [({k:v for k,v in row.items() if k!='points'},vec.copy()) for row,vec in zip(rows,vectors)]
    return (mapped,output,amount),claims,changes,next_history
