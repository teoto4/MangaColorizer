"""Additional face fragments on tilted or extreme close-up panels.

All reported boxes are on the untouched scan. Even a reliable partial view
is never, by itself, an identity match or a colour reference.
"""
import numpy as np

import semantic
from . import color_panels, context_backends as back, portrait_context as pc, understanding
from .runtime import fingerprint

VERSION = 'portrait-orientation-1'


def inverse(box, turn, width, height):
    """Undo np.rot90 on half-open pixel boxes, including non-square inputs."""
    x,y,r,b = box
    if turn not in (0,1,2,3):
        raise ValueError('Ожидается поворот на целое число четвертей')
    return ([x,y,r,b], [width-b,x,width-y,r], [width-r,height-b,width-x,height-y],
            [y,height-r,b,height-x])[turn]


def overlaps(a,b,threshold=.30):
    return semantic.intersection(a,b)>threshold*min(semantic.area(a),semantic.area(b))


def consolidate(proposals,originals,panels,page):
    """Collapse all scales and rotations of a fragment before assessing support."""
    groups = []
    for row in sorted(proposals,key=lambda a:-(a['face_score']+.4*a['head_score'])):
        if any(overlaps(row['face'],prev['face']) for prev in originals):
            continue
        matching = [g for g in groups if overlaps(g[0]['face'],row['face'],.47)]
        if len(matching)==1:
            matching[0].append(row)
        elif not matching:
            groups.append([row])
    accepted = []
    for group in groups:
        views = len({(r['turn'],r['side']) for r in group})
        strong = [v for v in group if v['face_score']>=.65 and v['head_score']>=.34]
        corroborated = [v for v in group if views>=2 and v['face_score']>=.50 and v['head_score']>=.53]
        if not (strong or corroborated):
            continue
        def quality(v):
            # In a tilted pose a head below the jaw is less plausible.
            return v['face_score']+.42*v['head_score']+.52*np.clip(v['vertical']-.48,-.17,.18)
        best = max(strong+corroborated,key=quality)
        face = best['face']
        panel = understanding.panel_index(face,panels)
        if any(overlaps(face,r['face']) for r in accepted):
            continue
        accepted.append(dict(id='partial-'+fingerprint([page,face])[:16],
                             page=page,face=face,head=best['head'],turn=best['turn'],
                             face_score=best['face_score'],head_score=best['head_score'],
                             frame=panels[panel]['id'] if panel is not None else None,
                             votes=views,version=VERSION,status='hypothesis',transfer=False))
    return accepted[:max(0,24-len(originals))]


def head_only(proposals, originals, panels, page):
    """Deduplicate unpaired heads, including back views. No invented faces."""
    groups = []
    for row in sorted(proposals,key=lambda item:-item['score']):
        if any(overlaps(row['rect'],o['head']) for o in originals):
            continue
        matching = [g for g in groups if color_panels.iou(g[0]['rect'],row['rect'])>.49]
        if len(matching)==1:
            matching[0].append(row)
        elif not matching:
            groups.append([row])
    accepted = []
    for group in groups:
        count = len(set((p['side'],p['turn']) for p in group))
        strong = len(set((p['side'],p['turn']) for p in group if p['score']>.45))
        if count<4 or strong<3 or group[0]['score']<.60:
            continue
        box = np.rint(np.median([p['rect'] for p in group],axis=0)).astype(int).tolist()
        if any(overlaps(box,r['head']) for r in accepted):
            continue
        panel = understanding.panel_index(box,panels)
        accepted.append(dict(id='head-'+fingerprint([page,box])[:16],page=page,head=box,
                             head_score=group[0]['score'],turn=group[0]['turn'],votes=count,strong=strong,
                             frame=panels[panel]['id'] if panel is not None else None,
                             version=VERSION,status='hypothesis',transfer=False))
    return accepted[:max(0,24-len(originals))]


def survey(root,gray,panels,page,cache,rows,*,stop=lambda:False):
    if len(rows)>=24:
        return [],[]
    checks = back.weights(root,('face','head'),cache,pack='portraits')
    face,head = pc.detector(checks['face']),pc.detector(checks['head'])
    h,w = gray.shape
    proposals,unpaired = [],[]
    # Reuse each orientation for both detectors. A back view can lack a face.
    for turn in (0,1,2,3):
        view = np.rot90(gray,turn).copy()
        for side in (736,1056):
            if stop():
                raise InterruptedError('Поиск лиц остановлен')
            heads = list(pc.detect(head,view,.22,side))
            unpaired.extend(dict(rect=inverse(box,turn,w,h),side=side,turn=turn,score=p)
                            for box,p in heads)
            if not heads or (turn==0 and side==1056):
                continue
            faces = list(pc.detect(face,view,.24,side))
            for row in pc.pair(faces,[(box,p) for box,p in heads if p>.26],[],page):
                _,a,_,b = row['face']
                _,t,_,y = row['head']
                row.update(vertical=(.5*(a+b)-t)/max(y-t,1),side=side,turn=turn)
                for key in ('face','head'):
                    row[key] = inverse(row[key],turn,w,h)
                proposals.append(row)
    extra = consolidate(proposals,rows,panels,page)
    return extra,head_only(unpaired,list(rows)+extra,panels,page)


def fragments(root,gray,panels,page,cache,rows,*,stop=lambda:False):
    return survey(root,gray,panels,page,cache,rows,stop=stop)[0]
