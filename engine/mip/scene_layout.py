"""Second opinion on page layout for the MOSS pass.

RF-DETR Medium by forkger, trained on Manga109-s. This model predicts
rectangles only. A body box is context, never a paint mask or an identity.
"""
import cv2
import numpy as np

import semantic
from continuity import order
from . import context_backends as back, portrait_context as pc
from .color_panels import iou
from .panel_structure import identify, overlap
from .runtime import fingerprint

VERSION = 'scene-layout-1'


def decode(gray, coords, logits):
    if (coords.shape!=(1,300,4) or logits.shape!=(1,300,5) or
            not np.isfinite(coords).all() or not np.isfinite(logits).all()):
        raise ValueError('Unexpected RF-DETR response')
    h,w = gray.shape
    scores = 1/(1+np.exp(-logits[0,:,1:4].clip(-40,40)))
    proposals = []
    for i,c in zip(*np.where(scores>.19)):
        x,y,a,b = coords[0,i]*[w,h,w,h]
        rect = np.clip([x-a/2,y-b/2,x+a/2,y+b/2],0,[w,h,w,h]).round().astype(int).tolist()
        if rect[2]-rect[0]<6 or rect[3]-rect[1]<6:
            continue
        proposals.append(dict(cls=('panel','text','body')[c],rect=rect,score=float(scores[i,c])))
    return proposals


def propose(root, gray, cache):
    path = back.weights(root,('layout',),cache,pack='portraits')['layout']
    return predict(pc.detector(path), gray)


def predict(session, gray):
    """Share verified weights between views, without sharing detections."""
    x = cv2.resize(gray,(576,576),interpolation=cv2.INTER_AREA).astype('f')[:,:,None]/255.
    x = (x-[.485,.456,.406])/[.229,.224,.225]
    coords,scores = session.run(['dets','labels'],{'input':x.transpose(2,0,1)[None].astype('f')})
    return decode(gray,coords,scores)


def unique(observations, kind, threshold):
    chosen = []
    for row in sorted(observations,key=lambda r:-r['score']):
        if row['cls']!=kind or row['score']<threshold:
            continue
        if not any(iou(row['rect'],other['rect'])>.78 for other in chosen):
            chosen.append(row)
    return chosen


def reconcile(gray, page, originals, observations):
    """Distinguish a bleed, an inset and a character floating above frames."""
    h,w = gray.shape
    bodies = unique(observations,'body',.5)
    texts = unique(observations,'text',.5)
    new = unique(observations,'panel',.50)
    # A full-page figure can be predicted as a tall borderless panel. Look
    # for the same body cutting across several other, independently seen rows.
    overlays, proposals = [],[]
    for item in new:
        rect = item['rect']
        shared = [p for p in new if p is not item and overlap(p['rect'],rect)>.045]
        if (rect[3]-rect[1]>.73*h and rect[2]-rect[0]<.68*w and len(shared)>=2 and
                any(iou(rect,b['rect'])>.75 for b in bodies)):
            overlays.append(item)
        else:
            proposals.append(item)
    whole = [p for p in proposals if semantic.area(p['rect'])>.89*gray.size and p['score']>.87]
    used = []
    additions = []
    # Keep the existing layout on uncertain column splits and on blank pages.
    if any(p['score']>=.76 for p in proposals):
        for row in proposals:
            rect = row['rect']
            score,source = max(((iou(rect,p['rect']),p['id']) for p in originals),default=(0.,None))
            if score<.5 and row['score']<.62 and not whole:
                continue
            agreed = source if score>=.5 and source not in used else None
            if agreed:
                used.append(agreed)
            additions.append(dict(rect=rect,method='rf-detr',score=round(row['score'],5),
                                support=round(score,4),parent=agreed))
    if additions:
        for old in originals:
            rect = old['rect']
            if (old['id'] in used or semantic.area(rect)>.89*gray.size or
                    any(max(overlap(rect,p['rect']),overlap(p['rect'],rect))>.42
                        for p in additions+overlays)):
                continue
            additions.append(dict(rect=rect,method='context-retained',parent=old['id']))
        rows = [additions[i] for i in order([v['rect'] for v in additions])]
        panels = identify(page,rows)
    else:
        panels = [dict(p,parent=p['id']) for p in originals]
    for b in bodies:
        b['id'] = 'body-'+fingerprint([page,b['rect']])[:18]
        b['status'] = 'hypothesis'
        b['overlay'] = any(iou(b['rect'],r['rect'])>.75 for r in overlays)
    return dict(panels=panels,bodies=bodies,texts=texts,overlays=overlays,
                version=VERSION,status='hypothesis',source=page)


def associate(layout, rows):
    """Only direct links. Multiple heads or competing bodies stay unresolved."""
    bodies = layout['bodies']
    frames = layout['panels']
    for b in bodies:
        b['faces'] = [r['id'] for r in rows if overlap(r['face'],b['rect'])>.75]
    for r in rows:
        possible = [b for b in bodies if r['id'] in b['faces']]
        body = possible[0] if len(possible)==1 and len(possible[0]['faces'])==1 else None
        r['body'] = body['id'] if body else None
        r['overlay'] = bool(body and body['overlay'])
        hits = [p for p in frames if overlap(r['face'],p['rect'])>.74]
        if len(hits)>1:
            # Nested panels are valid, but an arbitrary rectangular overlap
            # is insufficient for assigning an ambiguous portrait.
            small = min(hits,key=lambda p:semantic.area(p['rect']))
            if all(p is small or (overlap(small['rect'],p['rect'])>.97 and
                  semantic.area(small['rect'])<.55*semantic.area(p['rect'])) for p in hits):
                hits = [small]
        r['frame'] = hits[0]['id'] if len(hits)==1 and not r['overlay'] else None


def inspect(root,gray,panels,rows,page,cache):
    layout = reconcile(gray,page,panels,propose(root,gray,cache))
    associate(layout,rows)
    return layout
