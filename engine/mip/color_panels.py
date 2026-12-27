"""Additional independent views of the original for the optional colour engine."""
from collections import defaultdict

import cv2
import numpy as np

from continuity import order
from layout import detections, new_session
from semantic import area, intersection
from .panel_structure import recover, identify, overlap


def iou(a, b):
    shared = intersection(a, b)
    return shared / max(1, area(a) + area(b) - shared)


def extra_views(gray, session):
    """Keep reading coordinates in the original image, including a mirrored probe."""
    h, w = gray.shape
    short = max(1, round(h*2/3))
    for name, view in [('mirror', np.ascontiguousarray(gray[:, ::-1])),
                       ('wide', cv2.resize(gray, (w, short), interpolation=cv2.INTER_AREA))]:
        for (x,y,r,b), score, cls in detections(view, session):
            if cls or score < .18:
                continue
            rect = [w-r,y,w-x,b] if name=='mirror' else [x,round(y*h/short),r,round(b*h/short)]
            if min(rect[2]-rect[0],rect[3]-rect[1]) >= .07*min(w,h):
                yield name, rect, score


def wall(gray, rect):
    """At least one long side of a proposed panel must have a drawn edge."""
    x,y,r,b = rect
    h,w = gray.shape
    for image, l,t,u,v in [(gray,x,y,r,b),(gray.T,y,x,b,r)]:
        pad = max(4, round(.018*image.shape[1]))
        for side in (l,u):
            strip = image[t:v,max(0,side-pad):side+pad]
            if min(strip.shape)<3:
                continue
            if (np.abs(cv2.Sobel(strip,cv2.CV_32F,1,0))>65).mean(0).max()>.54:
                return True
    return False


def reconcile(gray, rows, observations):
    # A large duplicate around smaller boxes makes both ownership and crop selection ambiguous.
    selected = []
    for row in sorted(rows,key=lambda a:area(a['rect'])):
        box = row['rect']
        covers = [old for old in selected if overlap(old['rect'],box)>.76]
        if any(iou(box,o['rect'])>.68 for o in covers) or len(covers)>=2:
            continue
        selected.append(row)
    views = defaultdict(list)
    for name,rect,score in observations:
        views[name].append((rect,score))
    candidates = []
    for a,sa in views['mirror']:
        for b,sb in views['wide']:
            f = iou(a,b)
            if f<.67 or min(sa,sb)<.19 or max(sa,sb)<.25:
                continue
            rect = np.rint(np.mean([a,b],axis=0)).astype(int).tolist()
            if not .024*gray.size<area(rect)<.48*gray.size or not wall(gray,rect):
                continue
            candidates.append((f*min(sa,sb),dict(rect=rect,method='view-consensus',legacy=None,
                iou=round(f,3),votes=[round(sa,3),round(sb,3)])))
    # Sometimes a single coarse box covers *two* vertically framed columns.
    # Require two probes for the smaller side and a separate, parallel wall
    # on the second side. Never split solely because two crops overlap.
    for row in list(selected):
        box=row['rect']
        if area(box)<.26*gray.size:
            continue
        pair=None
        for _,side in candidates:
            a=side['rect']
            if overlap(a,box)<.68 or not .28<area(a)/area(box)<.68:
                continue
            for other,score in views['wide']:
                if score<.40 or overlap(other,box)<.82 or area(other)<.30*area(box):
                    continue
                l,r=sorted([a,other],key=lambda b:b[0])
                if abs(l[1]-r[1])>.04*gray.shape[0] or abs(l[2]-r[0])>.035*gray.shape[1]:
                    continue
                if not wall(gray,other) or not .83<(area(a)+area(other))/area(box)<1.25:
                    continue
                if any(overlap(s['rect'],v)>.55 for s in selected if s is not row for v in (a,other)):
                    continue
                pair=[side,dict(rect=other,method='column-split',legacy=None,votes=[round(score,3)])]
                break
            if pair:
                selected.remove(row)
                selected.extend(pair)
                break
    for _,candidate in sorted(candidates,key=lambda x:-x[0]):
        box = candidate['rect']
        if any(max(overlap(box,s['rect']),overlap(s['rect'],box))>.25 for s in selected):
            continue
        selected.append(candidate)
    return [selected[k] for k in order([p['rect'] for p in selected])]


def plan(gray, job, *, session=None):
    session = new_session() if session is None else session
    rows = recover(gray,job['boxes'][0],session=session)
    if rows and rows[0]['method'] not in ('open-page','page-fallback'):
        rows = reconcile(gray,rows,extra_views(gray,session))
    return identify(job['source_hash'],rows)
