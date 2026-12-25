"""Extend the panel detector with original-frame evidence and crop agreement."""
import cv2
import numpy as np

from continuity import order
from layout import detections, new_session
from semantic import area, intersection
from .runtime import fingerprint


VERSION = 'panel-structure-v1'


def lines(gray):
    width = gray.shape[1]
    edges = cv2.Canny(gray, 65, 155)
    segments = cv2.HoughLinesP(edges, 1, np.pi / 360, 55,
                               minLineLength=width // 4, maxLineGap=max(8, width // 55))
    if segments is None:
        return []
    return [tuple(map(int, row)) for row in segments.reshape(-1, 4)
            if abs(row[3] - row[1]) <= .09 * abs(row[2] - row[0])]


def overlap(candidate, reference):
    return intersection(candidate, reference) / max(1, area(candidate))


def framed(gray, votes, rows, boundaries):
    """Propose additional rectangular panels with drawn edge support."""
    h,w=gray.shape
    vertical=lines(np.ascontiguousarray(gray.T))
    for l,t,r,b in votes:
        rect=(l,t,r,b)
        if min(r-l,b-t)<.14*min(h,w) or (r-l)>3.6*(b-t):
            continue
        if any(max(overlap(rect,row['rect']),overlap(row['rect'],rect))>.31 for row in rows):
            continue
        if not any(min(r,max(x,u))-max(l,min(x,u))>.48*(r-l)
                   and min(abs(t-(y+v)/2),abs(b-(y+v)/2))<.07*h
                   for x,y,u,v in boundaries):
            continue
        walls=sum(any(abs(edge-(y+v)/2)<.033*w
                      and min(b,max(x,u))-max(t,min(x,u))>.42*(b-t)
                      for x,y,u,v in vertical) for edge in (l,r))
        if walls>=1:
            yield dict(rect=list(rect),method='framed-recovery',legacy=None)


def recover(gray, boxes=None, *, session=None):
    """Return original detector rectangles and separately sourced hypotheses."""
    h, w = gray.shape
    session = new_session() if session is None else session
    whole = list(detections(gray, session))
    original = list(boxes) if boxes is not None else [r for r, score, kind in whole
                                                     if kind == 0 and score >= .48]
    rows = [dict(rect=list(r), method='detector', legacy=i) for i, r in enumerate(original)]
    if not original:
        return [dict(rect=[0, 0, w, h], method='page-fallback', legacy=None)]
    boundaries = lines(gray)
    votes = [r for r, score, kind in whole if kind == 0 and .24 <= score < .48]
    # A thin band below already detected art. Require a second scale or a
    # sufficiently long drawn divider near its edge before offering it.
    bottom = max(r[3] for r in original)
    for rect in votes:
        l, t, r, b = rect
        if t < bottom - .035*h or (r-l) < .32*w or (r-l) < 3.6*(b-t):
            continue
        candidates = [s for s in boundaries if abs(min(s[1],s[3])-b) < .055*h
                      and abs(s[2]-s[0]) > .45*w and max(s[1],s[3]) > t]
        if not candidates or any(overlap(rect, item['rect']) > .22 for item in rows):
            continue
        # A low-score detection can cover only the detailed part of a strip.
        # Extend its left edge only to a strong continuous vertical contour.
        start=max(0,l-round(.18*w))
        end=max(start,l-round(.035*w))
        band=gray[t+round((b-t)*.12):b-round((b-t)*.31),start:end]
        if band.size:
            support=(np.abs(cv2.Sobel(band,cv2.CV_32F,1,0,ksize=3))>60).mean(0)
            if support.max()>.93:
                l=start+int(np.flatnonzero(support>=support.max()-.025)[0])
        rows.append(dict(rect=[l,t,r,b], method='thin-strip', legacy=None))
        break
    # A lower open panel can be underrepresented by individual crop boxes.
    # Independent views must agree on its row and the original must show a divider.
    if bottom < .78*h and len(original) >= 2:
        lower = min(h - 1, max(h // 3, bottom - h // 12))
        observations = [votes]
        for start in (h // 3, h // 2, lower):
            observations.append([(l, t+start, r, b+start)
                                 for (l,t,r,b), score, kind in detections(gray[start:], session)
                                 if kind == 0 and score >= .29 and t >= .035*h])
        for candidate in votes:
            l,t,r,b = candidate
            if t < bottom or b < .86*h or (r-l)<.50*w or (b-t)<.18*h:
                continue
            support = [item for view in observations[1:] for item in view
                       if abs(item[1]-t)<.075*h and abs(item[3]-b)<.08*h
                       and overlap(candidate,item)>.4]
            dividers = [seg for seg in boundaries if abs(min(seg[1],seg[3])-t)<.06*h
                        and abs(seg[2]-seg[0])>.65*w]
            if not support or not dividers:
                continue
            if any(overlap(candidate,item['rect'])>.23 for item in rows):
                continue
            start = min(min(s[1],s[3]) for s in dividers)
            left = min([l]+[item[0] for item in support])
            if left < .08*w:left=0
            right = max([r]+[item[2] for item in support])
            if right > .93*w:right=w
            end = max([b]+[item[3] for item in support])
            if end > .96*h:end=h
            rows.append(dict(rect=[left,start,right,end],method='open-lower-row',legacy=None))
            break
    rows.extend(framed(gray,votes,rows,boundaries))
    if len(original)==1 and len(rows)==1:
        l,t,r,b = original[0]
        # A bleed with a cropped detection is a page-level hypothesis. Keep
        # the detection as evidence rather than invent a second panel.
        has_divider = any(.15*h<min(y,v)<.9*h and abs(u-x)>.50*w
                          for x,y,u,v in boundaries)
        if t < .08*h and .42*h < b < .82*h and r-l > .70*w and not has_divider:
            surrounding = gray[b:min(b+h//7,h)]
            if surrounding.size and (surrounding<235).mean()>.40 and surrounding.std()>23:
                rows[0].update(rect=[0,0,w,h],method='open-page',detector_rect=list(original[0]))
    return [rows[i] for i in order([row['rect'] for row in rows])]


def identify(page_hash, rows):
    return [dict(row, id='p-'+fingerprint([page_hash,row['rect']])[:20], reading_order=i+1,
                 status='hypothesis') for i,row in enumerate(rows)]
