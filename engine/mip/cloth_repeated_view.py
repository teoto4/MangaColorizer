"""Recover a missing page rectangle only for an already plausible repeated portrait."""
import numpy as np
from . import panel_structure as ps,cloth_scene as scene
from .wardrobe import check
import layout

VERSION='moss-repeated-layout-1'


def related(a,b):
    """Check both directions so an entire page cannot corroborate a smaller panel."""
    return min(ps.overlap(a,b),ps.overlap(b,a))>.70


def observed(gray,model,box):
    """A missing rectangle needs agreement after reflection and a local change of scale."""
    h,w=gray.shape
    x,y,r,b=box
    flipped=[([w-v,t,w-l,u],s) for (l,t,v,u),s,k in
             layout.detections(np.ascontiguousarray(gray[:,::-1]),model) if k==0 and s>=.18]
    match=[(a,s) for a,s in flipped if related(box,a)]
    if not match:
        return
    other,score=max(match,key=lambda p:p[1])
    extent=b-y
    # The scan and render never change resolution. Only layout evidence is cropped.
    for margin in (.20,.28):
        t=max(0,y-round(margin*extent))
        u=min(h,b+round(margin*extent))
        if u-t>.88*h or u-t<.18*h:
            continue
        proposals=[([l,top+t,v,bottom+t],conf)for (l,top,v,bottom),conf,kind in
                   layout.detections(gray[t:u],model) if kind==0 and conf>=.25]
        strong=[(a,p)for a,p in proposals if related(box,a) and related(other,a)]
        if strong:
            rect,value=max(strong,key=lambda q:q[1])
            return dict(reflection=other,reflected_score=round(score,5),strip=[t,u],
                        detection=rect,score=round(value,5))


def windows(gray,heads,wanted,model):
    """Use additional rectangles only if the page shows actual horizontal and vertical rules."""
    check(gray.ndim==2 and gray.dtype==np.uint8 and set(wanted)<=set(heads))
    rows=[r for r in ps.recover(gray,session=model) if r['method']!='page-fallback']
    if not rows:
        return {}
    boxes=[r['rect'] for r in rows]
    linked=scene.local_frames(heads,boxes,gray.shape)
    missing=set(wanted)-{d['index'] for d in linked.values()}
    if missing:
        unknown=[heads[j]['head'] for j in sorted(missing)]
        weak=[rect for rect,s,k in layout.detections(gray,model)
              if k==0 and .045<=s<.24 and any(ps.overlap(h,rect)>.78 for h in unknown)]
        boundaries=ps.lines(gray)
        for rect in ps.framed(gray,weak,rows,boundaries):
            proof=observed(gray,model,rect['rect'])
            if proof:
                rows.append(dict(rect=rect['rect'],method=VERSION,proof=proof))
        boxes=[r['rect'] for r in rows]
        linked=scene.local_frames(heads,boxes,gray.shape)
    result={}
    for item in linked.values():
        idx=item['index']
        # A local duplicate is ambiguous if its apparent owner has another head in the panel.
        if idx in wanted and all(other is item or scene.independent(item,other) for other in linked.values()):
            q=rows[boxes.index(item['box'])]
            result[idx]=dict(item,source=q)
    return result
