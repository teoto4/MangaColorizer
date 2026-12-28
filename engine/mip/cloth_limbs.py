"""Veto unsafe textile hints on the far side of a cuff without forcing bare arms."""
from pathlib import Path
import numpy as np
from .wardrobe import check
from . import press_hand_pose as pose

VERSION='moss-cloth-limb-1'


def paths(views):
    for subject,side in sorted({v.key for v in views}):
        rows=[v for v in views if v.key==(subject,side)]
        box=rows[0].person
        if len(set((v.pad,v.flip) for v in rows))<4:
            continue
        coords=np.array([v.joints[:3] for v in rows])
        shoulder,elbow,wrist=np.median(coords,axis=0)
        length=float(np.linalg.norm(wrist[:2]-elbow[:2]))
        if min(elbow[2],wrist[2])<2.1 or length<.1*pose.extent(box):
            continue
        if max(np.linalg.norm(elbow[:2]-shoulder[:2]),length)>.65*pose.extent(box):
            continue
        good=np.max(np.linalg.norm(coords[:,1:3,:2]-np.array([elbow[:2],wrist[:2]]),axis=-1),axis=1)
        if np.count_nonzero(good<=max(6,.16*length))<4:
            continue
        yield subject,side,shoulder[:2],elbow[:2],wrist[:2]


def arms(root,gray,meta,decisions,stop=lambda:False):
    candidates=[who for who,state in decisions.items()
                if state['mode']=='cloth' and 'garment_proposal' in state]
    if not candidates:
        return []
    boxes=[tuple(meta['figures'][who-1]['rect']) for who in candidates]
    views=pose.infer(Path(root)/'models/pose/rtmw-x.onnx',gray,boxes,stop)
    return [dict(person=candidates[n],side=side,path=np.stack([a,b,c]).round(2).tolist())
            for n,side,a,b,c in paths(views)]


def protect(ids,stats,owner,paths):
    """Suppress hints on isolated distal regions. Never assign skin, alter colour or cross owners."""
    check(ids.shape==owner.shape and ids.ndim==2)
    protected=np.zeros_like(ids,dtype=bool)
    height,width=ids.shape
    for path in paths:
        shoulder,elbow,wrist=np.asarray(path['path'])
        length=np.linalg.norm(elbow-wrist)
        if length<30:
            continue
        who=path['person']
        def along(a,b):
            x,y=np.rint(np.linspace(a,b,24)[3:21]).astype('int32').T
            valid=(x>=0)&(x<width)&(y>=0)&(y<height)
            x,y=x[valid],y[valid]
            return ids[y,x][owner[y,x]==who]
        upper=along(shoulder,elbow)
        fore=along(elbow,wrist)
        if len(fore)<10:
            continue
        for idx in np.unique(fore):
            if not idx or np.sum(fore==idx)<7 or np.sum(upper==idx)>4:
                continue
            l,t,w,h,area=stats[idx]
            if area>.70*length**2 or max(w,h)>1.65*length:
                continue
            # A conflicting limb estimate should only remove evidence.
            roi=np.s_[t:t+h,l:l+w]
            protected[roi]|=(ids[roi]==idx)&(owner[roi]==who)
    return protected
