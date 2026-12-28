"""Veto projection of an upper garment onto a distinct lower region. Never infer undressing."""
from pathlib import Path
import cv2
import numpy as np
from . import cloth_memory as cm,press_hand_pose as pose
from .wardrobe import check
from .runtime import digest

VERSION='moss-upper-extent-1'
views=pose.fp


def load(root):
    import onnxruntime as rt
    path=(Path(root)/'models/pose/rtmw-x.onnx').resolve()
    check(digest(path)==pose.DIGEST)
    opt=rt.SessionOptions()
    opt.execution_mode=rt.ExecutionMode.ORT_SEQUENTIAL
    opt.intra_op_num_threads=2
    opt.inter_op_num_threads=1
    opt.log_severity_level=3
    opt.enable_cpu_mem_arena=False
    opt.enable_mem_pattern=False
    opt.graph_optimization_level=rt.GraphOptimizationLevel.ORT_ENABLE_BASIC
    net=rt.InferenceSession(str(path),sess_options=opt,providers=['CPUExecutionProvider'])
    check(net.get_providers()==['CPUExecutionProvider'])
    return net


def estimate(net,gray,rect,stop=lambda:False):
    check(0<=rect[0]<rect[2]<=gray.shape[1] and 0<=rect[1]<rect[3]<=gray.shape[0])
    result=[]
    for pad in views.PADS:
        for flip in (False,True):
            if stop():
                raise InterruptedError('Pose study stopped')
            data,step,origin=views._input(gray,rect,pad,flip)
            u,v=net.run(None,{net.get_inputs()[0].name:data})
            joints=views._decode(u,v,step,origin,flip)
            if flip:
                joints=joints[[0]+[k+1 if k%2 else k-1 for k in range(1,17)]]
            result.append(joints[:17])
    return np.stack(result)


def axis(rect,observations):
    """Estimate a body-relative direction only when upper and lower landmarks agree."""
    check(observations.shape==(2*len(views.PADS),17,3) and np.isfinite(observations).all())
    mid=np.median(observations,axis=0)
    top=mid[5:7,:2].mean(0)
    bottom=mid[11:13,:2].mean(0)
    v=bottom-top
    span=float(np.linalg.norm(v))
    x,y,r,b=rect
    if not max(72,.24*max(r-x,b-y))<span<.88*max(r-x,b-y):
        return
    gap=np.linalg.norm(observations[:,:,:2]-mid[None,:,:2],axis=2)
    stable=((gap<.13*span)&(observations[:,:,2]>1.90)).sum(0)>=4
    inside=((mid[:,0]>x-.025*span)&(mid[:,0]<r+.025*span)&
            (mid[:,1]>y-.025*span)&(mid[:,1]<b+.025*span))
    if not all(stable[[5,6,11,12]]) or not inside[11:13].all():
        return
    direction=v/span
    for j in (5,11):
        across=mid[j,:2]-mid[j+1,:2]
        width=float(np.linalg.norm(across))
        if not .13*span<width<1.37*span or abs(float(across@direction))>.54*width:
            return
    knee=(mid[13:15,:2]-mid[11:13,:2])@direction
    legs=(stable&inside)[13:15]&(knee>.24*span)&(knee<1.5*span)
    return dict(start=top.tolist(),v=v.tolist(),length=span,legs=int(legs.sum()),
                shoulders=mid[5:7,:2].tolist(),hips=mid[11:13,:2].tolist())


def restrict(gray,allowed,axis_info):
    """Only subtract from the proposed colour mask. Never assign a lower-body material.

    With visible knees protect the lower body beyond the hips. In a crop
    require a closed pair of regions on opposing sides under a torso panel.
    A cropped portrait, a long unbroken coat or weak hips cannot trigger this.
    """
    check(allowed.shape==gray.shape and allowed.dtype==bool and gray.dtype==np.uint8)
    empty=np.zeros_like(allowed)
    if not axis_info or allowed.sum()<1050:
        return empty,dict(reason='insufficient')
    start=np.float32(axis_info['start'])
    v=np.float32(axis_info['v'])
    length=axis_info['length']
    check(length>=72 and abs(float(np.linalg.norm(v))-length)<.01)
    yy,xx=np.where(allowed)
    dy,dx=yy-start[1],xx-start[0]
    t=(dx*v[0]+dy*v[1])/length**2
    z=(dy*v[0]-dx*v[1])/length**2
    body=(t>.02)&(t<.65)&(np.abs(z)<.8)
    if body.sum()<max(600,.05*length**2) or (t>.83).sum()<800:
        return empty,dict(reason='no torso support')
    ids,stats=cm.zones(cm.screen_structure(gray))
    parts=ids[yy,xx]
    hits=np.bincount(parts,minlength=len(stats))
    lower=[]
    split=[]
    trunks=[]
    knees=axis_info['legs']>=1
    for i in np.flatnonzero(hits>=max(180,.003*length**2)):
        if not i or hits[i]<stats[i,4]*.21:
            continue
        take=parts==i
        lo,centre,hi=np.percentile(t[take],[10,50,90])
        side=float(np.median(z[take]))
        if lo<.5 and hi>.69 and hits[i]>.085*length**2:
            trunks.append(int(i))
        if lo>.995 and centre>1.085 and abs(side)<.73:
            lower.append(int(i))
        if .755<lo<.99 and .87<centre<1.17 and hi>.97 and .095<abs(side)<.48:
            split.append((int(i),centre,side))
    pair=[]
    if trunks:
        for a,ac,az in split:
            for b,bc,bz in split:
                if a<b and az*bz<0 and abs(ac-bc)<.095 and abs(az+bz)<.21 and (
                        .28<hits[a]/hits[b]<3.57):
                    pair.extend([a,b])
    # Never slice through continuous material at an arbitrary image height.
    remove=np.isin(parts,pair)
    if pair:
        # A fly or a small fold between adjoining trouser panels has its own
        # ink boundary. Do not retain it as an isolated patch of shirt.
        l,r=np.percentile(z[remove],[5,95])
        first=float(np.percentile(t[remove],9))
        for i in np.flatnonzero(hits>=16):
            if not i or i in pair or i in trunks:
                continue
            piece=parts==i
            if (np.mean((z[piece]>=l)&(z[piece]<=r)&(t[piece]>=first))>.8 and
                    np.median(t[piece])>.89):
                remove|=piece
    if knees and lower:
        remove|=np.isin(parts,lower)
        remove|=(t>1.085)&(np.abs(z)<.76)&~np.isin(parts,trunks)
    if remove.sum()<640 or remove.mean()>.72:
        return empty,dict(reason='no separate lower region')
    veto=np.zeros_like(allowed)
    veto[yy[remove],xx[remove]]=True
    check(not (veto&~allowed).any())
    return veto,dict(legs=axis_info['legs'],removed=int(remove.sum()),paired=sorted(set(pair)),
                     lower=lower if knees else [],trunks=trunks)


def filter_hints(gray,hint,labels,veto):
    """Restore the neutral scan on rejected inputs only, before MOSS generates anything."""
    check(hint.shape==gray.shape+(3,) and labels.shape==gray.shape==veto.shape and
          veto.dtype==bool and gray.dtype==hint.dtype==labels.dtype==np.uint8 and
          not (veto&(labels!=3)).any())
    output=hint.copy()
    new=labels.copy()
    output[veto]=gray[veto,None]
    new[veto]=0
    return output,new


def lining(gray,visible,basis,swatches):
    """Distinguish a light inner layer only between two independently darker jacket fronts."""
    empty=np.zeros_like(visible)
    needed=('cloth','lining')
    if not basis or any(k not in swatches for k in needed):
        return empty
    dark,light=[np.float32(swatches[k]['ab']) for k in needed]
    check(visible.dtype==bool and gray.shape==visible.shape and
          dark.shape==light.shape==(2,) and np.isfinite([dark,light]).all())
    if not (np.linalg.norm(light)<7 and 5<np.linalg.norm(dark)<30 and np.linalg.norm(dark-light)>7):
        return empty
    start=np.float32(basis['start'])
    v=np.float32(basis['v'])
    length=basis['length']
    yy,xx=np.where(visible)
    if len(yy)<.22*length**2:
        return empty
    dy,dx=yy-start[1],xx-start[0]
    t=(dx*v[0]+dy*v[1])/length**2
    z=(dy*v[0]-dx*v[1])/length**2
    tone=gray[yy,xx]
    bands=(t*8).astype(int)
    # Opposing jacket fronts must appear at the height of the proposed lighter cell.
    votes=np.zeros(t.shape,bool)
    for k in range(8):
        strip=(bands==k)&(t>=0)
        left=strip&(z<-.17)&(z>-.55)
        right=strip&(z>.17)&(z<.55)
        if min(left.sum(),right.sum())<max(100,.003*length**2):
            continue
        baseline=max(np.median(tone[left]),np.median(tone[right]))
        votes|=strip&(tone>=max(133,baseline+30))&(np.abs(z)<.18)
    if votes.sum()<.014*length**2:
        return empty
    cells,stats=cm.zones(cm.screen_structure(gray))
    parts=cells[yy,xx]
    size=np.bincount(parts,minlength=len(stats))
    support=np.bincount(parts[votes],minlength=len(stats))
    likely=(support>=.22*size)&(size>=.004*length**2)&(size>=.37*stats[:,4])
    likely[0]=False
    chosen=[]
    for i in np.flatnonzero(likely):
        active=parts==i
        if (np.mean(np.abs(z[active])<.185)>.80 and abs(np.median(z[active]))<=.105
                and np.median(tone[active])>=139 and np.percentile(t[active],95)<1.07):
            chosen.append(i)
    accepted=np.isin(parts,chosen)
    if accepted.sum()<.04*length**2 or accepted.mean()>.46:
        return empty
    out=empty.copy()
    out[yy[accepted],xx[accepted]]=True
    return out
