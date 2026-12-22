"""Pose is a tie-breaker for identity and reference choice, never a paint mask."""
import cv2
import numpy as np
from functools import lru_cache
import semantic as s

FLIP=[0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15]
BONES=[(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),
       (11,13),(13,15),(12,14),(14,16)]

@lru_cache(maxsize=1)
def model():
    return s.session('rtmpose_m_256x192')

def skeleton(gray,box):
    l,t,r,b=box
    scale=max((r-l)/192,(b-t)/256)*1.15
    x0=(l+r)/2-96*scale
    y0=(t+b)/2-128*scale
    mat=np.float32([[scale,0,x0],[0,scale,y0]])
    crop=cv2.warpAffine(gray,mat,(192,256),flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR,borderValue=128)
    x=(crop[:,:,None].astype('f')-np.float32([123.675,116.28,103.53]))/np.float32([58.395,57.12,57.375])
    def run(data):
        u,v=model().run(None,{'input':data.transpose(2,0,1)[None]})
        return np.stack((u[0].argmax(1)*.5,v[0].argmax(1)*.5,
                         np.minimum(u[0].max(1),v[0].max(1))),axis=1)
    first=run(x)
    second=run(x[:,::-1])[FLIP]
    second[:,0]=191-second[:,0]
    pts=(first+second)/2
    pts[:,2]=np.minimum(first[:,2],second[:,2])
    pts[np.linalg.norm((first-second)[:,:2],axis=1)>15,2]=0
    pts[:,:2]=pts[:,:2]*scale+[x0,y0]
    return pts

def geometry(pts,shape,threshold=.36):
    mat=np.zeros(shape,'uint8')
    for i,j in BONES:
        if min(pts[i,2],pts[j,2])<threshold:continue
        cv2.line(mat,tuple(pts[i,:2].astype(int)),tuple(pts[j,:2].astype(int)),1,2)
    return mat

def rotated(gray,box,angle):
    """Keep joints in page coordinates when the drawn person is sideways."""
    l,t,r,b=box
    raw=gray[t:b,l:r]
    h,w=raw.shape
    side=int(np.ceil(np.hypot(w,h)))+2
    transform=cv2.getRotationMatrix2D((w/2,h/2),angle,1)
    transform[:,2]+=[(side-w)/2,(side-h)/2]
    canvas=cv2.warpAffine(raw,transform,(side,side),borderValue=128)
    corners=np.float32([[[0,0],[w,0],[w,h],[0,h]]])
    turned=cv2.transform(corners,transform)[0]
    lo=np.floor(turned.min(0)).astype(int).clip(0,side)
    hi=np.ceil(turned.max(0)).astype(int).clip(0,side)
    points=skeleton(canvas,[*lo,*hi])
    points[:,:2]=cv2.transform(points[None,:,:2],cv2.invertAffineTransform(transform))[0]+[l,t]
    return points

def limb_reference(g,point,owner,valid):
    """Only sample already confirmed skin around a reproducible nearby limb."""
    l,t,r,b=owner
    scale=max(r-l,b-t)
    if min(r-l,b-t)<48:return None
    pts=skeleton(g,owner)
    choices=[]
    for i,j in [(5,7),(7,9),(6,8),(8,10),(11,13),(13,15),(12,14),(14,16)]:
        if min(pts[i,2],pts[j,2])<.43:continue
        start,end=pts[i,:2],pts[j,:2]
        if not all(l<=x<r and t<=y<b for x,y in (start,end)):continue
        delta=end-start
        if not .045*scale<np.linalg.norm(delta)<.52*scale:continue
        where=np.clip((point-start)@delta/(delta@delta),0,1)
        distance=np.linalg.norm(point-(start+where*delta))
        if distance<.095*scale:choices.append((distance,i,j))
    for _,i,j in sorted(choices):
        tube=np.zeros(g.shape,'uint8')
        cv2.line(tube,tuple(pts[i,:2].astype(int)),tuple(pts[j,:2].astype(int)),
                 1,max(9,int(.14*min(r-l,b-t))))
        use=(tube>0)&valid
        if use.sum()>=max(45,.07*tube.sum()):return use
    return None
