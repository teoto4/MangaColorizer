"""Check the model output before compositing. Never warp the source page."""
import numpy as np
import cv2

def gradients(img):
    u=cv2.GaussianBlur(img,(5,5),.95)
    v=np.stack([cv2.Sobel(u,cv2.CV_32F,1,0),cv2.Sobel(u,cv2.CV_32F,0,1)],axis=2)
    return v/np.maximum(np.linalg.norm(v,axis=2,keepdims=True),130.)

def match_score(g,rgb):
    # Correlation of signed gradients isolates stroke geometry from color and light.
    h,w=g.shape
    scale=min(1.,960/max(h,w))
    size=(max(1,round(w*scale)),max(1,round(h*scale)))
    a=gradients(cv2.resize(g,size,interpolation=cv2.INTER_AREA))
    c=gradients(cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),size,interpolation=cv2.INTER_AREA))
    return round(float(2*(a*c).sum()/max(1,(a*a).sum()+(c*c).sum())),5)

def register(g,rgb,local=True):
    h,w=rgb.shape[:2]
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    guide=cv2.resize(g,(w,h),interpolation=cv2.INTER_AREA)
    model=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    def contrast(x):
        return cv2.addWeighted(x,1.8,cv2.GaussianBlur(x,(0,0),6),-.8,0)
    flow=model.calc(contrast(guide),contrast(gray),None)
    flow=cv2.GaussianBlur(flow,(0,0),3).clip(-32,32)
    y,x=np.indices((h,w),dtype='f')
    def warp(offset):
        return cv2.remap(rgb,x+offset[:,:,0],y+offset[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    candidate=warp(flow)
    if not local:
        return candidate
    # Flow on empty sky or halftones can be arbitrary. Move color only where
    # nearby strokes match better, fading out displacements over 8 pixels.
    ref=gradients(guide)
    def error(img):
        return cv2.boxFilter(np.sum((ref-gradients(img))**2,axis=2),-1,(47,47))
    before=error(gray)
    after=error(cv2.cvtColor(candidate,cv2.COLOR_RGB2GRAY))
    gain=(before-after)/(before+after+.007)
    weight=cv2.GaussianBlur(np.clip(gain*12,0,1),(0,0),6)
    weight*=np.clip((16-np.linalg.norm(flow,axis=2))/8,0,1)
    return warp(flow*cv2.GaussianBlur(weight,(0,0),3)[:,:,None])

def align(g,rgb):
    h,w=rgb.shape[:2]
    guide=cv2.resize(g,(w,h),interpolation=cv2.INTER_AREA)
    before=match_score(g,rgb)
    meta=dict(raw=before,selected=before,aligned=False)
    if min(w,h)<96 or before>.91:
        return rgb,meta
    meta['method']='local' if before>=.60 else 'wide'
    warped=register(g,rgb,local=before>=.60)
    after=match_score(g,warped)
    meta['candidate']=after
    losses=[]
    # Veto large local regressions, even if gutters elsewhere improve the score.
    for ys in np.array_split(np.arange(h),4):
        for xs in np.array_split(np.arange(w),3):
            s=np.s_[ys[0]:ys[-1]+1,xs[0]:xs[-1]+1]
            if guide[s].std()>15:
                losses.append(match_score(guide[s],rgb[s])-match_score(guide[s],warped[s]))
    meta['worst_loss']=max(losses,default=0.)
    if after>=before+.012 and after>.48 and meta['worst_loss']<.06:
        meta.update(selected=after,aligned=True)
        return warped,meta
    return rgb,meta

def protect_text(g,boxes):
    mask=g<=32
    # Only follow white components mostly inside a detected text area.
    # Do not erase every pixel inside the detector rectangle.
    _,labels,stats,_=cv2.connectedComponentsWithStats((g>=246).astype('uint8'),8)
    for l,t,r,b in boxes[1]:
        area=(b-t)*(r-l)
        if area>.12*g.size:continue
        region=g[t:b,l:r]
        ids,counts=np.unique(labels[t:b,l:r],return_counts=True)
        for k,count in zip(ids,counts):
            if k and count>.33*area and stats[k,4]<min(g.size*.1,5*count):
                x,y,w,h,_=stats[k]
                mask[y:y+h,x:x+w]|=labels[y:y+h,x:x+w]==k
        # Antialiasing and white outlines immediately surrounding black letters.
        edges=cv2.dilate((region<64).astype('uint8'),np.ones((3,3),np.uint8))
        mask[t:b,l:r]|=(edges>0)&((region>237)|(region<115))
    # Only uninterrupted outer whitespace, never white regions inside open panels.
    for arr,m in ((g,mask),(g.T,mask.T)):
        blank=np.mean(arr>=248,axis=1)>.998
        m[np.logical_and.accumulate(blank)|np.logical_and.accumulate(blank[::-1])[::-1]]=True
    return mask
