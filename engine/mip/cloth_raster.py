"""Conservative suppression of colour sidebands on printed diagonal dot screens.

A repeated ink carrier, its mirror, a corresponding beat in *colour* and agreement
across distinct windows are all necessary. This does not blur the luminance image.
"""
import numpy as np
import cv2
from . import moss_light,press_light,cloth_colour,cloth_tones
from .wardrobe import check

VERSION='moss-print-interference-1'
N=160


def _unit(a):
    return np.clip(a,0.,1.)


def _phase(shape,x,y):
    height,width=shape
    rad=2*np.pi*(x*np.arange(width)[None,:]+y*np.arange(height)[:,None])
    return np.stack((np.cos(rad),np.sin(rad)),axis=2).astype('f')


def _peak(values,centre):
    left,middle,right=values[centre-1:centre+2]
    return (centre+float(np.clip(.5*(right-left)/(2*middle-left-right+1.e-5),-.5,.5)))/N


def _window(gray,win):
    image=gray.astype('f')
    gain=np.abs(np.fft.rfft2((image-image.mean())*win))
    # A true dot lattice has energy in BOTH directions. Text and straight parallel hatching usually do not.
    amplitude=np.minimum(gain[:N//2],gain[(-np.arange(N//2))%N])
    y,x=np.unravel_index(amplitude[26:55,26:55].argmax(),(29,29))
    y=int(y)+26
    x=int(x)+26
    if amplitude[y,x]<8 or abs(x-y)>3:
        return
    fx,fy=_peak(amplitude[y],x),_peak(amplitude[:,x],y)
    bx,by=abs(.25-fx),abs(.25-fy)
    if not (.017<np.hypot(bx,by)<.071 and min(bx,by)>.009):
        return
    return fx,fy


def _lock(gray,signal,win,fx,fy):
    """Keep the ink-to-colour phase offset. A genuine check pattern also has strong odd harmonics."""
    bx,by=fx-.25,fy-np.copysign(.25,fy)
    wave=_phase((N,N),fx,fy)
    ref=(wave*((gray-gray.mean())*win)[:,:,None]).sum((0,1))
    carrier=complex(*ref)
    if abs(carrier)<5:
        return
    def at(x,y):
        wave=_phase((N,N),x,y)
        products=signal.reshape(-1,2).T@(wave*win[...,None]).reshape(-1,2)
        return products[:,0]+1j*products[:,1]
    cols=at(bx,by)
    length=np.linalg.norm(cols)
    if length<1.05:
        return
    ratio=min(np.linalg.norm(at(bx*3,by)),np.linalg.norm(at(bx,by*3)))/length
    return float(length**2),cols*(np.conj(carrier)/abs(carrier))/length,float(ratio)


def detect(gray,rgb):
    h,w=gray.shape
    tap=np.hanning(N).astype('f')
    win=tap[:,None]*tap
    win/=win.sum()
    hits=[]
    phase=[]
    harmonics=[]
    for y in range(0,h-N+1,N//2):
        for x in range(0,w-N+1,N//2):
            box=np.s_[y:y+N,x:x+N]
            frequencies=_window(gray[box],win)
            if frequencies is None:
                continue
            fx,fy=frequencies
            region=cloth_colour.linear_lab(rgb[box])[:,:,1:]
            signal=region-(region*win[...,None]).sum((0,1))
            energy=np.sum(signal**2*win[...,None])
            if energy<7:
                continue
            data=[_lock(gray[box],signal,win,fx,fy),_lock(gray[box],signal,win,fx,-fy)]
            if None not in data and 2*sum(d[0]for d in data)/energy>.18:
                hits.append((x,y,fx,fy))
                phase.append([d[1] for d in data])
                harmonics.append([d[2] for d in data])
    if len(hits)<4:
        return
    data=np.array(hits)
    median=np.median(data[:,2:],axis=0)
    good=np.max(np.abs(data[:,2:]-median),axis=1)<.0025
    # A beat with a nearby, unrelated period drifts in phase as the window moves.
    avg=np.mean(np.array(phase)[good],axis=0) if good.any() else None
    if avg is None or min(np.linalg.norm(avg,axis=1))<.78:
        return
    if np.median(np.asarray(harmonics)[good])>.22:
        return
    near=data[good]
    if len(near)<max(4,len(data)*.7):
        return
    # Overlapping windows must not count as four independent observations.
    if max(np.ptp(near[:,:2],axis=0))<N:
        return
    fx,fy=np.median(near[:,2:],axis=0)
    return dict(carrier=[round(float(fx),7),round(float(fy),7)],
                windows=[[int(x),int(y)]for x,y in near[:,:2]])


def _blur(array,sigma):
    h,w=array.shape[:2]
    small=cv2.resize(array,(w//2,h//2),interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small,(0,0),sigma*.5),(w,h))


def _support(gray,x,y):
    detail=gray.astype('f')
    detail-=cv2.GaussianBlur(detail,(0,0),.9)
    limits=[]
    for slope in (y,-y):
        data=_blur(detail[:,:,None]*_phase(gray.shape,x,slope),5.1)
        limits.append(cv2.magnitude(data[:,:,0],data[:,:,1]))
    return np.minimum(*limits)


def _extract(signal,x,y,sigma):
    phase=_phase(signal.shape[:2],x,y)
    field=np.empty_like(signal)
    power=np.zeros(signal.shape[:2],'f')
    for j in (0,1):
        wave=_blur(phase*signal[:,:,j,None],sigma)
        field[:,:,j]=np.sum(wave*phase,axis=2)*2
        power+=np.sum(wave**2,axis=2)*2
    return field,power


def _project(old,goal):
    lab=cloth_colour.linear_lab(old[None])
    lab[0,:,1:]=goal
    y=moss_light.luma(old[None])
    delta=cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)[0]*255-old
    delta-=np.sum(delta*np.float32([.299,.587,.114]),axis=1,keepdims=True)
    room=np.where(delta>0,255.-old,old)
    limit=np.min(room/np.maximum(np.abs(delta),1.e-4),axis=1)
    out=np.rint(old+delta*np.minimum(1,limit[:,None])).clip(0,255).astype('u1')
    return press_light.exact(out[None],y)[0]


def apply(gray,rgb,block):
    check(gray.ndim==2 and gray.dtype==rgb.dtype==np.uint8 and rgb.shape==gray.shape+(3,)
          and block.shape==gray.shape and block.dtype==bool and gray.size<=4200000)
    result=rgb.copy()
    info=dict(version=VERSION,pixels=0)
    empty=np.zeros_like(block)
    if min(gray.shape)<N*2 or block.all():
        return result,empty,info
    evidence=detect(gray,rgb)
    if not evidence:
        return result,empty,info
    fx,fy=evidence['carrier']
    bx,by=.25-fx,.25-fy
    sigma=.44/np.hypot(bx,by)
    # A verified screen in one panel is not permission to modify a similar fabric elsewhere.
    support=np.zeros_like(gray)
    for x,y in evidence['windows']:
        support[y:y+N,x:x+N]=255
    radius=cv2.distanceTransform(255-support,cv2.DIST_L2,3)
    nearby=_unit((N*.72-radius)/(N*.48))
    carrier=_support(gray,fx,fy)
    valid=(carrier>2.6)&(nearby>0)&~block
    weight=_unit((carrier-1.6)/8.5)*nearby*(~block)
    light,a,b=cv2.split(cloth_colour.linear_lab(rgb))
    ab=np.stack((a,b),axis=2)
    den=_blur(weight,sigma)
    original=_blur(ab*weight[:,:,None],sigma)/np.maximum(.05,den[:,:,None])
    residual=(ab-original)*weight[:,:,None]
    p,e=_extract(residual,bx,by,sigma)
    q,f=_extract(residual,bx,-by,sigma)
    strength=np.sqrt(np.minimum(e,f)*2)/np.maximum(.15,den)
    gate=_unit((strength-1.45)/3.3)*_unit((den-.12)/.28)*_unit((carrier-2.6)/4.5)
    gate*=nearby*_unit((light-9)/12)*_unit((98-light)/8)*_unit((gray.astype('f')-15.)/32)
    gate*=_unit(cv2.distanceTransform(valid.astype('u1'),cv2.DIST_L2,3)/4)
    restored=(p+q)/np.maximum(.2,den[:,:,None])
    # Discard only the estimated pair of spurious frequencies. Never replace the local colour by a mean.
    length=np.linalg.norm(restored,axis=2)
    amount=gate*np.minimum(1,32/np.maximum(length,.1))
    use=valid&(amount*length>.4)
    if not use.any():
        return result,empty,info
    proposal=ab[use]-restored[use]*amount[use,None]
    result[use]=_project(rgb[use],proposal)
    result,touched=cloth_tones.seams(rgb,result)
    area=np.any(result!=rgb,axis=2)
    check(not (area&~use).any() and np.array_equal(moss_light.luma(rgb),moss_light.luma(result)))
    info.update(evidence,pixels=int(area.sum()),rounded=touched)
    return result,area,info
