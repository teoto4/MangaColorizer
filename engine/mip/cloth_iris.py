"""Two original-only estimates of eye position, a closed ink cell and a measured cover palette."""
import numpy as np
import cv2
from . import iris_regions as ir
from .cloth_clipped import recolour
from .cloth_colour import linear_lab
from .wardrobe import check

VERSION='moss-enclosed-iris-1'


def decode(site,fields,shape):
    """Measure geometry only. Weak iris peaks are never sufficient evidence on their own."""
    if site['peak']<.245:
        return
    maps=[cv2.remap(z,ir._window(site,s),None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT)
          for z,s in zip(fields,[34,56,56])]
    projected=ir.native(site,maps,shape)
    if not projected:
        return
    tile,(a,b,aperture)=projected
    if min(a.shape)<36 or max(a.shape)>320:
        return
    score=(.48*a+.34*b+.18*aperture).clip(0,1)
    core=(score>.44)&(a>.44)&(b>.21)&(aperture>.49)
    if core.sum()<max(70,.018*core.size):
        return
    l,t,r,d=site['rect']
    point=[float(l+(r-l)*site['x']/200),float(t+(d-t)*site['y']/200)]
    return dict(tile=tile,core=core,score=score,centre=point,peak=float(site['peak']),
                measured=bool(ir.regions(site,fields) is not None))


def pair(sites,shape):
    """Both eyes must appear twice. Do not repair a partial face or an implausible slope."""
    if any(len(sites[k])!=2 for k in ('F','H')):
        return
    groups=[]
    for key in ('F','H'):
        observations=[decode(site,f,shape) for site,f in sites[key]]
        if not all(observations):
            return
        group=sorted(observations,key=lambda t:t['centre'][0])
        groups.append(group)
    small,large=groups
    x,y=np.subtract(small[1]['centre'],small[0]['centre'])
    if x<68 or abs(y)>.55*x:
        return
    for a,b in zip(small,large):
        size=max(a['core'].shape)
        if not .85*size<x<3.8*size or np.linalg.norm(np.subtract(a['centre'],b['centre']))>.062*size:
            return
    return list(zip(small,large)),float(np.arctan2(y,x))


def palette(cover,observations):
    """Extract pooled pigments only. No pupil locations or shapes travel from the cover."""
    if not observations or len(observations[0])!=2:
        return
    examples=[]
    for left,right in observations[0]:
        if not (left['measured'] and right['measured']):
            return
        samples=[]
        for d in (left,right):
            a=linear_lab(cover[d['tile']])[d['core']]
            if not (250<=len(a)<=7000):
                return
            L=a[:,0]
            if np.percentile(L,90)-np.percentile(L,10)<31 or np.median(L)>51:
                return
            lo,hi=np.percentile(L,[15,57])
            base=a[(L>=lo)&(L<=hi)]
            tone=np.median(base,0)
            mag=np.linalg.norm(tone[1:])
            if not 8<mag<46:
                return
            hue=tone[1:]/mag
            c=a[:,1:]@hue
            lower=a[(L>max(25,hi-4))&(L<max(44,hi+9))&(c>7)]
            cool=a[(L>max(44,hi+9))&(L<76)]
            spec=a[L>=74]
            # Hue deviations below the pupil belong to the lower reflection, not the upper glint.
            yy,xx=np.nonzero(d['core'])
            v=yy*np.cos(observations[1])-xx*np.sin(observations[1])
            upper=v<np.median(v)
            accent=a[upper&(np.linalg.norm(a[:,1:]-tone[1:],axis=-1)>15)&(c>3)&
                     (L<56)&(L>18)&(np.linalg.norm(a[:,1:],axis=-1)>mag*1.35)]
            sets=[base,lower,cool,accent,spec]
            if any(len(v)<max(7,len(a)*.009) for v in sets):
                return
            samples.append(np.array([np.median(part,axis=0) for part in sets]))
        if np.max(np.linalg.norm(samples[0]-samples[1],axis=1))>17:
            return
        examples.append(np.mean(samples,axis=0))
    left,right=examples
    gap=np.linalg.norm(left-right,axis=1)
    if gap[0]>9 or gap[1]>14 or gap[2]>16 or gap[3]>18 or gap[4]>18:
        return
    curve=np.mean(examples,axis=0)
    if not curve[0,0]<curve[1,0]<curve[2,0]<curve[4,0]:
        return
    return dict(layers=curve.tolist(),disagreement=gap.tolist())


def select(gray,obs):
    """Several thresholds must delimit the same iris. A break into sclera or lashes is a veto."""
    tile,core,score=obs['tile'],obs['core'],obs['score']
    g=gray[tile]
    masks=[]
    for threshold in (76,89,105,123,136,154,176):
        n,labels,st,_=cv2.connectedComponentsWithStats((g>threshold).astype('u1'),connectivity=4)
        counts=np.bincount(labels[core],minlength=n)
        counts[0]=0
        j=np.argmax(counts)
        if not j or counts[j]<.63*core.sum():
            continue
        x,y,w,h,area=st[j]
        if (x==0 or y==0 or x+w>=g.shape[1] or y+h>=g.shape[0] or
                not (.42<w/h<2.8 and .36*w*h<area and min(w,h)>=14 and
                     .026*g.size<area<.25*g.size)):
            continue
        footprint=labels==j
        if score[footprint].mean()<.39:
            continue
        outline,_=cv2.findContours(footprint.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        full=cv2.drawContours(np.zeros_like(g),outline,-1,255,-1)>0
        if full.sum()>1.28*area:
            continue
        masks.append((threshold,full))
    if len(masks)<3:
        return
    threshold,mask=masks[0]
    drift=np.linalg.norm(np.argwhere(core).mean(axis=0)-np.argwhere(mask).mean(axis=0))
    if drift>.145*np.sqrt(mask.sum()):
        return
    agree=[t for t,m in masks if (m&mask).sum()>=.89*max(mask.sum(),m.sum())]
    if len(agree)<3 or max(agree)-min(agree)<27:
        return
    return dict(tile=tile,mask=mask,levels=agree)


def coordinates(mask,angle):
    y,x=np.nonzero(mask)
    p=x*np.cos(angle)+y*np.sin(angle)
    q=y*np.cos(angle)-x*np.sin(angle)
    u=(p-np.min(p))/np.ptp(p)
    bins=np.linspace(0,1,51)
    limits=np.array([np.percentile(q[np.abs(u-t)<.1],[3,97])
                     if np.any(np.abs(u-t)<.1) else [0,0] for t in bins])
    lower=np.interp(u,bins,limits[:,0])
    width=np.interp(u,bins,limits[:,1])-lower
    if np.min(width)<2:
        return
    return u,np.clip((q-lower)/width,0,1)


def bounded(gray,rgb,off,eye,obs):
    """The inferred component itself, both scan estimates and an independent parser must agree."""
    loc=[select(gray,item) for item in obs]
    if not all(loc):
        return
    ax,bx=loc
    ay,ax0=ax['tile']
    by,bx0=bx['tile']
    shift=(by.start-ay.start,bx0.start-ax0.start)
    y,x=np.nonzero(bx['mask'])
    aligned=np.zeros_like(ax['mask'])
    y,x=y+shift[0],x+shift[1]
    if min(x)<0 or min(y)<0 or max(y)>=aligned.shape[0] or max(x)>=aligned.shape[1]:
        return
    aligned[y,x]=True
    tile=ax['tile']
    mask=ax['mask']
    if (mask&aligned).sum()<.957*max(mask.sum(),aligned.sum()):
        return
    if (off[tile][mask].any() or np.mean(eye[tile][mask]>=2)<.89 or
            np.mean(eye[tile][mask]>=3)<.16):
        return
    core=mask&(gray[tile]>116)
    if core.sum()<.72*mask.sum():
        return
    lab=linear_lab(rgb[tile])
    L=lab[core,0]
    mean=np.median(lab[core],axis=0)
    # Only a flat, luminous anomaly. Protect already rendered eyes, including colourful ones.
    if (mean[0]<61 or np.percentile(L,88)-np.percentile(L,12)>14 or
            np.median(np.linalg.norm(lab[core,1:]-mean[1:],axis=-1))>6):
        return
    ax.update(median=mean.tolist(),secondary=bx['levels'])
    return ax


def reflect(g,lab,mask,angle,curve):
    """Fit the tonal ramp inside the printed iris. The glint must already be on the scan."""
    blend,gloss,amount,grain=.973,.94,1.11,.086
    uv=coordinates(mask,angle)
    if uv is None:
        return
    u,v=uv
    gray=g[mask].astype('f')
    def smooth(radius):
        w=mask.astype('f')
        def gauss(a):
            return cv2.GaussianBlur(a,(0,0),radius)[mask]
        return gauss(w*g)/np.maximum(.03,gauss(w))
    cells=np.sqrt(mask.sum()/1000.)
    E,F=smooth(max(.75,cells*1.35)),smooth(max(1.4,cells*3.1))
    spark=np.clip((E-240)/14,0,1)*np.clip((F-227)/23,0,1)**1.25
    if not (.024<np.mean(spark>.73)<.42 and 8<np.ptp(F)<100):
        return
    x=np.average(u,weights=np.maximum(.0001,spark**3))
    y=np.average(v,weights=np.maximum(.0001,spark**3))
    if not (.1<x<.9 and .08<y<.60):
        return
    base,rim,lower,accent,peak=np.float32(curve['layers'])
    step=np.clip((v-.2)/.65,0,1)[:,None]
    mixed=base*(1-step)+step*rim
    cone=np.square((u-x)/.235)+np.square((v-y)/.235)
    flash=np.exp(-cone*1.45)
    spec=np.exp(-cone*12)
    lobe=np.exp(-np.square((u-.47)/.27)-np.square((v-.86)/.25))
    def mix(first,second,weight):
        return first+(second-first)*np.clip(weight,0,1)[:,None]
    mixed=mix(mixed,lower,lobe*amount*1.16)
    mixed=mix(mixed,accent,np.maximum(flash*.82,spark*.33)*gloss)
    mixed=mix(mixed,peak,np.maximum(spec*1.57,.14*spark**1.8)*gloss)
    mixed[:,0]+=np.clip((E-F)*.4,-9,8)
    source=lab[mask]
    pigment=source+(mixed-source)*blend
    pigment[:,0]+=np.clip((gray-E)*grain,-16,5)
    pigment[:,1:]*=1.085
    return recolour(pigment),[round(float(x),4),round(float(y),4)]


def render(gray,rgb,off,eye,observations,curve):
    if not observations or not curve:
        return
    check(gray.shape==off.shape==eye.shape and rgb.shape==(*gray.shape,3))
    found,angle=observations
    parts=[bounded(gray,rgb,off,eye,item) for item in found]
    if len(parts)!=2 or not all(parts):
        return
    a,b=parts
    if not .48<a['mask'].sum()/b['mask'].sum()<2.1:
        return
    if (np.linalg.norm(np.subtract(a['median'],b['median']))>11 or
            min(a['median'][0],b['median'][0])<curve['layers'][0][0]+29):
        return
    result=rgb.copy()
    checkmask=np.zeros_like(gray,bool)
    report=[]
    for v in parts:
        z=v['tile']
        m=v['mask']
        info=reflect(gray[z],linear_lab(rgb[z]),m,angle,curve)
        if not info or checkmask[z][m].any():
            return
        texture,peak=info
        ref=gray[z][m]
        enabled=(ref>6)&(~off[z][m])&(np.max(rgb[z][m],axis=1)>13)
        if enabled.mean()<.95:
            return
        active=m.copy()
        active[m]=enabled
        result[z][active]=texture[enabled]
        checkmask[z]|=active
        y,x=z
        report.append(dict(region=[x.start,y.start,x.stop,y.stop],ink=[v['levels'],v['secondary']],
                     area=int(active.sum()),light=peak,before=v['median']))
    if np.linalg.norm(np.asarray(report[0]['light'])-np.asarray(report[1]['light']))>.32:
        return
    changed=np.any(result!=rgb,axis=2)
    check(not (changed&(~checkmask|off|(gray<=6))).any())
    return result,changed,report
