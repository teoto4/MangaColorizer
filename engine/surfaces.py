"""Material evidence on original page coordinates. No generated shapes are copied."""
import time
from PIL import Image
import cv2
import numpy as np
import semantic as s
import materials
from review import lab,unit

# AnimeSeg: background, exposed skin, face, hair, eye features, nose, mouth,
# upper garments, accessory/other. Keep facial detail separate from body repair.
UNKNOWN,SKIN,HAIR,CLOTH,OBJECT,FACE=range(6)
GROUP=np.array([0,1,5,2,5,5,5,5,5,5,3,4],np.uint8)

def boxes(g,j):
    h,w=g.shape
    for i,r in enumerate(j['boxes'][0] or [[0,0,w,h]]):
        if s.area(r)>=.032*g.size:yield 'p'+str(i),r
    for i,r in enumerate(j['chapter']['rects']):
        if s.area(r)>=.01*g.size:yield 'r'+str(i),r

def pad(r,shape):
    h,w=shape;x,y,u,v=r
    margin=int(.12*max(u-x,v-y))
    return [max(0,x-margin),max(0,y-margin),min(w,u+margin),min(h,v+margin)]

def samples(g,a,j):
    for tag,r in boxes(g,j):
        for k,img in enumerate([g,a,g,g,g]):
            if k>=2 and tag[0]=='r':break
            b=pad(r,g.shape) if k>=2 else r
            key=tag+'-'+str(k)
            rot=[0,0,1,3,2][k]
            yield key,b,rot,np.rot90(s.crop(img,b),rot)

def windows(g,j):
    h,w=g.shape
    for ix,r in materials.windows(j['boxes'][0]):
        if s.area(r)>=.032*g.size:yield r
    yield [0,0,w,h]

def neutral(g,a):
    # For inference only. Remove cold casts that can be mistaken for fabric.
    lab=cv2.cvtColor(a,cv2.COLOR_RGB2LAB)
    aa=lab[:,:,1].astype('f')-128;bb=lab[:,:,2].astype('f')-128
    bad=np.clip((11-np.minimum(aa+5,bb))/13,0,1)*np.clip((g.astype('f')-24)/90,0,1)
    for k,x in enumerate((16,20)):
        lab[:,:,k+1]=(lab[:,:,k+1]*(1-bad)+(x+128)*bad).round().astype('uint8')
    return cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)

def more(g,a,j):
    z=neutral(g,a)
    for i,b in enumerate(windows(g,j)):
        r=pad(b,g.shape) if i<len(j['boxes'][0]) else b
        for k,img in enumerate((z,a,g)):
            rot=0 if k!=1 else (1 if b[2]-b[0]>(b[3]-b[1])*1.15 else 2)
            yield f'e{i}-{k}',r,rot,np.rot90(s.crop(img,r),rot)

def observe(net,g,a,j,stop):
    """Do not count background or a predicted accessory as automatic proof of fabric."""
    votes=np.zeros((*g.shape,6),np.float32)
    raw=np.zeros((*g.shape,3),np.uint8)
    for stream in (samples,more):
        for key,r,angle,x in stream(g,a,j):
            if stop():return None
            labels=np.rot90(s.segment(net,x),-angle)
            k=int(key[-1])
            mono=(key[0]=='e' and k==2) or (key[0]!='e' and k!=1)
            weight=dict(r=(1.15,1.15),p=(1.,1.,.53,.53,.53),e=(.93,.84,.83))[key[0]][k]
            cls=GROUP[labels]
            w=s.crop(votes,r)
            for i in range(6):w[:,:,i]+=weight*(cls==i)
            if mono:
                m=s.crop(raw,r)
                for i,c in enumerate([SKIN,CLOTH,HAIR]):m[:,:,i]+=(cls==c)
    return votes,raw

def decide(votes):
    weights=np.array([.16,1.,1.,1.18,.59,1.25],'f')
    return (votes*weights).argmax(2).astype('uint8')

def density(x,k):
    return cv2.blur(x.astype('f'),(k,k))

def evidence(rgb,alt,votes,mono):
    """The independent colourizer is a weak cue, never a source of pixels."""
    a,b=lab(rgb).transpose(2,0,1)
    x,y=lab(alt).transpose(2,0,1)
    peach=(a>-4)&(a<42)&(b>5)&(b<43)&(a+b>11)&(a>.42*b-10)
    warm=(x>-2)&(x<40)&(y>4)&(y<47)&(x+y>10)&(x>.22*y-5)
    ref=density(warm,17)
    same=density(peach,19)
    body,cloth,hair=mono.transpose(2,0,1)
    field=votes[:,:,1]
    soft=(same>.48)&((ref>.18)|(field>.35))
    hard=(cloth>=1)|(votes[:,:,3]>1.35)|(hair>=1)|(votes[:,:,2]>1.8)|(votes[:,:,5]>1.35)
    near=density((field>.45)&~hard,99)
    seed=~hard&((field>1.3)|soft|((same>.42)&(near>.24))|((ref>.5)&(field>.42)))
    return seed,hard,ref,same,near


def regions(g,a,mask,j,votes,mono,alt,fg):
    labels=decide(votes)
    seed,hard,ref,same,near=evidence(a,alt,votes,mono)
    hard|=(fg<.31)&(votes[:,:,1]<.35)&(ref<.47)
    # Respect dark separators. Pool support within a closed surface instead
    # of dilating the repair across outlines into a neighbouring material.
    ink=(g<125)|mask
    blocked=cv2.dilate(ink.astype('uint8'),np.ones((3,3),np.uint8))>0
    free=~blocked&~hard
    n,parts,stats,_=cv2.connectedComponentsWithStats(free.astype('uint8'),connectivity=4)
    size=stats[:,4]
    def pool(x):
        return np.bincount(parts.ravel(),weights=x.ravel(),minlength=n)/np.maximum(size,1)
    key=pool(seed)
    q=pool(ref)
    w=pool(same)
    reliable=(size>=52)&(size<g.size*.24)&(
        ((key>.38)&(w>.2))|((key>.19)&(q>.22))|
        ((q>.46)&(w>.4)))
    reliable[0]=False
    # Resolve hands crossing sleeves with a second skin vote, including a
    # warm neighbourhood in the independent colorizer.
    relief=(votes[:,:,1]>=1.6)&(same>.55)&(ref>.16)&(votes[:,:,3]<4.6)&(votes[:,:,2]<1.8)
    # A few monochrome votes often absorb small fingertips into a cuff.
    # Require local warm colour and a strong competing vote in the silhouette.
    chroma=lab(a)
    warm=(chroma[:,:,0]>-5)&(chroma[:,:,1]>5)&(chroma[:,:,1]<41)
    share=votes[:,:,SKIN]/np.maximum(1,votes.sum(axis=2))
    relief|=(fg>.6)&(share>.36)&(same>.23)&warm&(votes[:,:,SKIN]>2.5)
    hard&=~relief
    body=(relief|seed|reliable[parts])&~hard
    local=density(body,17)
    body|=(local>.34)&~hard&(same>.22)
    # A garment, facial feature, text or prop can never be promoted from hue alone.
    veto=hard|mask|(labels==FACE)
    body&=~veto
    # Suppress ambiguous warm paper, wood and highlights with weak evidence.
    weak=(votes[:,:,1]<.35)&(ref<.24)&(near<.06)
    body[weak&(same<.52)]=False
    body[(labels==OBJECT)&(votes[:,:,1]<.35)&((same<.52)|(~warm&(votes[:,:,OBJECT]>3)))]=False
    # A single warm wall or wooden object is not a silhouette.
    body&=(fg>.38)|(near>.07)|(votes[:,:,1]>.32)|((ref>.63)&(same>.55))
    labels[body]=SKIN
    labels[(labels==SKIN)&~body]=UNKNOWN
    labels[mask]=UNKNOWN
    return labels,dict(cells=int(reliable.sum())),(body,hard,ref,same,fg)

def refine(g,a,mask,j,labels,votes,mono,evidence,stats,alt):
    body,hard,ref,same,fg=evidence
    guard=materials.guarded(mask,j['chapter'])
    for zone in j['chapter'].get('guide',{}).get('zones',[]):
        if zone['light'] in ('night','sunset'):s.crop(guard,zone['rect'])[:]=True
    scene=j['chapter'].get('guide',{}).get('scene',{})
    light=scene.get('light') or j.get('review_scene',{}).get('light')
    if not j['boxes'][0] and light in ('night','sunset'):guard[:]=True
    for k,b in enumerate(j['boxes'][0]):
        fields=j['chapter'].get('frames',{})
        tone=fields.get(k,fields.get(str(k),{})).get('light')
        if (tone or light) in ('night','sunset'):s.crop(guard,b)[:]=True
    for b in j['boxes'][1]:s.crop(guard,b)[:]=True
    guard|=(g<58)
    old=lab(a)
    A,B=old.transpose(2,0,1)
    warm=(A>0)&(B>6)&(B<40)&(A<42)&(A+B>12)&(A>.22*B-3)
    p=votes[:,:,1]
    # Tie the correction to an actual patch, not an entire person rectangle.
    # Break narrow bridges across colours, then re-apply original ink barriers.
    cool=(B<7)&(A<19)&(g>75)&~guard
    connected=cv2.morphologyEx(cool.astype('uint8'),cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    connected[guard|(g<72)]=0
    n,comp,shape,_=cv2.connectedComponentsWithStats(connected,connectivity=4)
    def area(x):
        return np.bincount(comp.ravel(),weights=x.ravel(),minlength=n)
    size=area(cool)
    def fraction(x):
        return area(x*cool)/np.maximum(size,1)
    q=fraction(ref)
    prior=fraction(p>.49)
    skin=fraction(body)
    veto=(mono[:,:,1]>0)|(mono[:,:,2]>1)|(labels==FACE)
    conflict=fraction(veto)
    valid=(size>=max(450,g.size*.0024))&(size<g.size*.075)&(conflict<.09)
    valid&=(fraction(fg)>.51)&(np.min(shape[:,2:4],axis=1)>min(g.shape)*.054)
    # A gray patch can cause the colour view to hallucinate fabric.
    # Require both a skin prediction and independent support.
    ok=valid&(skin>.24)&(((q>.63)&(prior>.25))|((q>.29)&(prior>.63)&(skin>.70)))
    ok[0]=False
    # A companion patch must agree on hue and lie in the same frame.
    # Use only first-order matches to prevent propagation from a bad guess.
    tones=np.stack([fraction(A),fraction(B)],axis=1)
    centers=shape[:,:2]+shape[:,2:4]*.5
    def panel(x,y):
        for i,(l,t,r,b) in enumerate(j['boxes'][0]):
            if l<=x<r and t<=y<b:return i
        return -1
    for i in np.flatnonzero(ok):
        here=panel(*centers[i])
        if here<0:continue
        dist=unit(centers-centers[i])
        related=valid&(q>.67)&(unit(tones-tones[i])<5)&(dist<.275*min(g.shape))
        for k in np.flatnonzero(related):
            if panel(*centers[k])==here:ok[k]=True
    ok[0]=False
    hit=ok[comp]&~guard&~veto
    # Keep narrow accessories and seams. Do not copy pixels from the draft
    # colourizer or warp any of the original shading.
    blocked=veto|guard|((votes[:,:,OBJECT]>2.5)&(p<.42)&(ref<.18)&(same<.22))
    marked=hit&cool&~blocked
    cross=cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
    for _ in range(3):
        marked=(cv2.dilate(marked.astype('uint8'),cross)>0)&cool&~blocked
    labels[marked]=SKIN
    stats['patches']=int(ok.sum())
    stats['cast']=0
    if not marked.any():return a
    hot=body&warm&~guard
    count=density(hot,157)
    nearby=cv2.blur(old*hot[:,:,None],(157,157))/np.maximum(count[:,:,None],.0001)
    other=lab(alt)
    useful=(ref>.3)&(other[:,:,1]>4)&(other[:,:,0]>1)
    guide=cv2.blur(other*useful[:,:,None],(29,29))/np.maximum(density(useful,29)[:,:,None],.0001)
    tone=np.median(old[hot],axis=0) if hot.sum()>800 else np.array([12,16],'f')
    weight=np.clip((count-.015)/.18,0,1)[:,:,None]
    target=nearby*weight+tone*(1-weight)
    target+=.36*np.clip(guide-target,-10,10)*np.clip(density(useful,29)*3,0,1)[:,:,None]
    # Fade into the warm side of a gradient. Never extend into a second
    # material just because the other side of a line is also cool.
    border=marked.copy()
    for _ in range(4):
        border|=(cv2.dilate(border.astype('uint8'),cross)>0)&body&~hard&~cool&~blocked&(g>75)
    alpha=border*np.clip((12-B)/9,0,1)*np.clip((unit(old-target)-3)/9,0,1)
    result=materials.bounded(a,guard,alpha*.96,target)
    stats['cast']=int(np.any(result!=a,axis=2).sum())
    return result

def foreground(model,img):
    x=cv2.resize(img,(1024,1024),interpolation=cv2.INTER_AREA).astype('f')/255
    if x.ndim==2:x=np.repeat(x[:,:,None],3,axis=2)
    pred=model.run(None,{'img':x.transpose(2,0,1)[None]})[0][0,0]
    return cv2.resize(pred,img.shape[1::-1])

def skin_islands(g,rgb,mask,labels,job):
    """Repair small split casts, never infer anatomy from bilateral symmetry alone."""
    guard=materials.guarded(mask,job['chapter'])|(g<72)
    if job.get('review_scene',{}).get('light') in ('night','sunset'):return rgb,0
    frames=job['chapter'].get('frames',{})
    for k,r in enumerate(job['boxes'][0]):
        if frames.get(k,frames.get(str(k),{})).get('light') in ('night','sunset'):
            s.crop(guard,r)[:]=True
    for r in job['boxes'][1]:s.crop(guard,r)[:]=True
    for area in job['chapter'].get('guide',{}).get('areas',[]):s.crop(guard,area['rect'])[:]=True
    for zone in job['chapter'].get('guide',{}).get('zones',[]):s.crop(guard,zone['rect'])[:]=True
    ab=lab(rgb)
    a,b=ab.transpose(2,0,1)
    support=(labels==SKIN)&~guard
    valid=support&(a>2)&(a<42)&(b>6)&(b<40)&(a+b>15)
    bad=support&((b<-3)|(a<-5)|((b>32)&(a<3)))
    n,cc,stats,_=cv2.connectedComponentsWithStats(bad.astype('uint8'),connectivity=4)
    goal=ab.copy()
    keep=np.zeros_like(g,bool)
    for k in np.flatnonzero((stats[:,4]>=24)&(stats[:,4]<min(5200,g.size*.0025))):
        if not k:continue
        x,y,w,h,size=stats[k]
        if max(w,h)>min(g.shape)*.12:continue
        sl=np.s_[max(0,y-18):y+h+18,max(0,x-18):x+w+18]
        mark=cc[sl]==k
        # The ring must be reachable through the same patch of skin.
        reach=mark.copy()
        for _ in range(12):
            reach=(cv2.dilate(reach.astype('uint8'),np.ones((3,3),np.uint8))>0)&support[sl]
        surrounding=reach&~mark
        donors=surrounding&valid[sl]
        if donors.sum()<max(45,.3*size,.68*surrounding.sum()):continue
        hues=ab[sl][donors]
        tone=np.median(hues,0)
        if np.median(unit(hues-tone))>9 or np.median(unit(ab[sl][mark]-tone))<18:continue
        goal[sl][mark]=tone
        keep[sl][mark]=True
    if not keep.any():return rgb,0
    result=materials.bounded(rgb,guard,.94*keep,goal)
    return result,int(np.any(result!=rgb,axis=2).sum())

def run(g,a,mask,job,record,stop):
    """Final chapter pass before applying any saved local user corrections."""
    import paint
    if job['chapter']['approved'] or stop():return a
    t=time.perf_counter()
    # Do not keep the auxiliary colourizer resident while parsing many views.
    try:
        alt=paint.merge(g,paint.quick(g),True)
    finally:
        paint.session=None
    model=s.session('foreground',True)
    fg=np.zeros_like(g,'f')
    for r in windows(g,job):
        if stop():return a
        tile=s.crop(fg,r)
        np.maximum(tile,foreground(model,s.crop(g,r)),out=tile)
    del model
    observations=observe(s.session('skin',True),g,a,job,stop)
    if observations is None or stop():return a
    votes,mono=observations
    labels,stats,hints=regions(g,a,mask,job,votes,mono,alt,fg)
    if stop():return a
    result=refine(g,a,mask,job,labels,votes,mono,hints,stats,alt)
    if job['config'].get('skin_islands',True) and not stop():
        result,stats['islands']=skin_islands(g,result,mask,labels,job)
    if job['config'].get('fix_memory',True) and not job['chapter'].get('guide',{}).get('independent') and not stop():
        try:
            import lessons
            result=lessons.apply(g,result,mask,labels,job,stop)
        except Exception as exc:
            job['memory_warning']=str(exc)
    if np.any(a[mask]!=result[mask]):raise ValueError('Surface guard')
    if job['config']['save_intermediates']:
        Image.fromarray(labels).save(record/'surfaces.png')
        Image.fromarray(np.any(result!=a,axis=2)).save(record/'surface-changes.png')
    stats['seconds']=round(time.perf_counter()-t,3)
    job['surfaces']=stats
    return result
