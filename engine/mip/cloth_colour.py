"""Training-only author palette and in-memory MOSS conditioning on the original pixel grid."""
import numpy as np
import cv2
from .wardrobe import check
from . import cloth_memory as cm

VERSION='moss-cloth-colour-2'


def linear_lab(rgb):
    return cv2.cvtColor(rgb.astype('f')/255,cv2.COLOR_RGB2LAB)


def sample(rgb,grid):
    """Fixed-rate sampling per training page. Decoupled from test targets and edits."""
    h,w=rgb.shape[:2]
    check(rgb.shape==(h,w,3) and rgb.dtype==np.uint8)
    vote=cv2.resize(grid,(w,h))[2::5,2::5]
    kind,margin=cm.choose(vote,.26)
    lab=linear_lab(rgb[2::5,2::5])
    l,a,b=cv2.split(lab)
    q=np.hypot(a,b)
    legal=(l>12)&(l<96)&(q<43)
    good=(a>0)&(b>0)
    # Derive a visible light-cloth accent distinct from skin, not from ink/lightness alone.
    light=(kind==3)&(l>=47)&(q>9)&(q<30)&~good
    masks=dict(skin=(kind==1)&(l>43)&good,
               hair=(kind==2)&(l>36)&good,
               dark=((kind==2)|(kind==3))&(l<34)&(q<13),
               light=light)
    return {k:lab[:,:,1:][mask&legal].copy() for k,mask in masks.items()}


def peaks(x):
    """Return separated modes in the author's own colour plane."""
    x=np.asarray(x,dtype='f')
    check(len(x)>=25 and x.shape==(len(x),2) and np.isfinite(x).all())
    hist=np.histogram2d(x[:,0],x[:,1],bins=64,range=((-32,32),(-32,32)))[0]
    smo=cv2.GaussianBlur(hist,(13,13),2.1)
    modes=[]
    total=len(x)
    while len(modes)<4 and np.max(smo)>0:
        t=np.array(np.unravel_index(smo.argmax(),smo.shape))+.5-32
        where=np.linalg.norm(x-t,axis=1)<6.5
        if where.sum()<max(24,.035*total):
            break
        point=np.median(x[where],axis=0)
        modes.append(dict(ab=[round(float(c),3) for c in point],n=int(where.sum())))
        u,v=np.indices(smo.shape)
        smo[np.hypot(u-32+.5-t[0],v-32+.5-t[1])<10]=0
    check(bool(modes))
    return modes


def palette(samples):
    check(len(samples)>=3)
    result={}
    for key in ('skin','hair','dark','light'):
        values=[]
        for item in samples:
            v=item[key]
            if len(v)>96:
                # A single large close-up must not dominate the wardrobe palette.
                values.append(v[np.linspace(0,len(v)-1,min(len(v),1800),dtype=int)])
        check(bool(values))
        result[key]=peaks(np.concatenate(values))
    return result


def cloth_tones(profile):
    """Rank the measured light garment accents by separation from skin."""
    skin=np.array(profile['skin'][0]['ab'])
    options=profile['light']
    def merit(mode):
        a,b=mode['ab']
        return np.linalg.norm(skin-mode['ab'])*min(1,(mode['n']/options[0]['n'])**.35)
    return [m['ab'] for m in sorted(options,key=merit,reverse=True)]


def components(gray,grid,screen=False):
    """Stable cells for spatial guidance. Component agreement comes from the source only."""
    votes,ids,stats=cm.resolve(gray,grid,screen)
    area=stats[:,4]
    local=cv2.resize(grid,gray.shape[::-1],interpolation=cv2.INTER_LINEAR)
    means=cm.average(local,ids,area)
    winner=means.argmax(1)
    confidence=cm.confidence(means)
    contrary=local.argmax(2)!=winner[ids]
    definite=contrary&(cm.confidence(local)>.24)
    disagree=np.bincount(ids.ravel(),weights=definite.ravel(),minlength=len(area))/np.maximum(area,1)
    coherent=(confidence>=.13)&(disagree<.16)&(area>105)&(area<.31*gray.size)
    coherent[0]=False
    fixed=coherent[ids]
    votes[fixed]=means[ids[fixed]]
    # Mixed zones at the junction of two surfaces are poor colour anchors.
    possible=(confidence>=.08)&(area>90)&(area<.31*gray.size)
    possible[0]=False
    return votes,ids,stats,possible[ids]


def fields(gray,grid,owner,decisions,profile,arms=(),screen=False):
    """No user mask and no adjacent material override. Adjacent votes may suggest hue only."""
    h,w=gray.shape
    check(gray.dtype==np.uint8 and owner.ndim==2 and max(decisions,default=0)<65536)
    pixels=cv2.resize(owner,(w,h),interpolation=cv2.INTER_NEAREST_EXACT)
    scores,ids,stats,solid=components(gray,grid,screen)
    label,margin=cm.choose(scores,.07)
    ab=np.zeros((h,w,2),np.float32)
    amount=np.zeros((h,w),np.float32)
    kind=np.zeros_like(label)
    choices=cloth_tones(profile)
    def dominant(key):
        return np.float32(profile[key][0]['ab'])
    shade=dominant('dark')
    skin=dominant('skin')
    hair=dominant('hair')
    if arms:
        from .cloth_limbs import protect
        solid&=~protect(ids,stats,pixels,arms)
    def set_hint(mask,tone,threshold,ramp,scale,tag):
        mask=mask&(margin>threshold)&(gray>24)
        if not np.any(mask):
            return
        ab[mask]=tone
        amount[mask]=np.minimum(1,(margin[mask]-threshold)/ramp)*scale
        kind[mask]=tag
    # When in doubt, abstain. A bare shoulder does not acquire a shirt from a prior page.
    set_hint((label==1)&solid,skin,.21,.23,.19,1)
    set_hint((label==2)&solid&(gray>75),hair,.34,.28,.18,2)
    set_hint((label==2)&solid&(gray<=75),shade,.30,.28,.26,2)
    for who,state in decisions.items():
        local=pixels==who
        if state.get('hair_proposal',120)<65:
            set_hint(local&(label==2)&solid,shade,.24,.21,.35,2)
        if state['mode']!='cloth' or 'garment_proposal' not in state:
            continue
        # A visible, matching garment is necessary on both ends. Never paint the whole owner.
        colour=choices[0] if state['garment_proposal']>=126 else shade
        set_hint(local&(label==3)&solid,colour,.11,.14,.33,3)
    amount*=np.clip((gray.astype('f')-24)/43.,0,1)
    return ab,amount,kind


def condition(gray,ab,amount):
    """Synthesize hints for the VAE only. Unhinted pixels (including type) stay identical."""
    check(gray.ndim==2 and gray.dtype==np.uint8 and ab.shape==gray.shape+(2,) and
          gray.shape==amount.shape and np.isfinite(ab).all() and np.isfinite(amount).all()
          and np.min(amount)>=0 and np.max(amount)<=1)
    rgb=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
    lab=linear_lab(rgb)
    lab[:,:,1:]=ab
    # Leave room for non-neutral hues on paper whites. Do not lift ink.
    lab[:,:,0]=np.minimum(lab[:,:,0],100-.55*np.linalg.norm(ab,axis=2))
    proposal=cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)*255.
    blended=rgb+(proposal-rgb)*amount[...,None]
    return np.uint8(np.rint(blended).clip(0,255))
