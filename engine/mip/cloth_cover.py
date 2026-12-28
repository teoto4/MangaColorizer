"""Use a colour frontispiece only when a monochrome companion confirms its subject."""
import cv2
import numpy as np
from . import cloth_colour as col,cloth_memory as cm
from .wardrobe import check

VERSION='moss-cover-witness-1'


def colour_fraction(rgb):
    check(rgb.ndim==3 and rgb.shape[2]==3 and rgb.dtype==np.uint8)
    return float((np.ptp(rgb[::5,::5],axis=2)>24).mean())


def likeness(gray_a,gray_b,tokens_a,tokens_b):
    """High two-view agreement or abstention. Never warp a donor onto an unrelated drawing."""
    if gray_a.shape!=gray_b.shape or tokens_a.shape!=tokens_b.shape:
        return None
    samples=[cv2.resize(g,(144,186),interpolation=cv2.INTER_AREA).astype('f') for g in (gray_a,gray_b)]
    if min(t.std() for t in samples)<16:
        return None
    luminance=float(np.corrcoef(samples[0].ravel(),samples[1].ravel())[0,1])
    affinity=float(np.mean((tokens_a*tokens_b).sum(-1)))
    if not (luminance>.82 and affinity>.66):
        return None
    return dict(correlation=round(luminance,6),affinity=round(affinity,6))


def resolve(duo,heads,distances,links):
    """A colour sheet may lack a body mask. The matched monochrome twin must have one."""
    cover,copy=duo
    first=[j for j,r in enumerate(heads) if r['page']==cover and r['score']>=.42]
    second=[j for j,r in enumerate(heads) if r['page']==copy and r['score']>=.42]
    if len(first)!=1 or len(second)!=1:
        return None
    i,j=first[0],second[0]
    target=heads[j]
    link=links.get((copy,target['figure']))
    if not link or not target['figure'] or len({v[0] for v in link['votes'] if v[0]!=cover})<2:
        return None
    d=distances[:,i,j]
    if not (len(d)==4 and np.isfinite(d).all() and np.median(d)<.033 and max(d)<.061):
        return None
    if heads[i]['figure']:
        own=links.get((cover,heads[i]['figure']))
        if own and own['track']!=link['track']:
            return None
    return dict(track=link['track'],person=target['figure'],face=round(float(np.median(d)),6))


def swatches(rgb,cover_grid,gray_grid,owner,person):
    """Require two material votes. Ignore bright lettering, pure black and specular highlights."""
    check(person>0 and owner.ndim==2 and colour_fraction(rgb)>.12)
    shape=rgb.shape[:2][::-1]
    sub=(slice(2,None,4),slice(2,None,4))
    lab=col.linear_lab(rgb[sub])
    first=cm.choose(cv2.resize(cover_grid,shape)[sub],.18)[0]
    second=cm.choose(cv2.resize(gray_grid,shape)[sub],.14)[0]
    support=cv2.resize(owner,shape,interpolation=cv2.INTER_NEAREST_EXACT)[sub]==person
    l,a,b=cv2.split(lab)
    eligible=support&(first==second)&(np.hypot(a,b)<35)
    result={}
    for name,k,lo,hi in [('hair',2,19,49),('cloth',3,14,34),('lining',3,71,94)]:
        here=eligible&(first==k)&(l>lo)&(l<hi)
        n=int(here.sum())
        if n<max(180,.002*here.size):
            continue
        vals=lab[here,1:]
        peaks=col.peaks(vals)
        if peaks[0]['n']<.35*n or len(peaks)>1 and peaks[1]['n']>.82*peaks[0]['n']:
            continue
        tone=peaks[0]['ab']
        # A light shirt is separate from the jacket. A saturated title cannot supply its tint.
        if name=='lining' and np.linalg.norm(tone)>7:
            continue
        if name!='lining' and (np.linalg.norm(tone)>30 or np.linalg.norm(tone)<5):
            continue
        result[name]=dict(ab=tone,support=peaks[0]['n'],observed=n)
    return result


def cloth_vector(grid,tokens,owner,who,gray):
    check(who and grid.shape[:2]==tokens.shape[:2])
    lab=cm.choose(grid,.13)[0]
    o=cv2.resize(owner,lab.shape[::-1],interpolation=cv2.INTER_NEAREST_EXACT)
    light=cv2.resize(gray,lab.shape[::-1],interpolation=cv2.INTER_AREA)
    selected=(lab==3)&(o==who)&(light>25)
    if selected.sum()<9:
        return None
    v=tokens[selected].mean(0)
    return v/max(1.e-6,float(np.linalg.norm(v)))


def black_interiors(gray,grid):
    """Reserve ink and thin marks. Only large solid interiors can carry a blue-black tint."""
    mask=cm.choose(cv2.resize(grid,gray.shape[::-1]),.32)[0]==2
    mass=cv2.boxFilter((gray<=32).astype('f'),-1,(21,21))
    return mask&(gray<=23)&(mass>.92)


def visible_palette(gray,owner,labels,state,donor,similarities,solid=None):
    """Use only the current scan's existing masks. A known character may change clothing."""
    check(gray.shape==labels.shape and gray.ndim==2 and donor['track']>0)
    who=cv2.resize(owner,gray.shape[::-1],interpolation=cv2.INTER_NEAREST_EXACT)
    tones=donor['tones']
    regions=[]
    for person,arm in state.items():
        p=int(person)
        if arm.get('track')!=donor['track']:
            continue
        local=who==p
        if 'hair' in tones and arm.get('hair_proposal',255)<85:
            mask=local&(labels==2)&(gray<108)&(gray>23)
            if int(mask.sum())>=300:
                regions.append((mask,p,'hair',tones['hair']['ab']))
            if solid is not None:
                # This is a soft chroma constraint during sampling, never a lift of black ink.
                field=local&solid&(gray<=23)
                if int(field.sum())>=2400:
                    dark=[round(.4*t,3) for t in tones['hair']['ab']]
                    regions.append((field,p,'dark_hair',dark))
        affinity=similarities.get(p)
        if not (affinity and affinity>=.535 and arm['mode']=='cloth' and
                len({row[0] for row in arm.get('support',[])})>=2 and arm['strong']>=5):
            continue
        mask=local&(labels==3)&(gray>24)
        if mask.sum()<1300 or np.median(gray[mask])>172 or (gray[mask]<145).mean()<.24:
            continue
        # Leave intermediate folds to MOSS. Do not mix the lining with the jacket.
        for band,field in [('cloth',gray<185),('lining',gray>=214)]:
            if band not in tones:
                continue
            region=mask&field
            if int(region.sum())>=1200:
                regions.append((region,p,band,tones[band]['ab']))
    return regions
