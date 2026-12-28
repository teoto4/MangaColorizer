"""Read repeated appearance colours on labelled references of exactly one volume."""
from itertools import combinations
import cv2
import numpy as np
from . import wardrobe as w,cloth_cast as cast,cloth_colour as color,cloth_memory as cm

VERSION='moss-appearance-library-1'


def portrait(gray,owner,tokens,votes,heads,colour=None):
    """Character features always use greyscale. RGB, when present, supplies only colour samples."""
    parts={}
    per=cv2.resize(owner,votes.shape[:2][::-1],interpolation=cv2.INTER_NEAREST_EXACT)
    light=cv2.resize(gray,votes.shape[:2][::-1],interpolation=cv2.INTER_AREA)
    label,_=cm.choose(votes,.13)
    if colour is not None:
        w.check(colour.shape==(*gray.shape,3))
        # Retain white within a visible owner's garment. Otherwise only its shadows survive.
        lab=color.linear_lab(colour)[2::4,2::4]
        kind,_=cm.choose(cv2.resize(votes,gray.shape[::-1])[2::4,2::4],.15)
        local=cv2.resize(owner,gray.shape[::-1],interpolation=cv2.INTER_NEAREST_EXACT)[2::4,2::4]
    for row in heads:
        who=row['figure']
        if not who:
            continue
        for category in (1,2,3):
            selected=(per==who)&(label==category)&(light>18)&(light<251)
            count=int(selected.sum())
            if count<5:
                continue
            vec=tokens[selected].mean(0)
            vec/=max(float(np.linalg.norm(vec)),1.e-6)
            info=dict(count=count,gray=int(np.median(light[selected])),vector=vec)
            if colour is not None:
                area=(local==who)&(kind==category)&(lab[:,:,0]>9)
                if category!=3:
                    area&=lab[:,:,0]<97
                if area.sum()<90:
                    continue
                values=lab[area]
                med=np.median(values,axis=0)
                spread=float(np.median(np.linalg.norm(values[:,1:]-med[1:],axis=-1)))
                # With clipped whites, <= percentile can select the entire shirt.
                count_low=max(1,int(len(values)*.38))
                by_light=np.argsort(values[:,0],kind='stable')
                shadow=np.median(values[by_light[:count_low]],axis=0)
                info.update(lab=med,shadow=shadow,spread=spread)
            parts[(who,category)]=info
    return parts


def consensus(query,entries):
    """Use a coherent set of direct matches, at most one vote per reference page."""
    candidates=[]
    for page,other in entries:
        similarity=float(query['vector']@other['vector'])
        if similarity<.51 or other['spread']>16 or abs(query['gray']-other['gray'])>97:
            continue
        score=similarity-.0013*abs(query['gray']-other['gray'])-.004*min(11,other['spread'])
        candidates.append((score,page,other))
    unique={}
    for score,page,record in sorted(candidates,key=lambda v:-v[0]):
        if page not in unique:
            unique[page]=(score,page,record)
    candidates=list(unique.values())[:7]
    if len(candidates)<2:
        return None
    tones=np.stack([r['lab'][1:] for _,_,r in candidates])
    dist=np.linalg.norm(tones[:,None]-tones[None,:],axis=2)
    eligible=[]
    for n in range(2,min(len(candidates),5)+1):
        for group in combinations(range(len(candidates)),n):
            if dist[np.ix_(group,group)].max()>8:
                continue
            score=float(np.mean([candidates[j][0] for j in group]))+.025*n
            if score>.58:
                eligible.append((score,group))
    if not eligible:
        return None
    eligible.sort(reverse=True)
    score,ids=eligible[0]
    for other,key in eligible[1:]:
        if other<score-.026:
            break
        if not set(ids)&set(key) and np.linalg.norm(np.median(tones[list(key)],0)-np.median(tones[list(ids)],0))>9:
            return None
    lab=np.median([candidates[j][2]['lab'] for j in ids],axis=0)
    shade=np.median([candidates[j][2]['shadow'] for j in ids],axis=0)
    return dict(ab=[round(float(t),3) for t in lab[1:]],light=round(float(lab[0]),2),
                shade=[round(float(t),3) for t in shade[1:]],shade_light=round(float(shade[0]),2),
                supporting=[candidates[j][1] for j in ids],score=round(score,5))


def link(training,current,distances,people):
    """All candidates must have a direct identity vote. Never match different volumes."""
    w.check(training and current['book'] and all(row['book']==current['book'] and
            row['id']!=current['id'] for row in training) and
            len({row['id'] for row in training})==len(training))
    links=cast.anchors(people,distances)
    result={}
    for (who,k),query in current['parts'].items():
        actor=links.get((len(training),who))
        if not actor:
            continue
        donors=[]
        for j,row in enumerate(training):
            for (p,material),record in row['parts'].items():
                if material==k and links.get((j,p),{}).get('track')==actor['track']:
                    donors.append((row['id'],record))
        choice=consensus(query,donors)
        if choice:
            result[who,k]=dict(choice,track=actor['track'])
    return result


def make_guides(gray,grid,tokens,owners,heads,proposals):
    """Only hint current visible interiors. A coat reference cannot introduce a garment."""
    geometry=cast.inspect(gray,owners,tokens,grid,heads)
    votes,ids,stats,interior=color.components(gray,grid)
    label,margin=cm.choose(votes,.15)
    per=cv2.resize(owners,gray.shape[::-1],interpolation=cv2.INTER_NEAREST_EXACT)
    ab=np.zeros((*gray.shape,2),np.float32)
    strength=np.zeros_like(gray,'f')
    applied=np.zeros_like(gray)
    colours=[]
    for (who,k),proposal in proposals.items():
        state=geometry.get(who)
        if not state or (k==3 and state['mode']!='cloth'):
            continue
        mask=(per==who)&(label==k)&interior&(gray>25)
        if np.count_nonzero(mask)<max(88,.003*gray.size) or len(colours)>=254:
            continue
        # The tone is an anchor, not a reconstruction of shadows.
        tone=np.float32(proposal['ab'])
        if k==1 and (tone[0]<0 or tone[1]<-1 or np.linalg.norm(tone)>23):
            continue
        if k==3 and proposal['light']-proposal['shade_light']>6:
            samples=gray[mask].astype('f')
            lo,hi=np.percentile(samples,[20,75])
            fraction=np.clip((hi-samples)/max(38.,hi-lo),0.,1.)
            ab[mask]=tone+(np.float32(proposal['shade'])-tone)*fraction[:,None]
        else:
            ab[mask]=tone
        amount={1:.12,2:.28,3:.37}[k]
        strength[mask]=np.clip((margin[mask]-.12)/.16,.0,1.)*amount
        idx=len(colours)+1
        applied[mask]=idx
        colours.append(dict(proposal,key=idx,material=w.LABELS[k],person=who,pixels=int(mask.sum())))
    return color.condition(gray,ab,strength),applied,colours
