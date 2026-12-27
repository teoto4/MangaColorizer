"""Reconcile local fabric colour only when the drawing and a second view agree."""
import cv2
import numpy as np
from . import fusion_materials as mat, moss_light as ml


def patch_rows(rows,figure):
    for r in rows:
        if (r['figure']!=figure or r['area']<750 or r['purity']<.92 or r['support']<.86
            or r['head']>.43 or r['hair']>.05 or (r['crown']>.07 and r['cloth']<.9) or r['skin']>.06
            or r['warm'][0]>.16 or not 85<r['mono']<208 or not 7<=mat.chroma(r['moss'])<40):
            continue
        yield r


def views(report,page,observations):
    """A direct match per figure. Never use a candidate as another anchor."""
    for who,refs in report['palettes'].items():
        if not refs.get('fabric',{}).get('local'):
            continue
        a=int(who)
        src=[r for r in patch_rows(observations,a) if r['cloth']>.76]
        if len(src)<2:
            continue
        for match in report['links'][who]:
            b=match['figure']
            if match['page']!=page or match['distance']>.060 or a==b:
                continue
            if 'fabric' in report['palettes'].get(str(b),{}):
                continue
            dest=[]
            for r in patch_rows(observations,b):
                if any(abs(s['mono']-r['mono'])<=5 and mat.hue(s['moss'],r['moss'])>.88
                       and abs(mat.chroma(s['moss'])-mat.chroma(r['moss']))<10 for s in src):
                    dest.append(r)
            if len(dest)>=2 and sum(r['area'] for r in dest)>=3000:
                yield a,b,src,dest


def reconcile(gray,base,current,fg,locked,seg,ids,mask,pairs):
    """Add missing chroma without relighting. Preserve every pre-existing correction."""
    candidates=[]
    y=ml.luma(current)
    for a,b,src,dest in pairs:
        sample=np.isin(ids,[s['zone'] for s in src])&(mask==2)
        if int(sample.sum())<3500:
            continue
        start=mat.med(mat.pigment(base[sample]))
        goal=mat.med(mat.pigment(current[sample]))
        if mat.chroma(goal)<mat.chroma(start)+11 or mat.hue(start,goal)<.61:
            continue
        core=np.isin(ids,[s['zone'] for s in dest])&(mask==0)&~locked&(fg>.86)&(gray>72)
        core&=~np.isin(seg,[1,2,4,5,6,7,8,9]).any(0)&~(seg==3).all(0)
        if int(core.sum())<.78*sum(s['area'] for s in dest):
            continue
        now=mat.med(mat.pigment(current[core]))
        if (np.linalg.norm(start-now)>11 or mat.hue(now,goal)<.68 or
            mat.chroma(goal)-mat.chroma(now)<10 or
            np.linalg.norm(goal-now)<np.linalg.norm(start-now)+7):
            continue
        region=cv2.morphologyEx(core.astype('uint8'),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))>0
        region&=(fg>.8)&(mask==0)&~locked&(gray>52)
        region&=~np.isin(seg,[1,2,4,5,6,7,8,9]).any(0)&~(seg==3).all(0)
        hue=mat.pigment(current[region])
        shift=goal-now
        factor=min(.79,21/max(1,np.linalg.norm(shift)))
        limit=mat.ramp(gray[region].astype('f'),52,121)*(1-mat.ramp(y[region],182,244))
        # Preserve black lines, highlights and different materials at an occlusion.
        w=np.clip((hue@goal)/np.maximum(1.,np.linalg.norm(hue,axis=1)*np.linalg.norm(goal)),0,1)
        tint=hue+shift*(factor*mat.ramp(w,.34,.72)*limit)[:,None]
        # exact() expects a two-dimensional grid even when the region is a list of samples.
        value=y[region][:,None]
        out=mat.exact(ml.gamut_map(value,tint[:,None]),value)[:,0]
        after=mat.med(mat.pigment(out))
        if np.linalg.norm(after-goal)>max(7.5,np.linalg.norm(start-now)+1.5):
            continue
        candidates.append((region,out,dict(source=a,target=b,zones=[s['zone'] for s in dest],
            before=now.tolist(),after=after.tolist(),anchor=goal.tolist(),status='hypothesis')))
    if not candidates:
        return current,[]
    count=np.sum([r for r,_,_ in candidates],axis=0)
    result=current.copy()
    decisions=[]
    for region,out,proof in candidates:
        if (count[region]>1).any():
            continue
        result[region]=out
        decisions.append(proof)
    return result,decisions
