"""Local pigment evidence in the drawing when both generators miss a surface."""
import cv2
import numpy as np

from . import fusion_prior as prior, fusion_materials as mat, moss_light as ml
from .press_light import exact


def anatomy_seeds(gray,image,moss,fg,blocked,seg,hair):
    r,g,b=cv2.split(image.astype('f'))
    allowed=(gray>52)&(fg>.74)&~blocked&(hair==0)&~np.isin(seg,[3,4,5,6,7,8,9,10]).any(0)
    cold=((b>r+5)&(b>g+12))|((g>r+3)&(g>b+15))|((g>r+12)&(b>r+12))
    warm=prior.skin_support(moss)&prior.skin_support(image)&allowed
    return allowed&cold&(gray>64)&(r+g+b>130),warm,allowed


def surroundings(seed,support):
    size=min(seed.shape)
    for props,area in prior.groups(seed,8):
        if not max(175,.00042*seed.size)<props['count']<.065*seed.size:
            continue
        x,t,r,b=props['rect']
        w,h=r-x,b-t
        if min(w,h)<.031*size or max(w,h)>min(w,h)*3.95:
            continue
        scale=round(min(.08*size,max(18,np.sqrt(props['count'])*.54)))
        l,u=max(0,x-scale),max(0,t-scale)
        sl=np.s_[u:b+scale,l:r+scale]
        src=area[sl]
        distance=cv2.distanceTransform((~src).astype('uint8'),cv2.DIST_L2,5)
        ring=(distance>.20*scale)&(distance<scale)
        around=ring&support[sl]
        if around.sum()<64:
            continue
        y,x=np.nonzero(src)
        cy,cx=np.mean(y),np.mean(x)
        dy,dx=np.nonzero(ring)
        idx=((np.arctan2(dy-cy,dx-cx)+np.pi)*(12/(2*np.pi))).astype(int)%12
        counts=np.bincount(idx,minlength=12)
        good=np.bincount(idx,weights=around[dy,dx],minlength=12)
        strength=around.sum()/ring.sum()
        arcs=int((good>.37*np.maximum(counts,14)).sum())
        props.update(share=round(float(strength),4),arcs=arcs,origin=[l,u],radius=scale,
                     centroid=[l+round(cx),u+round(cy)],ratio=round(float(src.sum()/(w*h)),4))
        yield props,sl,src,around,distance

FLUID=('cum','saliva','pee','dripping','splashing','ejaculation','wet','tears','cum_in_mouth',
       'pussy_juice','milk','water','drooling','cum_on_body','cum_on_face','cumdrip','excessive_cum')
GUARD=('blood','jewelry','tentacles','glowing','tattoo','body_paint','blue_hair','green_hair',
       'purple_hair','monster','colored_skin','blue_skin','green_skin','no_humans')
EXTRA=('gaping','spread_pussy','ass_focus')


class Inspector(prior.LocalReader):
    def __init__(self,root):
        super().__init__(root)
        import csv
        import json
        from pathlib import Path
        from .runtime import local, digest
        path=root/prior.traits.REGISTRY
        labels=json.loads(path.read_text(encoding='utf-8-sig'))['labels']['name']
        location=local(root/'models/context',Path(labels))
        if digest(location)!=self.proof['labels']:
            raise ValueError('Label vocabulary changed')
        with location.open(encoding='utf-8-sig',newline='') as rows:
            self.reader.index.update({z['name']:i for i,z in enumerate(csv.DictReader(rows))
                                      if z['name'] in FLUID+GUARD+EXTRA})


def common(tags,keys):
    return max(min(tag.get(k,0) for tag in tags) for k in keys)


def candidate(region):
    return (region['arcs']>=7 and region['share']>=.45 and region['ratio']>.14)


def classify(region,tags,current,reference):
    if max(prior.peak(t,GUARD+prior.TEXTILE) for t in tags)>.48:
        return None
    detail=common(tags,prior.DETAIL)
    if detail<.32:
        return None
    r,g,b=mat.med(current)
    mr,mg,mb=mat.med(reference)
    if (region['share']>.78 and region['arcs']>=10 and region['ratio']>.20 and
            detail>.56 and r>92 and b>r+8 and b>g+18 and mb>mr+5 and mb>mg+12):
        return 'surrounding'
    if (g>r+4 and g>b+8 and np.ptp([mr,mg,mb])<21 and
            common(tags,FLUID)>.4 and max(prior.peak(t,('pee','blood','water')) for t in tags)<.32):
        if min(mr,mg,mb)>183 and np.mean(np.min(reference,axis=1)>179)>.59:
            return 'neutral-film'
    return None


def restore(gray,image,moss,fg,blocked,seg,hair,reader):
    seed,support,allowed=anatomy_seeds(gray,image,moss,fg,blocked,seg,hair)
    out=image.copy()
    touched=np.zeros_like(gray,'uint8')
    proposals=[]
    for region,sl,src,around,distance in surroundings(seed,support):
        if not candidate(region):
            continue
        boxes=[prior.window(gray.shape,region['centroid'],z) for z in (.32,.48)]
        scores=[reader(gray,box) for box in boxes]
        shown=image[sl]
        other=moss[sl]
        role=classify(region,scores,shown[src],other[src])
        item=dict(region,boxes=boxes,scores=scores,role=role,status='hypothesis',changed=0)
        proposals.append(item)
        if not role:
            continue
        pigment=mat.pigment(shown)
        r,g,b=cv2.split(pigment)
        reach=1-mat.ramp(distance,region['radius']*.13,region['radius']*.48)
        if role=='surrounding':
            # Sample only this drawing's adjacent skin. A blank or a dark line never sets hue.
            nearby=mat.pigment(shown[around])
            hue=mat.med(nearby)
            if np.ptp(hue)<15 or hue[0]<8:
                continue
            # Resolve the full light-to-shadow transition around the contour.
            # Stop at neighbouring warm pigment and black ink.
            confidence=mat.ramp(b-r,-.91*np.ptp(hue),-10)*mat.ramp(b-g,-17,4)
            amount=confidence*reach
            # Keep chromatic relief with a slightly rosier version of the same pigment.
            rose=mat.pigment(np.float32([1,-.38,.22]))
            spread=np.ptp(hue)
            richness=mat.ramp(b-g,5,60)
            target=hue*(.78+.23*richness[...,None])+rose*(spread*.35*richness[...,None])
            item['sample']=[round(float(k),3) for k in hue]
            label=1
        else:
            target=mat.pigment(other)
            grn=mat.ramp(g-r,0,9)*mat.ramp(g-b,2,12)
            pale=1-mat.ramp(np.ptp(target,axis=2),18,38)
            amount=grn*reach*pale
            label=2
        amount*=allowed[sl]*mat.ramp(gray[sl].astype('f'),52,72)
        mask=(amount>.025)&(touched[sl]==0)
        if (mask&src).sum()<.62*src.sum():
            item['veto']='partial'
            continue
        source=pigment[mask]
        mix=source+(target[mask]-source)*amount[mask,None]
        lum=ml.luma(shown)[mask,None]
        out[sl][mask]=exact(ml.gamut_map(lum,mix[:,None,:]),lum)[:,0]
        changed=mask&np.any(out[sl]!=shown,axis=2)
        touched[sl][changed]=label
        item['changed']=int(changed.sum())
    if (touched[blocked|(gray<=52)].any() or not np.array_equal(ml.luma(image),ml.luma(out))):
        raise ValueError('Local colour adjustment damaged the drawing')
    return out,touched,proposals


def broad(gray,image,donor,body,locked):
    """Fill an uncoloured bright surface when registration rejected the second donor.

    Only compare distributions. No pixels, facial features, or edges from the rejected
    donor are projected onto the drawing. This path can change broad luminance.
    """
    if donor.shape!=image.shape:
        return image, []
    luma=ml.luma(image)
    neutral=(np.ptp(image,axis=2)<19)&(luma>239)
    support=(body>.90)&~locked&(gray>80)
    skin=prior.skin_support(donor)
    own=prior.skin_support(image)
    out=image.copy()
    actions=[]
    for group,core in prior.groups(support&neutral):
        size=group['count']
        if size<.022*gray.size or size>.19*gray.size or np.mean(skin[core])<.84:
            continue
        x,t,r,b=group['rect']
        if min(r-x,b-t)<.15*min(gray.shape):
            continue
        dist=cv2.distanceTransform((~core).astype('uint8'),cv2.DIST_L2,5)
        edge=(dist>0)&(dist<.065*min(gray.shape))&(body>.76)&~locked
        if (edge&own).sum()<.085*size:
            continue
        sample=mat.med(mat.pigment(image[edge&own]))
        suggested=mat.med(mat.pigment(donor[core&skin]))
        if np.ptp(sample)<30 or sample@suggested<.95*np.linalg.norm(sample)*np.linalg.norm(suggested):
            continue
        # The neighbour supplies the base hue. Thin screentones retain the original contrast.
        base=.85*sample+.15*suggested
        radius=min(gray.shape)*.072
        reach=1-mat.ramp(dist,radius*.14,radius)
        exposure=mat.ramp(luma,182,242)*(1-mat.ramp(np.ptp(image,axis=2).astype('f'),15,60))
        power=reach*exposure*mat.ramp(body,.80,.98)*mat.ramp(gray.astype('f'),62,160)
        mask=(power>.02)&~locked
        raw=luma[mask]
        local=mat.pigment(image[mask])
        fade=mat.ramp(np.nonzero(mask)[0].astype('f'),t,b)
        gain=power[mask]*(.62+.26*fade)
        mix=local+(base-local)*gain[:,None]
        target=np.minimum(raw,255-np.maximum(0,mix.max(1)))-gain*(8+10*fade)
        y=np.rint(target.clip(0,255))[:,None]
        out[mask]=exact(ml.gamut_map(y,mix[:,None,:]),y)[:,0]
        actions.append(dict(group,status='hypothesis',role='broad',sample=base.tolist(),
                            agreement=round(float(skin[core].mean()),5)))

    if actions:
        from . import press_edges
        original=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
        ref=press_edges.geometry(gray,original,original)
        frozen=(image==out).all(2)|locked
        before=ml.luma(image)
        y,steps=press_edges.project(ref,before,ml.luma(out),frozen,lambda:False)
        if press_edges.blocked(ref,y).any():
            return image,[]
        live=(~frozen)&(y!=ml.luma(out))
        if live.any():
            shift=y[live,None]
            tone=mat.pigment(out[live])
            out[live]=exact(ml.gamut_map(shift,tone[:,None,:]),shift)[:,0]
        if np.any(out[frozen]!=image[frozen]):
            raise ValueError('Correction escaped the accepted mask')
    return out,actions
