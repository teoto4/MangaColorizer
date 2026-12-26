"""Repair a particular palette discontinuity inside one unbroken, owned surface.

A warm Context region can acquire a cold patch where a second parser
invented clothing. Previously recognised clothing is never eligible.
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import moss_light, surface_tint
from .runtime import digest


VERSION = 'skin-seam-2'


def _tone(image):
    return cv2.cvtColor(image,cv2.COLOR_RGB2LAB)[:,:,1:].astype('i2')-128


def _stop(stop):
    if stop():
        raise InterruptedError('Сверка границ остановлена.')


def _paths(gray,layout,job,lock):
    h,w = gray.shape
    panel = np.zeros_like(gray,'int16')
    def area(item):
        x,y,r,b = item['rect']
        return -(r-x)*(b-y)
    for key,entry in enumerate(sorted(layout['panels'],key=area),1):
        a,b,x,y = entry['rect']
        panel[b:y,a:x] = key
    text = lock.copy()
    for a,b,x,y in [*[p['rect'] for p in layout.get('texts',[])],*job['boxes'][1]]:
        text[b:y,a:x] = True
    span = 2*(1+int(round(min(h,w)/1200)))+1
    shape = np.ones((span,span),'uint8')
    inside = (panel>0)&(cv2.erode(panel,shape)==cv2.dilate(panel,shape))
    stroke = (gray<73)|((gray.astype('i2')+45<cv2.blur(gray,(15,15)))&(gray<138))
    barrier = cv2.morphologyEx(stroke.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),'uint8'))>0
    return inside & ~text & ~barrier & (gray>56)&(gray<254)


def _candidates(gray,prior,mat,valid,original,current):
    a,b = cv2.split(original)
    x,y = cv2.split(current)
    # A connection requires the earlier colour estimate to support skin along
    # the entire path. Known hair, other objects and lettering are barriers.
    path = (valid&(mat!=3)&(prior!=3)&(prior!=12)&(mat!=12)
            &(a>2)&(b>1)&(a<=43)&(b<34)&(b<1.6*a+8))
    healthy = ((prior==1)|(mat==1))&(x>2)&(y>4)&(x<=43)&(y<37)&(y<1.6*x+9)&(gray>75)&(gray<=249)
    contrast = (y<-5)&(x>-5)&(x<33)&(y>-32)&(b-y>14)
    n,ids,stats,_ = cv2.connectedComponentsWithStats(path.astype('uint8'),connectivity=4)
    area = np.maximum(stats[:,4],1)
    def count(value):
        totals = np.bincount(ids.ravel(),value.ravel(),minlength=n)
        totals[0] = 0
        return totals
    warm = count(healthy)
    seeds = count(contrast)
    first,second = count(prior==1),count(mat==1)
    cloth = count((prior==10)|(mat==10))
    use = ((warm>=540)&(warm>.46*area)&(seeds>210)&(seeds<.29*area)
           &(first+second>.66*area)&(second>=.52*area)&(cloth<.32*area)&(count(b)>5*area))
    for k in np.flatnonzero(use):
        x0,y0,w,h = map(int,stats[k,:4])
        rect = [x0,y0,x0+w,y0+h]
        crop = np.s_[y0:y0+h,x0:x0+w]
        region = ids[crop]==k
        yield rect,crop,region,healthy[crop]&region,contrast[crop]&region


def _local(region,healthy,candidate,before,current,prior,mat,owners,size,radius):
    _,codes,stats,_ = cv2.connectedComponentsWithStats(candidate.astype('uint8'),connectivity=8)
    cold = candidate&(stats[:,4]>=max(77.,.00005*size))[codes]
    n = int(cold.sum())
    if n<135:
        return
    # A page can start out as unlabelled or as recognised skin. Require a
    # conflict with a garment prediction either way. A cool reflection on an
    # otherwise intact skin mask is not grounds to discard the lighting.
    reassigned = cold & (mat==10)
    unknown = int((reassigned&(prior==0)).sum())
    known = int((reassigned&(prior==1)).sum())
    retained = cold & (prior==1) & (mat==1)
    if unknown < .46*n and not (known>=.20*n and unknown+known>=.33*n and retained.sum()>=.33*n):
        return
    distance = cv2.distanceTransform((~cold).astype('uint8'),cv2.DIST_L2,3)
    x,y = cv2.split(current)
    allowed = region&(distance<radius*.91)&(before[:,:,1]-y>3)&(y<11)&(x>-4)&(x<38)
    _,parts = cv2.connectedComponents(allowed.astype('uint8'),connectivity=4)
    allowed &= np.isin(parts,np.unique(parts[cold]))
    if (prior[allowed]==10).any():
        return
    # Resolve the surface from uncontested, warm pixels on the same side of
    # every line. A second owner anywhere inside the edit vetoes the edit.
    votes = owners[healthy]
    visible = votes[votes>0]
    if len(visible)<.55*len(votes):
        return
    counts = np.bincount(visible)
    slot = int(counts.argmax())
    if counts[slot]<.94*len(visible) or np.any((owners[allowed]!=slot)&(owners[allowed]!=0)):
        return
    if unknown < .46*n and ((owners==slot)&retained).sum()<.33*n:
        return
    near = healthy&(distance<radius*3.)
    reference = near if near.sum()>=410 else healthy
    first = np.median(before[reference],axis=0)
    last = np.median(current[reference],axis=0)
    return allowed,distance,first,last,dict(owner=slot,coverage=round(float(counts[slot]/len(votes)),4),
        cold=n,from_skin=known,from_unknown=unknown,reference=int(reference.sum()),
        context=first.tolist(),colour=last.tolist())


def _neighbours(base,current,healthy,mask,radius):
    # A local mean of surrounding skin, adjusted for the colour gradient that
    # already existed in Context. Samples must be in this connected region.
    size = 2*radius+1
    def total(field):
        return cv2.boxFilter(field.astype('f'),-1,(size,size),normalize=False,borderType=cv2.BORDER_CONSTANT)[mask]
    weight = (healthy&~mask).astype('f')
    count = total(weight)
    current_mean = total(current*weight[:,:,None])/np.maximum(1,count[:,None])
    base_mean = total(base*weight[:,:,None])/np.maximum(1,count[:,None])
    shift = np.clip(current_mean-base_mean,-12,12)
    estimate = .83*current_mean+.17*(base[mask]+shift)
    t = np.clip((count-25)/190,0,1)
    return np.clip(estimate,[4.,3.],[32.,25.]).astype('f'),t*t*(3-2*t)


def _transport(dst,luma,region,mask,distance,base,current,first,last,radius,healthy):
    earlier,old = base[mask].astype('f'),current[mask].astype('f')
    depth = cv2.distanceTransform(np.pad(region.astype('uint8'),1),cv2.DIST_L2,3)[1:-1,1:-1][mask]
    clip = lambda a:np.clip(a,0,1)
    edge = clip((depth+.45)/3.2)
    s = clip((distance[mask]-radius*.15)/(.76*radius))
    influence = clip((earlier[:,1]-old[:,1]-3)/8)*clip((10-old[:,1])/12)*edge*(1-s*s*(3-2*s))
    source = dst[mask]
    lab = cv2.cvtColor((source.astype('f')/255).reshape(-1,1,3),cv2.COLOR_RGB2LAB)[:,0]
    donor = np.float32(earlier+np.clip(last-first,-9.,9.))
    target = np.column_stack((old[:,0]*.63+np.clip(donor[:,0],5,28)*.37,
                              np.clip(donor[:,1]*.45,3.,10.)))
    near,factor = _neighbours(base,current,healthy,mask,radius)
    target += factor[:,None]*(near-target)
    local = clip((earlier[:,1]-old[:,1]-2)/6)*clip((13-old[:,1])/9)
    influence = np.maximum(influence,local*clip((depth+.85)/2.75)*(1-s*s*(3-2*s))*factor)
    lab[:,1:] += np.clip((target-old)*influence[:,None],[-13.,0],[13.,40.])
    rgb = cv2.cvtColor(lab[:,None],cv2.COLOR_LAB2RGB)[:,0]*255.
    return surface_tint.transport(dst,luma,mask,rgb-source)


def correct(gray,base,image,lock,prior,materials,owners,portraits,layout,job,stop=lambda:False):
    if (gray.dtype!=np.uint8 or gray.ndim!=2 or lock.dtype!=np.bool_ or
            any(t.shape!=gray.shape for t in (lock,prior,materials,owners)) or
            any(t.dtype!=np.uint8 or t.shape!=gray.shape+(3,) for t in (base,image))):
        raise ValueError('Несовместимые слои сверки контура.')
    if (job.get('personal_guidance',True) or job.get('config',{}).get('fix_memory',True)
            or job.get('config',{}).get('character_studio',True) or job.get('chapter',{}).get('approved')):
        raise ValueError('Сверка границ разрешена только в чистом режиме.')
    _stop(stop)
    report = dict(version=VERSION,status='no-conflict',code=digest(Path(__file__)),changed=0,actions=[])
    if not portraits or not owners.any():
        return image,report
    if owners.dtype!=np.uint8 or owners.max()>len(portraits):
        raise ValueError('Не совпали номера портретов.')
    if gray.size>16_000_000:
        return image,dict(report,status='size-limit')
    span = max(11,round(.024*min(gray.shape)))
    valid = _paths(gray,layout,job,lock)
    previous,current = _tone(base),_tone(image)
    output = image
    for rect,crop,region,healthy,candidate in _candidates(gray,prior,materials,valid,previous,current):
        _stop(stop)
        result = _local(region,healthy,candidate,previous[crop],current[crop],prior[crop],materials[crop],
                        owners[crop],gray.size,span)
        if not result:
            continue
        mask,distance,first,last,evidence = result
        if output is image:
            output = image.copy()
            luma = moss_light.luma(image)
        changed = _transport(output[crop],luma[crop],region,mask,distance,previous[crop],
                             current[crop],first,last,span,healthy)
        if changed:
            active = mask & np.any(output[crop]!=image[crop],axis=2)
            y,x = np.nonzero(active)
            a,b = rect[:2]
            target = [a+int(x.min()),b+int(y.min()),a+int(x.max())+1,b+int(y.max())+1]
            report['actions'].append(dict(**evidence,portrait=portraits[evidence['owner']-1]['id'],
                region=rect,rect=target,changed=changed,status='hypothesis'))
            report['changed'] += changed
    _stop(stop)
    if not report['changed']:
        return image,report
    if (not np.array_equal(output[lock],image[lock]) or not np.array_equal(moss_light.luma(output),luma)
            or int(np.count_nonzero(np.any(output!=image,axis=2)))!=report['changed']):
        raise ValueError('Изменились яркость, граница или защищённый штрих.')
    return output,dict(report,status='applied')


def refine(folder,gray,base,image,*args,**kwargs):
    output,report = correct(gray,base,image,*args,**kwargs)
    if output is not image:
        path = folder/'seams'
        path.mkdir()
        original = path/'prior.png'
        Image.fromarray(image).save(original)
        selection = path/'changes.png'
        Image.fromarray(np.uint8(np.any(output!=image,axis=2))*255).save(selection)
        report.update(prior=digest(original),mask=digest(selection))
    return output,report
