"""Second, opt-in colour compositor. No generated coordinate is a source coordinate."""
from collections import defaultdict
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

import materials
import registration
import semantic as vision
from . import color_panels, color_sources as evidence, understanding
from .runtime import digest

VERSION='color-engine-2.0'
MODES=('legacy','precise','artistic','context','moss','moss_plus','moss_direct')
CONTEXT_MODES=('context','moss','moss_plus')
GENERATORS=('flux','color-unet')


def options(cfg,mode=None,generator=None):
    if mode is None:
        mode=cfg.get('color_engine','legacy')
    if mode=='moss_direct':
        if (cfg.get('personal_guidance',True) or cfg.get('fix_memory',False) or
                cfg.get('format')!='PNG' or cfg.get('mode')!='chapter' or generator not in (None,'moss')):
            raise ValueError('MOSS Direct требует чистого режима, PNG и генератора MOSS.')
        return mode,'moss'
    if generator is None:
        generator=cfg.get('color_generator','flux')
    if mode not in MODES or generator not in GENERATORS:
        raise ValueError('Unknown color engine or generator')
    if mode=='legacy':
        return 'legacy','flux'
    if mode=='moss_plus' and cfg.get('fix_memory',True):
        raise ValueError('MOSS+ не использует историю Fix.')
    if mode in CONTEXT_MODES and (cfg.get('personal_guidance',True) or generator!='flux'):
        raise ValueError('Context и MOSS требуют автоматического режима и FLUX.')
    if cfg.get('mode')!='chapter' or not cfg.get('chapter_review'):
        raise ValueError('Color Engine 2.0 requires chapter and chapter_review')
    return mode,generator


def protected(gray,job):
    lock=materials.guarded(registration.protect_text(gray,job['boxes']),job['chapter'])
    for patch in job.get('review',{}).get('patches',[]):
        vision.crop(lock,patch['rect'])[:]=True
    return lock


def lettering(gray,job):
    mask=np.zeros_like(gray,bool)
    for r in job['boxes'][1]:
        g=vision.crop(gray,r)
        if not g.size or g.size>.08*gray.size or (g>=235).mean()<.56:
            continue
        near=cv2.dilate((g<105).astype('uint8'),np.ones((5,5),np.uint8))
        vision.crop(mask,r)[:]|=(near>0)|(g>=235)
    return mask


def appearance_map(graph,labels,observations,claims):
    """Split a connected region across independent claims, abstaining at overlaps."""
    owners=np.zeros_like(labels,np.int32)
    people={}
    by_id={}
    for i,appearance in enumerate(graph['appearances'],1):
        person=observations.get(tuple(appearance['face']))
        if person is None:
            continue
        by_id[appearance['id']]=i
        people[i]=dict(person,appearance=appearance['id'],panel=appearance['panel'])
    # Build a vote map for each material. Never extend a claim into another panel.
    for kind,field in understanding.OWNER_MATERIAL.items():
        votes=np.zeros_like(labels,np.int32)
        for i,person in people.items():
            masks=claims.get(person['appearance'])
            if masks is None:
                continue
            dst=vision.crop(votes,masks['rect'])
            mask=masks[field].copy()
            if kind=='skin':
                x,y=masks['rect'][:2]
                l,t,r,b=person['face']
                mask[max(0,t-y):max(0,b-y),max(0,l-x):max(0,r-x)]=True
            dst[mask]=np.where(dst[mask]==0,i,-1)
        for region in graph['regions']:
            if region['material']!=kind:
                continue
            rect=region['rect']
            use=vision.crop(labels,rect)==region['label']
            dst=vision.crop(owners,rect)
            picked=by_id.get(region['owner'],0)
            if region.get('owner_status')=='confirmed':
                dst[use]=picked
                continue
            if region['agreement']<.45:
                continue
            view=vision.crop(votes,rect)
            for i in np.unique(view[use]):
                if i>0 and people[i]['panel']==region['panel']:
                    dst[use&(view==i)]=i
    return owners,people


def analyze(gray,rgb,job,record,root,context,repo=None):
    start=time.perf_counter()
    temp,observations,notes=evidence.prepare(gray,job,root,context.refs,repo)
    panels=job.get('color_panels') or color_panels.plan(gray,job)
    claims={}
    colour_vote=np.zeros_like(gray) if job.get('color_engine') in CONTEXT_MODES else None
    graph,labels=understanding.analyze(gray,rgb,temp,record/'understanding',panels=panels,claim_sink=claims,
                                       colour_vote=colour_vote)
    scope=Path(job['source']).resolve().parent.relative_to((root/'input').resolve())
    work='input/'+scope.as_posix().casefold()
    if job['config'].get('personal_guidance',True) is True:
        live=understanding.decisions(root,dict(job,understanding=dict(work=work)),graph)
    else:
        live=graph
    owners,people=appearance_map(live,labels,observations,claims)
    return dict(graph=graph,live=live,labels=labels,people=people,owners=owners,colour_vote=colour_vote,
                notes=notes,seconds=time.perf_counter()-start)


def plan_regions(gray,rgb,job,analysis,context,lock):
    """Plan colour before composition. One vote per *other* panel, independent of pixel count."""
    context.begin(job)
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    local=defaultdict(list)
    anchors={}
    todo=[]
    lighting={p['id']:evidence.light(p,job) for p in analysis['graph']['panels']}
    for r in analysis['live']['regions']:
        kind=r['material']
        if kind not in understanding.OWNER_MATERIAL:
            continue
        box=r['rect']
        label=vision.crop(analysis['labels'],box)==r['label']
        own=vision.crop(analysis['owners'],box)
        g=vision.crop(gray,box)
        free=label&~vision.crop(lock,box)&(g>38)
        for owner in np.unique(own[free]):
            if owner<=0:
                continue
            owner=int(owner)
            use=free&(own==owner)
            sample=use&(g>56)&(g<248)
            if sample.sum()<65:
                sample=use
            if sample.sum()<65:
                continue
            color=vision.crop(lab,box)[sample,1:].astype('f')-128
            mid=np.median(color,axis=0)
            scatter=float(np.median(np.linalg.norm(color-mid,axis=1)))
            person=analysis['people'][owner]
            light=lighting[r['panel']]
            key=evidence.key_for(person,kind,light)
            token=job['source_hash'],r['panel']
            if (not person['automatic'] and light!='unknown' and kind in ('hair','skin')
                    and person['palette']):
                anchors[key]=json.dumps([person['revision'],evidence.outfit_key(person),person['palette']],sort_keys=True)
            entry=dict(owner=owner,label=r['label'],region=r['id'],panel=r['panel'],material=kind,
                       rect=box,light=light,ab=mid.tolist(),pixels=int(use.sum()),accepted=False,
                       agreement=r['agreement'],spread=round(scatter,2),confirmed=r.get('owner_status')=='confirmed')
            if scatter<12 and r['agreement']>=.72 and np.linalg.norm(mid)>=4 and sample.sum()>=240:
                local[key].append((token,mid.tolist()))
            todo.append((entry,key,token,person['palette'].get(kind)))
    # Carry an original observation, never the recoloured result. Only use
    # this rule for clearly conflicting hair on a strongly matched pair.
    paired=defaultdict(list)
    order={p['id']:p['reading_order'] for p in analysis['graph']['panels']}
    for entry,key,token,explicit in todo:
        person=analysis['people'][entry['owner']]
        if (person.get('paired') and entry['material']=='hair' and not explicit
                and entry['pixels']>=900 and entry['spread']<17 and entry['agreement']>=.68):
            paired[key].append((entry,token))
    for key,matches in paired.items():
        if len({token for _,token in matches})!=2:
            continue
        first,token=min(matches,key=lambda v:(order[v[0]['panel']],-v[0]['pixels']))
        later=max((r for r,t in matches if t!=token),key=lambda r:r['pixels'])
        if np.linalg.norm(np.array(first['ab'])-later['ab'])<24:
            continue
        context.tracks[key]=dict(ab=first['ab'],origin='matched-view',source=list(token))
    plan=[]
    for entry,key,token,explicit in todo:
        peer=context.target(key,token,local,anchors.get(key))
        if peer:
            entry['neighbors']=peer
        same=context.tracks.get(key)
        if same and (same['source']==list(token) or entry['agreement']<.62 or
                     np.linalg.norm(np.array(same['ab'])-entry['ab'])<16):
            same=None
        target=explicit or same or peer
        if target:
            entry['target']=target
        plan.append(entry)
    return plan,local,anchors


def lit(ab,light):
    target=np.array(ab,'f')
    if light=='night':
        return .84*target+np.array([1,-7],'f')
    if light=='sunset':
        return .92*target+np.array([3,5],'f')
    return target


def matched_hair(gray,lab,out,targets,lock,analysis,row,goal):
    """Map the strand hue including its highlights, inside one verified frame."""
    box=row['rect']
    frame=next(p['rect'] for p in analysis['graph']['panels'] if p['id']==row['panel'])
    l,t,r,b=frame
    pad=min(24,max(3,round(.055*(box[2]-box[0]))))
    bounds=[max(l,box[0]-pad),max(t,box[1]-pad),min(r,box[2]+pad),min(b,box[3]+pad)]
    def cut(arr):
        return vision.crop(arr,bounds)
    labels=cut(analysis['labels'])
    owners=cut(analysis['owners'])
    core=(labels==row['label'])&(owners==row['owner'])
    g=cut(gray)
    free=~cut(lock)&(g>32)&(cut(targets)==0)
    current=cut(lab)[:,:,1:].astype('f')-128
    mid=np.array(row['ab'],'f')
    chroma=np.linalg.norm(current,axis=2)
    strength=max(1,np.linalg.norm(mid))
    cosine=(current*mid).sum(2)/np.maximum(chroma*strength,1)
    # Only grow the same continuous colour in the narrow fringe of a split
    # hair/balloon mask. Do not cross ink, lettering, skin, clothing or people.
    fringe=[r['label'] for r in analysis['live']['regions'] if r['panel']==row['panel']
            and r['material']=='accessory' and r['agreement']<.92 and not r['owner']]
    allowed=free&(owners==0)&np.isin(labels,[0,row['label'],*fringe])
    reach=allowed&(chroma>12)&(cosine>.72)&(g>55)&(g<241)
    grown=(core&free&(chroma>8)&(cosine>.50)).astype('uint8')
    for _ in range(pad):
        grown|=cv2.dilate(grown,np.ones((3,3),np.uint8))&reach
    # A specular strand may be more cyan than the midtone it touches.
    # Only bridge a few pixels of a bright edge, never dark line work.
    bright=allowed&(chroma>14)&(cosine>.42)&(g>145)&(g<241)
    for _ in range(min(7,pad)):
        grown|=cv2.dilate(grown,np.ones((3,3),np.uint8))&bright
    use=(core&free)|(grown>0)
    alpha=np.clip((g.astype('f')-32)/25,0,1)*np.clip((cosine+.08)*2.1,0,1)*np.minimum(1,chroma/9)
    # Preserve the value and local saturation variation of individual strands.
    scale=np.clip(chroma/strength,.16,1.10)*np.clip((268-g.astype('f'))/72,.32,1)
    correction=goal*scale[:,:,None]-current
    update=np.rint(current+128+correction*alpha[:,:,None]*.96).clip(0,255).astype('uint8')
    changed=use&np.any(update!=cut(lab)[:,:,1:],axis=2)
    if changed.sum()>=30:
        cut(out)[:,:,1:][changed]=update[changed]
        cut(targets)[changed]=row['label']
        row.update(accepted=True,changed=int(changed.sum()),fringe=int((changed&~core).sum()),
                   bounds=bounds,delta=(update[changed].astype('f')-128-current[changed]).mean(0).tolist())


def apply_regions(gray,rgb,lock,analysis,planned):
    """Transport a bounded chromatic residual and retain local halftones and shading."""
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    out=lab.copy()
    targets=np.zeros_like(gray,np.uint16)
    for row in planned:
        if 'target' not in row:
            continue
        target=row['target']
        # Neighbours have already been observed under this lighting.
        # The 2.2 pass already graded the scene. Reserve a small reflected
        # component, without applying the full night/sunset transform twice.
        kind=row['material']
        base=np.array(target['ab'],'f')
        reflection=lit(base,row['light'])-base
        reflected=0 if target['origin'] in ('panel-consensus','matched-view') else (.52 if kind=='cloth' else .17)
        goal=base+reflected*reflection
        diff=goal-row['ab']
        norm=np.linalg.norm(diff)
        if norm<1 or (row['spread']>23 and not row['confirmed']):
            continue
        soft=target['origin'] in ('panel-consensus','portrait-sample')
        if soft and norm>28:
            continue
        if target['origin']=='matched-view':
            matched_hair(gray,lab,out,targets,lock,analysis,row,goal)
            continue
        limit=9 if soft else (15 if kind=='skin' else 26)
        weight=.48 if soft else (.78 if kind=='cloth' else .65)
        delta=diff*min(weight,limit/max(1,norm))
        r=row['rect']
        use=((vision.crop(analysis['labels'],r)==row['label'])&
             (vision.crop(analysis['owners'],r)==row['owner'])&~vision.crop(lock,r))
        dist=cv2.distanceTransform(np.pad(use.astype('uint8'),1),cv2.DIST_L2,3)[1:-1,1:-1]
        g=vision.crop(gray,r).astype('f')
        alpha=np.minimum(1,dist/3)*np.clip((g-35)/38,0,1)
        ab=vision.crop(lab,r)[:,:,1:].astype('f')
        # Preserve lips, embroidery and other colour accents within a broad region.
        deviation=np.linalg.norm(ab-128-row['ab'],axis=2)
        alpha*=np.clip((38-deviation)/18,0,1)
        # A constant correction for blue shadows turns neutral highlights yellow.
        correction=delta
        if not soft and kind in ('skin','hair'):
            # A broad skin mask can contain a flushed cheek and pale skin.
            # Do not push an already correct pixel past the intended hue.
            local=goal-(ab-128)
            correction=.70*delta+.30*np.clip(local,-8,8)
            dot=(correction*local).sum(2)
            alpha*=np.clip(dot/np.maximum((correction*correction).sum(2),1),0,1)
        if kind=='cloth' and np.linalg.norm(target['ab'])<=4 and target['origin']!='panel-consensus':
            correction=(goal-(ab-128))*.60
            correction*=np.minimum(1,limit/np.maximum(np.linalg.norm(correction,axis=2),1))[:,:,None]
        update=np.rint(ab+correction*alpha[:,:,None]).clip(0,255).astype('uint8')
        changed=use&np.any(update!=ab,axis=2)
        if changed.sum()<30:
            continue
        vision.crop(out,r)[:,:,1:][changed]=update[changed]
        vision.crop(targets,r)[changed]=row['label']
        row.update(accepted=True,delta=np.broadcast_to(correction,ab.shape)[changed].mean(0).tolist(),
                   changed=int(changed.sum()))
    result=rgb.copy()
    result[targets!=0]=cv2.cvtColor(out,cv2.COLOR_LAB2RGB)[targets!=0]
    return result,targets

def panel_pass(gray,rgb,job,analysis,lock,stop):
    """Use a second colour model on small independent crops. Reject incompatible hue changes."""
    import paint
    layout=analysis['graph']['panels']
    done=[r['rect'] for r in job['chapter'].get('details',[]) if r.get('accepted')]
    choices=[]
    for panel in layout:
        r=panel['rect']
        if min(r[2]-r[0],r[3]-r[1])<80:
            continue
        if panel['legacy'] is not None and vision.area(r)>.16*gray.size:
            continue
        if vision.area(r)>.32*gray.size or any(color_panels.iou(r,b)>.80 for b in done):
            continue
        choices.append(panel)
    choices.sort(key=lambda p:(p['legacy'] is not None,vision.area(p['rect'])))
    out=rgb.copy()
    net=None
    checks=[]
    for p in choices[:min(4,max(0,int(job['config'].get('detail_panels',3))))]:
        if stop():
            break
        r=p['rect']
        current=vision.crop(out,r)
        g=vision.crop(gray,r)
        valid=(g>54)&(g<248)&~vision.crop(lock,r)
        for other in layout:
            if other['id']==p['id']:
                continue
            l,t,u,v=other['rect']
            if vision.intersection(r,other['rect']):
                valid[max(0,t-r[1]):v-r[1],max(0,l-r[0]):u-r[0]]=False
        if valid.sum()<250:
            continue
        row=dict(panel=p['id'],rect=r,model='color-unet',accepted=False)
        checks.append(row)
        try:
            if net is None:
                net=vision.session('color',False)
            raw=paint.quick(g,net)
            match=registration.match_score(g,raw)
            row['geometry']=match
            if match<.78:
                continue
            raw=cv2.resize(raw,g.shape[::-1],interpolation=cv2.INTER_CUBIC)
            before=cv2.cvtColor(current,cv2.COLOR_RGB2LAB)
            ref=cv2.cvtColor(raw,cv2.COLOR_RGB2LAB)
            ab=before[:,:,1:].astype('f')-128
            other=ref[:,:,1:].astype('f')-128
            strength=np.linalg.norm(ab,axis=2)
            norm=np.linalg.norm(other,axis=2)
            cos=(ab*other).sum(2)/np.maximum(strength*norm,1)
            agree=valid&(cos>.75)&(norm>5)&(strength>3)&(np.linalg.norm(ab-other,axis=2)<19)
            if agree.sum()<max(120,.025*valid.sum()):
                continue
            # Transfer fine variation, never the second generator's choice of identity.
            diff=other-cv2.GaussianBlur(other,(0,0),3.2)
            gain=np.minimum(1,cv2.distanceTransform(np.pad(agree.astype('uint8'),1),cv2.DIST_L2,3)[1:-1,1:-1]/3)
            extra=(.45*diff+.13*(other-ab)).clip(-5,5)
            new=before.copy()
            new[:,:,1:]=np.rint(ab+128+extra*gain[:,:,None]).clip(0,255).astype('uint8')
            use=np.any(new!=before,axis=2)&agree
            if use.sum()<55:
                continue
            current[use]=cv2.cvtColor(new,cv2.COLOR_LAB2RGB)[use]
            row.update(accepted=True,pixels=int(use.sum()))
        except (OSError,ValueError,RuntimeError,cv2.error) as exc:
            row['reason']=str(exc)[:160]
    return out,checks


def project(rgb,y):
    """Recover a chosen luminance by scaling chroma only as far as the sRGB gamut allows."""
    shade=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f')
    delta=rgb.astype('f')-shade[:,:,None]
    reach=np.minimum((255-y)/np.maximum(1,delta.max(2)),y/np.maximum(1,-delta.min(2)))
    gain=np.minimum(1,reach)
    return np.rint(y[:,:,None]+gain[:,:,None]*delta).clip(0,255).astype('uint8')


def compose(gray,rgb,original,raw,lock,text,mode):
    """Keep high-frequency line detail from the scan. Use only smooth illumination from the draft."""
    if mode not in ('precise','artistic'):
        raise ValueError('Invalid colour composition mode')
    g=gray.astype('f')
    base=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f')
    move=base-g
    if mode=='precise':
        # Leave headroom for colour on white skin and clouds. True white cannot carry chroma.
        adjustment=np.clip(move*.62,-15,6)
    else:
        adjustment=np.clip(move*.75,-19,8)
        shade=cv2.cvtColor(raw,cv2.COLOR_RGB2GRAY)
        size=gray.shape[::-1]
        delta=cv2.resize(shade,size,interpolation=cv2.INTER_CUBIC).astype('f')-g
        valid=((~lock)&(g>52)).astype('f')
        sigma=max(2.5,min(gray.shape)/154.)
        detail=cv2.GaussianBlur(valid*np.clip(delta,-62,32),(0,0),sigma)
        mass=cv2.GaussianBlur(valid,(0,0),sigma)
        shade=detail/np.maximum(mass,.18)
        # A local tone residual provides volume. Stop before it can recreate a generated contour.
        broad=cv2.GaussianBlur(shade,(0,0),sigma*2.7)
        illumination=np.clip(.10*shade+.31*(shade-broad),-12,9)
        adjustment+=illumination*np.clip((g-40)/88,0,1)*np.minimum(mass*1.6,1)
        adjustment=np.clip(adjustment,-29,13)
    # Keep narrow dark strokes locked to the original, including non-black ink.
    ridge=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((5,5),np.uint8))
    stroke=np.clip((ridge.astype('f')-26)/80,0,1)
    adjustment*=1-.93*stroke
    # A saturated garment can only carry its chroma below paper white. Allow
    # an existing smooth value shift, without lifting a line away from the scan.
    sat=(rgb.max(2).astype('f')-rgb.min(2))/255.
    retain=np.clip((sat-.20)*2.1,0,1)*np.clip((-move-9)/20,0,1)*(1-stroke)
    adjustment+=retain*(move-adjustment)
    y=np.rint(g+adjustment).clip(0,255)
    output=project(rgb,y)
    output[text]=gray[text,None]
    output[lock]=original[lock]
    return output


def respect_keep(gray,original,result,job):
    """Keep the exact protected interior. Avoid painting its rectangular outline."""
    zones=[r['rect'] for r in job['chapter'].get('guide',{}).get('areas',[]) if r['kind']=='keep']
    zones.extend(r['rect'] for r in job.get('review',{}).get('patches',[]))
    if not zones:
        return
    field=np.ones_like(gray,'uint8')
    for r in zones:
        vision.crop(field,r)[:]=0
    dist=cv2.distanceTransform(field,cv2.DIST_L2,3)
    t=np.minimum(1,dist/max(16,.065*min(gray.shape)))
    use=t<1
    weight=(t[use]**2*(3-2*t[use]))[:,None]
    result[use]=np.rint((1-weight)*original[use]+weight*result[use]).astype('uint8')


def validate(gray,original,candidate,lock,panels,mode):
    if candidate.shape!=original.shape or candidate.dtype!=np.uint8:
        raise ValueError('Invalid candidate image')
    if not np.array_equal(candidate[lock],original[lock]):
        raise ValueError('Protected pixels changed')
    if np.any(candidate[gray<=32]!=gray[gray<=32,None]):
        raise ValueError('Original ink changed')
    checks=[]
    for panel in panels:
        r=panel['rect']
        source=vision.crop(gray,r)
        before=vision.crop(original,r)
        new=vision.crop(candidate,r)
        err=cv2.absdiff(cv2.cvtColor(new,cv2.COLOR_RGB2GRAY),source)
        prior=registration.match_score(source,before)
        current=registration.match_score(source,new)
        failed=(current<prior-.009 or (mode=='precise' and float(err.mean())>15.5))
        checks.append(dict(panel=panel['id'],source_match=prior,candidate_match=current,
                           fallback=bool(failed)))
    for p,test in zip(panels,checks):
        if test['fallback']:
            vision.crop(candidate,p['rect'])[:]=vision.crop(original,p['rect'])
    return checks


def render(gray,original,raw,job,analysis,context,mode,*,stop=lambda:False,second=True):
    lock=protected(gray,job)
    text=lettering(gray,job)&~lock
    planned,local,anchors=plan_regions(gray,original,job,analysis,context,lock|text)
    rgb,semantic=apply_regions(gray,original,lock|text,analysis,planned)
    checks=[]
    if second and job.get('color_generator','flux')!='color-unet':
        rgb,checks=panel_pass(gray,rgb,job,analysis,lock|text|(semantic>0),stop)
    if stop():
        raise InterruptedError('Color pass stopped')
    result=compose(gray,rgb,original,raw,lock,text,mode)
    if mode=='artistic':
        # Keep low-frequency light off small lettering and its antialiased edge.
        boxes=np.zeros_like(gray,'uint8')
        for r in job['boxes'][1]:
            if vision.area(r)<.10*gray.size:
                vision.crop(boxes,r)[:]=1
        if boxes.any():
            near=cv2.GaussianBlur(boxes.astype('f'),(0,0),4)
            use=(near>.01)&~lock&~text
            alpha=near[use,None]*.85
            precise=project(rgb,np.rint(gray.astype('f')+.45*(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f')-gray)))
            result[use]=np.rint(alpha*precise[use]+(1-alpha)*result[use]).astype('uint8')
    respect_keep(gray,original,result,job)
    geometry=validate(gray,original,result,lock,analysis['graph']['panels'],mode)
    for p,test in zip(analysis['graph']['panels'],geometry):
        if test['fallback']:
            vision.crop(semantic,p['rect'])[:]=0
    changed=np.any(result!=original,axis=2)
    if np.any(changed&lock):
        raise ValueError('Changed outside colour permissions')
    context.remember(local,anchors)
    uncertain=[]
    for r in analysis['live']['regions']:
        if r['material'] not in understanding.OWNER_MATERIAL or r['pixels']<max(500,.002*gray.size):
            continue
        if r.get('owner_status')=='confirmed':
            continue
        identified=sum(p['pixels'] for p in planned if p['region']==r['id'])
        if identified<.25*r['pixels']:
            uncertain.append(dict(label=r['label'],material=r['material'],rect=r['rect'],
                                  reason='material-disagreement' if r['agreement']<.45 else 'unassigned'))
    report=dict(version=VERSION,mode=mode,generator=job.get('color_generator','flux'),
                page=job['source_hash'],people=analysis['people'],regions=planned,
                checks=geometry,details=checks,notes=analysis['notes'],uncertain=uncertain,
                locked=int(lock.sum()),changed=int(changed.sum()),ink_errors=0,
                accepted=sum(1 for t in planned if t.get('accepted')),
                people_pixels=int((analysis['owners']!=0).sum()),
                semantic_pixels=int((semantic!=0).sum()),
                extra_letter_pixels=int(text.sum()))
    return result,semantic,report


def publish_pass(gray,draft,job,record,root,context,stop):
    """Apply a candidate before publishing, retaining the exact 2.2 rendering for recovery."""
    folder=record/'color-engine'
    folder.mkdir()
    Image.fromarray(draft).save(folder/'legacy.png')
    if digest(Path(job['source']))!=job['source_hash']:
        raise ValueError('Source changed before colour planning')
    analysis=analyze(gray,draft,job,record,root,context)
    if stop():
        raise InterruptedError('Color pass stopped')
    with Image.open(record/'color.png') as im:
        raw=np.array(im.convert('RGB'))
    extra=job['color_engine'] in CONTEXT_MODES
    mode='precise' if extra else job['color_engine']
    result,semantic,report=render(gray,draft,raw,job,analysis,context,mode,stop=stop)
    if extra:
        from . import context_color
        Image.fromarray(result).save(folder/'precise.png')
        report['precise_sha256']=digest(folder/'precise.png')
        report['requested_mode']=job['color_engine']
        try:
            result,details=context_color.publish(root,folder,gray,result,job,analysis,context,stop)
            report.update(context=details,mode='context',version=context_color.VERSION,
                          changed=int(np.any(result!=draft,axis=2).sum()))
        except Exception as exc:
            # Even a late stop keeps the completed Precise page.
            report['context_fallback']=str(exc)
            context.context_tracks.clear()
            context.context_light=None
            print('Сохраняю Precise · Context недоступен',exc,flush=True)
        if job['color_engine'] in ('moss','moss_plus'):
            try:
                from . import moss_color
                result,details=moss_color.publish(root,folder,gray,result,job,analysis,context,stop,report)
                report.update(moss=details,mode='moss',version=moss_color.VERSION,
                              changed=int(np.any(result!=draft,axis=2).sum()))
                if report.get('moss_plus'):
                    report.update(mode='moss_plus',version=report['moss_plus']['version'])
            except Exception as exc:
                context.moss_history.clear()
                context.pigments=None
                report['moss_fallback']=str(exc)
                print('Сохраняю',report['mode'],'· MOSS недоступен',exc,flush=True)
    report['legacy_sha256']=digest(folder/'legacy.png')
    report['raw_sha256']=digest(record/'color.png')
    Image.fromarray(semantic).save(folder/'targets.png')
    Image.fromarray(analysis['owners'].astype('uint16')).save(folder/'owners.png')
    report['targets_sha256']=digest(folder/'targets.png')
    report['owners_sha256']=digest(folder/'owners.png')
    (folder/'plan.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    job['color_pass']={k:v for k,v in report.items() if k not in ('people','regions')}
    err=cv2.absdiff(cv2.cvtColor(result,cv2.COLOR_RGB2GRAY),gray)
    job.update(mean_luma_error=float(err.mean()),changed_over_24=int((err>24).sum()),ink_errors=0)
    return result,analysis
