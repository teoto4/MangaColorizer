"""Context mode. Independent material hypotheses and run-local palette tracks.

All masks in this module are inference results, never confirmed annotations.
The only persistent colour inputs are installed model weights.
"""
import json
import time

import cv2
import numpy as np
from PIL import Image

import semantic
from . import context_backends as back
from .runtime import digest

VERSION = 'context-2.1'
SKIN, HAIR, CLOTH, OBJECT = 1, 3, 10, 12


def ab(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:,:,1:].astype('f')-128


def smooth(a, sigma):
    return cv2.GaussianBlur(a.astype('f'), (0,0), sigma)


def norm(x):
    return np.sqrt(np.sum(x*x,axis=-1))


def lerp(a,b,w):
    return a+(b-a)*w[:,:,None]


def skin_colour(x):
    a,b = x[:,:,0],x[:,:,1]
    return (a>0)&(b>1)&(a<42)&(b<43)&(a<2.8*b+3)&(b<4*a+11)


def source_labels(analysis):
    regions = analysis['graph']['regions']
    lookup = np.zeros(1+max((r['label'] for r in regions),default=0),'uint8')
    types = dict(skin=SKIN, hair=HAIR, cloth=CLOTH, object=OBJECT)
    for r in regions:
        lookup[r['label']] = types.get(r['material'],0)
    return lookup[analysis['labels']]


def materials(source, original, donor, matte, open_view=None, colour_vote=None):
    """Treat the matte as a vote. Refuse skin on known objects and ambiguous fabric."""
    labels = source.copy()
    skin1 = skin_colour(original)
    skin2 = skin_colour(donor)
    both = skin1 & skin2
    solid = source == OBJECT
    if matte is not None:
        rgb,trust = matte
        red,green,blue = rgb.astype('f').transpose(2,0,1)
        valid = trust>.42
        body = valid & (green>np.maximum(red,blue)+35) & (green>80)
        hair = valid & (np.minimum(red,blue)>green+35)
        cloth = valid & (blue>np.maximum(red,green)+35)
        near = smooth((source==SKIN).astype('f'),5)>.15
        # A sleeve and fingers may share one connected label in the grayscale parser.
        labels[body & (skin2 | (skin1 & near)) & (source!=HAIR)] = SKIN
        labels[hair & (source!=SKIN) & ~both] = HAIR
        labels[cloth & ~skin2 & (source!=HAIR) & (source!=SKIN)] = CLOTH
        labels[(source==CLOTH) & (body | near) & both] = SKIN
        # The same skin region can be missing in the parser and split by a fold in the matte.
        labels[(labels==0) & both & (body | cloth | near)] = SKIN
        labels[(source==CLOTH) & cloth & both & ~near] = 0
        if colour_vote is not None:
            live_skin = (colour_vote==1)|(colour_vote==2)
            cool = (original[:,:,1]<-6) | (donor[:,:,1]<-5)
            # A cloth-coloured draft by itself cannot turn a hand into a sleeve.
            labels[cloth & (cool | (colour_vote==CLOTH)) & ~live_skin] = CLOTH
            labels[live_skin & (skin1 | skin2) & ~hair] = SKIN
            labels[cloth & cool & (colour_vote==CLOTH) & ~near] = CLOTH
            labels[(colour_vote==HAIR) & hair & ~both] = HAIR
            labels[body & (skin1|skin2) & (colour_vote!=HAIR)] = SKIN
            # A fold can split a surface in two parsers. Require the registered
            # donor to continue the same colour into a connected, supported patch.
            a,b = smooth(donor,2.4).transpose(2,0,1)
            warm = (a>0)&(b>7)&(a<b*1.14+1)&(a<20)&valid&~hair&~solid
            connected = component_at(warm, warm & (labels==SKIN) & both, 120)
            pale = smooth(norm(original),6)<19.5
            labels[connected & pale & (original[:,:,0]>-6) & (body|cloth)] = SKIN
            neutral = (np.abs(a)<5)&(b<=3)&(b>-14)&valid&~hair&~solid
            sleeve = component_at(neutral,neutral & cloth,110)
            labels[sleeve & (cloth | (body & (colour_vote==11))) & ~live_skin] = CLOTH
            labels[cloth & neutral & (smooth(sleeve,6)>.36)] = CLOTH
    if open_view is not None:
        soft,conf = open_view
        vote = skin_colour(soft) & (conf>.56)
        labels[vote & skin2 & (source!=HAIR)] = SKIN
        labels[vote & (donor[:,:,1]>4) & (donor[:,:,0]>-4) & (source==0)] = SKIN
        labels[(labels==SKIN) & ~vote & ~skin2 & (source!=SKIN)] = 0
        # Without a visible face do not assign an owner. Two disagreeing
        # character colours are weaker evidence than two matching boundaries.
        opposite = (donor[:,:,0]<-4)&(soft[:,:,1]<-1)&(norm(soft)>3)
        labels[opposite & ~vote & (conf>.68)] = HAIR
        labels[(labels==CLOTH) & (source==0) & (skin2 | vote)] = 0
    labels[solid] = OBJECT
    return labels


def component_at(mask, seed, minimum):
    """Keep connected components with a reliable interior in this appearance."""
    count, indices, areas, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'),8)
    sizes = np.bincount(indices[seed],minlength=count)
    keep = (sizes>=minimum) & (sizes>=.09*areas[:,4])
    keep[0] = False
    return keep[indices]


def assign_people(gray, labels, analysis, lock):
    """Only propagate through a single appearance, never through an overlap."""
    owners = analysis['owners'].copy()
    old = source_labels(analysis)
    owners[(labels!=old) | (labels==0) | lock] = 0
    panels = {p['id']:p['rect'] for p in analysis['graph']['panels']}
    claims = np.zeros_like(owners)
    for owner,person in analysis['people'].items():
        rect = panels[person['panel']]
        l,t,r,b = person['face']
        w,h = r-l,b-t
        x,y,u,v = rect
        iy,ix = np.ogrid[y:v,x:u]
        within = ((ix-(l+r)/2)/max(w,1))**2 + ((iy-(t+b)/2)/max(h,1))**2
        crop = lambda a: semantic.crop(a,rect)
        existing = crop(owners)==owner
        proposed = existing.copy()
        for kind in (SKIN,HAIR,CLOTH):
            candidate = (crop(labels)==kind)&~crop(lock)
            anchor = existing.copy()
            if kind==SKIN:
                anchor |= (ix>=l)&(ix<r)&(iy>=t)&(iy<b)
            elif kind==HAIR:
                anchor |= (within<=1.05)&(iy<b)
            else:
                anchor |= (iy>b)&(iy<b+1.6*h)&(np.abs(ix-(l+r)*.5)<w)
            proposed |= component_at(candidate,anchor&candidate,22)
        section = crop(claims)
        section[proposed] = np.where(section[proposed]==0,owner,-1)
    owners[claims>0] = claims[claims>0]
    owners[claims<0] = 0
    return owners


def panel_masks(shape, panels):
    """Nearest interior wins overlaps. Never grade an entire page from a single insert."""
    cover = np.zeros(shape,np.int16)
    depth = np.full(shape,-np.inf,np.float32)
    for i,p in enumerate(panels,1):
        l,t,r,b = p['rect']
        iy,ix = np.ogrid[t:b,l:r]
        score = np.minimum(np.minimum(ix-l,r-1-ix),np.minimum(iy-t,b-1-iy))
        score = score/max(1,min(b-t,r-l))
        take = score>depth[t:b,l:r]
        cover[t:b,l:r][take] = i
        depth[t:b,l:r][take] = score[take]
    return cover


def check_coverage(shape,panels):
    """A small inset alone is not enough evidence for whole-page colour transfer."""
    cover = np.zeros(shape,np.uint8)
    for panel in panels:
        semantic.crop(cover,panel['rect'])[:] = 1
    ratio = float(cover.mean())
    if ratio<1/3:
        raise ValueError(f'Панели покрывают только {ratio:.1%} страницы. Недостаточно данных.')
    return ratio


def palette(gray, colour, labels, owners, analysis, routes, state, lock):
    """Store pre-correction observations, grouped by track, segment, garment and light."""
    panels = analysis['graph']['panels']
    index = {p['id']:i for i,p in enumerate(panels)}
    people = analysis['people']
    actions = []
    output = colour.copy()
    for pid,person in sorted(people.items(), key=lambda p:index[p[1]['panel']]):
        if not person['automatic']:
            continue
        i = index[person['panel']]
        route = routes[i]
        panel = panels[i]['rect']
        l,t,r,b = person['face']
        width,height = r-l,b-t
        x,y,u,v = panel
        iy,ix = np.ogrid[y:v,x:u]
        cut = lambda a: semantic.crop(a,panel)
        g = cut(gray)
        for material in [HAIR,CLOTH,SKIN]:
            mask = (cut(owners)==pid)&(cut(labels)==material)&~cut(lock)
            if material==CLOTH:
                # The upper garment is sampled well above the waist. A shirt and trousers
                # often have a single parser ID. Do not shift trousers, shadows or lapels.
                mask &= (iy>t) & (iy<b+2.55*height) & (np.abs(ix-.5*(l+r))<1.85*width)
            if material==SKIN:
                mask &= (iy>=t)&(iy<=b)&(ix>=l)&(ix<=r)
            core = mask & (g>65) & (g<244)
            if core.sum()<80:
                continue
            raw = cut(colour)
            mid = np.median(raw[core],axis=0)
            scatter = float(np.median(norm(raw[core]-mid)))
            if scatter>15 or (material==CLOTH and np.linalg.norm(mid)>44):
                continue
            token = (route['segment'],route['light'],person['identity'],material)
            if material==CLOTH:
                token += (person.get('outfit',''),)
            entry = dict(owner=pid,track=person['identity'],panel=i,material=material,
                         measured=mid.tolist(),pixels=int(core.sum()),scatter=round(scatter,2))
            actions.append(entry)
            if token not in state:
                if material!=HAIR or core.sum()>240:
                    state[token] = mid.copy()
                    entry['anchor'] = True
                continue
            target = state[token]
            distance = np.linalg.norm(mid-target)
            if distance<1.5 or (material==CLOTH and distance>31):
                continue
            if material==SKIN and distance>16:
                continue
            entry['target'] = target.tolist()
            delta = target-mid
            if material==HAIR:
                # Retain shine. Let low-chroma ink remain neutral.
                scale = norm(raw)/max(5,np.linalg.norm(mid))
                proposal = lerp(raw, np.clip(scale[:,:,None],.14,1.22)*target,
                                np.minimum(1,norm(raw)/6))
                strength = .91
            else:
                proposal = raw + delta*min(1,(17 if material==CLOTH else 7)/max(distance,.1))
                strength = .83
            support = np.clip((g.astype('f')-52)/48,0,1)
            if material==CLOTH:
                support *= np.clip((28-norm(raw-mid))/11,0,1)
            alpha = mask*smooth(mask,1.6)*strength*support
            view = cut(output)
            view[:] = lerp(view,proposal,alpha)
            entry['corrected'] = int((alpha>.2).sum())
    return output,actions


def retain_chroma(page, blended, lock, labels):
    """Keep vivid pigments when the blended hue stays close to the original."""
    n,m = norm(page),norm(blended)
    same = np.clip((np.sum(page*blended,axis=2)/np.maximum(1,n*m)-.75)*4,0,1)
    support = np.clip((n-7)/14,0,1)*np.clip((m-4)/8,0,1)
    fade = np.clip(n/np.maximum(1,m)-1,0,1)
    vote = np.where(labels==SKIN,.17,np.where(labels==HAIR,.38,.55))
    strength = smooth(vote*same*support*fade,1.8)
    strength[lock] = 0
    return blended*(1+strength[:,:,None])


def canonical(precise, donor, labels, alternate, lock):
    """Select chroma only, suppress saturated artifacts in otherwise neutral regions."""
    page = ab(precise)
    other, trust = donor
    candidate = ab(other)
    hair, garment = labels==HAIR, labels==CLOTH
    human = labels==SKIN
    # In unlabelled surroundings prefer the source when geometry is uncertain.
    weight = np.full(labels.shape,.56,'f')
    weight[hair] = .34
    weight[garment] = .51
    weight[human] = .82
    weight[labels==OBJECT] = .20
    natural = skin_colour(candidate)
    weight[human & ~natural & skin_colour(page)] = .12
    weight[human & natural & ~skin_colour(page)] = .93
    # A vivid shirt is a better garment cue than a skin-coloured hallucination.
    weight[garment & natural & (page[:,:,1]<-6)] = .09
    weight[garment & (norm(candidate)<12) & (page[:,:,0]>5)] = .94
    gain = smooth(weight,1.3)*trust
    blended = lerp(page, candidate, gain)
    if alternate is not None:
        # Open pages can contain almost no recognizable portraits. A second
        # independent diffusion colour field is useful even without identity.
        neutral, reliability = alternate
        agree = skin_colour(neutral) & natural
        weight = np.full(labels.shape,.54,'f')
        weight[(labels==OBJECT)|hair] = .83
        weight[agree] = .49
        weight[(norm(page)>23)&(norm(neutral)<8)] = .79
        # Do not let an invented hue dominate a low-confidence object.
        twin = lerp(candidate,neutral,reliability*weight)
        use = np.maximum(trust,reliability)*.92
        blended = lerp(page,lerp(neutral,twin,trust),use)
    # Retain grayscale lettering and small black-and-white effects. Full
    # protection of the original ink, boxes and annotations is applied last.
    achromatic = np.clip((norm(page)-1)/5,0,1)
    exception = (human | hair | garment) & (norm(candidate)<36)
    strength = np.where(exception,1,achromatic)
    blended = lerp(page,blended,strength)
    blended[lock] = page[lock]
    if alternate is None:
        return retain_chroma(page,blended,lock,labels)
    return blended


def lighting(gray, colour, labels, panels, routes, lock):
    cover = panel_masks(gray.shape,panels)
    gain = np.zeros_like(gray,'f')
    for index,(p,route) in enumerate(zip(panels,routes),1):
        if route['light']!='night':
            continue
        band = cover==index
        dist = cv2.distanceTransform(np.pad(band.astype('uint8'),1),cv2.DIST_L2,3)[1:-1,1:-1]
        alpha = np.minimum(1,dist[band]/max(9,min(gray.shape)*.018))
        # A nearby portrait lit by the very same scene should not change
        # hue just because a window lies outside its frame.
        strength = np.where(np.isin(labels[band],[SKIN,HAIR,CLOTH]),.72,route['strength'])
        gain[band] = alpha*strength
    gain *= np.clip((gray.astype('f')-33)/52,0,1)*np.clip((251-gray.astype('f'))/52,0,1)
    gain *= np.where(labels==SKIN, .32, np.where(labels==HAIR, .57, 1.))
    gain *= np.clip(norm(colour)/6,.24,1)
    gain[lock] = 0
    return lerp(colour, .88*colour+np.array([.5,-9.5],'f'),gain)


def rebuild(precise, chroma, gray, lock):
    """Actual source strokes and luminance from Precise, never a new face or glyph."""
    from .color_engine import project
    lab = cv2.cvtColor(precise,cv2.COLOR_RGB2LAB)
    lab[:,:,1:] = np.rint(chroma+128).clip(0,255).astype('uint8')
    y = cv2.cvtColor(precise,cv2.COLOR_RGB2GRAY).astype('f')
    converted = cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)
    result = project(converted,y)
    keep = lock | (gray<=32) | (norm(ab(precise)-chroma)<.65)
    result[keep] = precise[keep]
    return result


def refine(gray, precise, job, analysis, candidates, routes, state, *,
           directory=None,stop=lambda:False):
    from . import color_engine as ce
    lock = ce.protected(gray,job)|ce.lettering(gray,job)
    if 'panelpainter' not in candidates or 'matte' not in candidates:
        raise ValueError('Insufficient material evidence')
    support = candidates.get('sana')
    alternate = None if support is None else (ab(support[0]),support[1])
    donor = candidates['panelpainter']
    original = ab(precise)
    reference = ab(donor[0])
    trusted = donor[1]>.40
    labels = materials(source_labels(analysis),original,reference,candidates['matte'],alternate,
                       analysis.get('colour_vote'))
    labels[~trusted | lock] = 0
    queries,overrides = [],[]
    if directory is not None:
        from .context_gaps import inspect
        queries,overrides = inspect(gray,labels,analysis['graph']['panels'],lock,
                                    donor,directory,stop)
    owners = assign_people(gray,labels,analysis,lock)
    base = canonical(precise,donor,labels,alternate,lock)
    for cut,alpha,target in overrides:
        base[cut] = lerp(base[cut],target,alpha)
    before = state.copy()
    planned,actions = palette(gray,base,labels,owners,analysis,routes,state,lock)
    panels = analysis['graph']['panels']
    graded = lighting(gray,planned,labels,panels,routes,lock)
    result = rebuild(precise,graded,gray,lock)
    review = list(panels)
    if not any(list(p['rect'])==[0,0,gray.shape[1],gray.shape[0]] for p in panels):
        review.append(dict(id='whole-page',rect=[0,0,gray.shape[1],gray.shape[0]]))
    checks = ce.validate(gray,precise,result,lock,review,'precise')
    if any(p['fallback'] for p in checks):
        state.clear()
        state.update(before)
        for panel,item in zip(review,checks):
            if item['fallback']:
                semantic.crop(owners,panel['rect'])[:] = 0
                semantic.crop(labels,panel['rect'])[:] = 0
    info = dict(version=VERSION,tracks=actions,light=routes,checks=checks,gaps=queries,
                changes=int(np.any(result!=precise,axis=2).sum()),
                mask_counts={str(n):int((labels==n).sum()) for n in (SKIN,HAIR,CLOTH,OBJECT)},
                owner_pixels=int((owners>0).sum()))
    return result,labels,owners,info


def publish(root, folder, gray, precise, job, analysis, context, stop):
    """Commit palette observations only after all masks and checks are persisted."""
    from . import context_scene
    if job['config'].get('personal_guidance',True) or job.get('color_generator','flux')!='flux':
        raise ValueError('Context requires a clean FLUX job')
    directory = folder/'context'
    directory.mkdir()
    panels = analysis['graph']['panels']
    coverage = check_coverage(gray.shape,panels)
    start = time.perf_counter()
    cache = context.context_files
    manifest = root/'Config/context-weights.json'
    back.weights(root, ('pp','q4','mm','te','4s','vae'), cache)
    scene_error = None
    try:
        evidence = context_scene.cues(root,gray,panels,cache,stop)
        routes = context_scene.decide(evidence,context.context_light)
    except InterruptedError:
        raise
    except Exception as exc:
        scene_error = str(exc)
        routes = [dict(light='unknown',strength=0.,cue='unavailable',segment=0) for _ in panels]
    candidates,audit = back.proposals(root,gray,job,directory,cache,stop,
                                      include_sana=len(panels)==1 and not analysis['people'])
    (directory/'models.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
    if stop():
        raise InterruptedError('Context pass stopped')
    state = context.context_tracks.copy() if scene_error is None else {}
    result,labels,owners,info = refine(gray,precise,job,analysis,candidates,routes,state,
                                      directory=directory,stop=stop)
    hashes = {}
    for key,arr in [('materials',labels),('owners',owners.astype('uint16'))]:
        path = directory/(key+'.png')
        Image.fromarray(arr).save(path)
        hashes[key] = digest(path)
    # Recognition of inked materials is useful for comparisons and character
    # tracking. This layer must never lift an edit lock in Context or in Fix.
    try:
        from . import material_evidence, color_engine
        exclude = color_engine.lettering(gray,job)
        for box in job['boxes'][1]:
            semantic.crop(exclude,box)[:] = True
        recognized = material_evidence.recognize(gray,labels,candidates['matte'],exclude)
        path = directory/'recognition.png'
        Image.fromarray(recognized).save(path)
        hashes['recognition'] = digest(path)
    except Exception as exc:
        info['recognition_warning'] = str(exc)
    info.update(models=audit,scene_error=scene_error,manifest=digest(manifest),coverage=coverage,
                masks=hashes,seconds=round(time.perf_counter()-start,3),seed=job['config']['seed'])
    (directory/'context.json').write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False),
                                         encoding='utf8')
    last = routes[-1]
    context.context_light = None if scene_error else last
    context.context_tracks = {k:v for k,v in state.items() if k[:2]==(last['segment'],last['light'])}
    return result,info
