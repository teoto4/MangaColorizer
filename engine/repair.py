"""Local AI corrections use the approved area as a hard boundary."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from PIL import Image
import cv2
import paint
import semantic
import chapter
import registration
import tint

ROOT=Path(__file__).resolve().parents[1]
GUIDE="""Look at this colored manga panel. A thin MAGENTA outline marks a color error. Identify what lies just INSIDE the outline. Ignore the outline color. Infer an appropriate color from the rest of the scene, material and lighting. Ignore all text. Reply only with two lines, English words:
Object: one short noun
Color: one or two color words"""
MATERIALS='skin face hand arm leg foot neck body hair eyes iris shirt jacket suit dress tie clothing shoe boot hat trousers pants coat skirt ribbon belt leather metal wood glass floor roof wall furniture window door paper sky tree grass water stone road cloud car flower fabric cloth food fire shadow light fur bag animal'.split()
COLORS=chapter.COLORS+'olive emerald coral cyan rust maroon caramel ivory salmon slate lilac mint tan cream graphite ochre'.split()

def context(file,folder,rgb,*,personal=True):
    # Look up the original only by matching an output hash to a run record.
    key=hashlib.sha256(file.read_bytes()).hexdigest()
    for path in ((ROOT/'Logs'/'fixes').glob('*.json') if personal else ()):
        try:
            fix=json.loads(path.read_text(encoding='utf8'))
            if fix.get('output_sha256')==key and fix.get('parent_job'):
                key=fix['parent_job']
                break
        except (OSError,ValueError):continue
    for path in sorted((ROOT/'Logs').glob('20*-*/*/run.json'),reverse=True):
        try:
            job=json.loads(path.read_text(encoding='utf8'))
            if job.get('output_hash')!=key:continue
            if not personal:
                job.get('chapter',{}).pop('guide',None)
            src=Path(job['source'])
            paths=[src,ROOT/'input'/file.relative_to(folder).parent/src.name]
            for f in paths:
                if not f.resolve().is_relative_to((ROOT/'input').resolve()):continue
                if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=job['source_hash']:continue
                g=paint.read(f)
                if g.shape==rgb.shape[:2]:
                    source=path.parent/'surfaces.png'
                    if source.is_file():
                        labels=np.array(Image.open(source))
                        if labels.shape==g.shape:job['_labels']=labels
                    if job.get('understanding'):
                        from mip.understanding import decisions,read_graph
                        try:
                            graph,labels=read_graph(path.parent,job)
                            job['_understanding']=(decisions(ROOT,job,graph) if personal else graph),labels
                        except (OSError,ValueError,KeyError) as exc:
                            print('Карта материалов недоступна',exc,flush=True)
                    return g,job
        except (OSError,ValueError,KeyError):continue
    return cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),{}

def box_for(mask,boxes):
    x,y,w,h=cv2.boundingRect(mask.astype('uint8'))
    rect=[x,y,x+w,y+h]
    if w*h==0:raise ValueError('Пустое выделение')
    pad=max(75,round(max(w,h)*.48))
    candidates=[b for b in boxes if semantic.intersection(b,rect)==w*h]
    panel=min(candidates,key=semantic.area) if candidates else [0,0,mask.shape[1],mask.shape[0]]
    l,t,r,b=panel
    return [max(l,x-pad),max(t,y-pad),min(r,x+w+pad),min(b,y+h+pad)]

def suggest(g,rgb,requested,boxes,job,attempt=0,guide_hint=None):
    import tempfile
    hints=tint.options({} if guide_hint is None else guide_hint)
    stamp='fix-'+str(time.time_ns())
    record=ROOT/'Logs'/stamp
    record.mkdir()
    protected=registration.protect_text(g,paint.layout(g))
    protected|=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)<=32
    mask=requested&~protected
    if mask.sum()<8:raise ValueError('Выберите участок крупнее, рядом с линиями.')
    rect=box_for(mask,boxes)
    if guide_hint and guide_hint.get('contextual'):
        import object_mask as om
        hints['expand']=bool(guide_hint.get('expand'))
        panels=boxes if job.get('_understanding') else job.get('boxes',[boxes])[0] or boxes
        output,mask,details=om.contextual(g,rgb,mask,panels,job,hints,protected)
        frame_id=guide_hint.get('frame',-1)
        if type(frame_id)==int and 0<=frame_id<len(boxes):
            mask&=om.place(g,True,boxes[frame_id])
            if output is not None:output[~mask]=rgb[~mask]
        if mask.sum()<8:raise ValueError('Не нашёл устойчивую область. Уточните место.')
        rect=box_for(mask,panels)
        if output is not None:
            if not np.array_equal(output[~mask],rgb[~mask]):raise ValueError('Ошибка границы')
            changed=int(np.any(output!=rgb,axis=2).sum())
            if not changed:raise ValueError('Оттенок уже совпадает. Покажите другой образец.')
            meta=dict(region=rect,source_hash=job.get('source_hash'),hints=hints,changed=changed,**details)
            if job.get('config',{}).get('save_intermediates',True):
                Image.fromarray(semantic.crop(mask,rect)).save(record/'selection.png')
                Image.fromarray(semantic.crop(output,rect)).save(record/'after.png')
            (record/'repair.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf8')
            return output,meta
        # Unknown object with no reliable palette. Let the existing vision
        # model inspect the whole panel instead of only the small blemish.
        rect=om.frame(om.center(mask),panels,g.shape)
    if hints['mode']!='auto' or hints.get('requested_color'):
        if hints.get('requested_color'):
            hints={**hints,'mode':'color','color':hints['requested_color']}
        output,details=tint.transfer(rgb,mask,protected,hints)
        if not np.array_equal(output[~mask],rgb[~mask]):raise ValueError('Ошибка границы')
        changed=int(np.any(output!=rgb,axis=2).sum())
        if not changed:raise ValueError('Оттенок уже совпадает. Попробуйте другой образец.')
        meta=dict(region=rect,source_hash=job.get('source_hash'),hints=hints,changed=changed,**details)
        if job.get('config',{}).get('save_intermediates',True):
            Image.fromarray(semantic.crop(mask,rect)).save(record/'selection.png')
            Image.fromarray(semantic.crop(output,rect)).save(record/'after.png')
        (record/'repair.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf8')
        return output,meta
    gray=semantic.crop(g,rect)
    if min(gray.shape)<48:raise ValueError('Выберите более крупную область.')
    area=semantic.crop(mask,rect)
    current=semantic.crop(rgb,rect)
    guide=current.copy()
    guide[area]=gray[area,None]
    thickness=max(2,round(max(gray.shape)/240))
    ring=cv2.dilate(area.astype('uint8'),np.ones((2*thickness+1,)*2,np.uint8)).astype(bool)&~area
    guide[ring]=[255,0,215]
    meta=dict(region=rect,attempt=attempt,source_hash=job.get('source_hash'),hints=hints)
    with tempfile.TemporaryDirectory(dir=ROOT/'engine') as temp:
        tmp=Path(temp)
        try:
            instruction=GUIDE
            if hints['material']:
                instruction+=f"\nThe reader identified the marked object as {hints['material']}. Use this identification. Translate its name to English and infer its colour."
            answer=semantic.vision(guide,tmp,instruction)
        except Exception as exc:
            answer=''
            meta['vision_error']=str(exc)
        obj=chapter.tokens(answer,'object',MATERIALS,3)
        if hints['material']:
            identified=hints['material'].lower()
            obj=identified if identified.isascii() else obj or identified
        color=chapter.tokens(answer,'color',COLORS,3)
        if obj in ('skin','face','hand','arm','leg','foot','neck','body'):
            obj,color='skin','natural warm peach'
        state=job.get('chapter',{})
        # Only use a stored character if the chosen region lies on that character.
        candidates=[]
        for i,hit in state.get('hits',{}).items():
            region=state['rects'][int(i)]
            if semantic.crop(mask,region).sum()>.55*mask.sum():candidates.append(hit['card'])
        if not candidates and any(semantic.crop(mask,r).sum()>.55*mask.sum() for r in state.get('rects',[])):
            active={v['track']:v['card'] for v in state.get('hits',{}).values()}
            if len(active)==1:candidates=list(active.values())
        if len(candidates)==1 and obj=='hair':color=candidates[0]['hair']
        if len(candidates)==1 and obj and obj in candidates[0]['clothes'].split():
            words=candidates[0]['clothes'].split()
            k=words.index(obj)
            if k and words[k-1] in COLORS:color=words[k-1]
        prompt=chapter.describe_palette(candidates) if len(candidates)==1 else ''
        if obj and color:prompt+=f' Color the {obj} {color}.'
        if hints['material']:
            prompt+=f" Preserve the marked {hints['material']} and the original boundaries."
        prompt+=' Realistic material colors. Natural warm skin, consistent soft shadow gradients, highlights and reflected light.'
        meta.update(object=obj,color=color,prompt=prompt,seed=43+attempt)
        raw=paint.flux(gray,tmp,prompt,896,43+attempt)
        chosen,check=registration.align(gray,raw)
        meta['alignment']=check
        if check['selected']<.58:
            raise ValueError('Цвет не совпал с контурами. Попробуйте ещё раз или измените границы.')
        local=paint.merge(gray,chosen,False)
        # Borrow the model's full varying chroma. Keep source shading, ink and all exterior RGB.
        lab=cv2.cvtColor(local,cv2.COLOR_RGB2LAB).astype('f')
        baseline=cv2.cvtColor(current,cv2.COLOR_RGB2LAB)
        lab[:,:,0]=baseline[:,:,0]+np.clip(lab[:,:,0]-baseline[:,:,0],-12,12)
        candidate=cv2.cvtColor(lab.astype('uint8'),cv2.COLOR_LAB2RGB)
        output=rgb.copy()
        semantic.crop(output,rect)[:]=chapter.blend(current,candidate,area,3)
        if not np.array_equal(output[~mask],rgb[~mask]):raise ValueError('Ошибка границы')
        meta['changed']=int(np.any(output!=rgb,axis=2).sum())
        if not meta['changed']:raise ValueError('Нет изменений. Уточните область.')
        if job.get('config',{}).get('save_intermediates',True):
            for name,img in [('selection',area),('guide',guide),('generated',raw),('after',semantic.crop(output,rect))]:
                Image.fromarray(img).save(record/(name+'.png'))
    (record/'repair.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf8')
    return output,meta
