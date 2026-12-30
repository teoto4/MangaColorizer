"""Image guidance for a scoped MOSS preview, shared between the editor and experiments."""
import io
import re
from pathlib import Path

import numpy as np
from PIL import Image

import ai_memory
import book_pairs as bp
import manga_ai as ai
from mip import fix_patch as fp
from mip.cloth_book import ensure
from mip.runtime import fingerprint,local


def source(item):
    scan=item['scan']
    path=local(bp.ROOT/'input',Path(scan['file']))
    ensure(path.is_file(),'Для MOSS нужен исходный скан в Input.')
    payload=path.read_bytes()
    ensure(bp.sha(payload)==scan['sha256'],'Изменился исходник. Сверьте страницу перед Fix.')
    return bp.pixels(payload,'L',scan['size'])


def analyze(studio,item,req,rgb,scan,rect,read):
    """First image defines the coordinate system even if the hero appears several times."""
    text=req['text']
    view=req['view']
    provider=ai.check_provider(req['provider'])
    ensure(isinstance(text,str) and 0<len(text.strip())<=560,'Опишите одну правку.')
    h,w=scan.shape
    pos=item['scan']['position']
    images=[Image.fromarray(fp.rectangle(rgb,rect)),Image.fromarray(rgb),Image.fromarray(fp.rectangle(scan,read))]
    snapshot=ai_memory.snapshot(studio.base,studio.pages)
    memory=ai_memory.compact(snapshot,pos+1,view=view)
    swatches=ai_memory.swatches(snapshot)
    data=dict(request=text,view=view,number=pos+1,images=['current detail','current page','ink with margin'],
              page_size=[w,h],rectangle=list(rect),read=list(read),memory=memory)
    for distance in (-1,1):
        peer=next((p for p in studio.pages if p['scan']['position']==pos+distance),None)
        if peer:
            content=studio.current(peer,view)[1]
            with Image.open(io.BytesIO(content)) as im:
                im.thumbnail((768,960),Image.Resampling.LANCZOS)
                images.append(im.convert('RGB'))
            data['images'].append('context page '+str(pos+distance+1))
            break
    cache=fingerprint([req['before'],provider,data,swatches,ai.contract('patch'),
                       [bp.sha(im.tobytes()) for im in images]])
    saved=getattr(studio,'_patch_plan',None)
    if saved and saved[0]==cache:
        return saved[1].copy()
    decision=ai.ask(provider,'patch',data,images)
    point,box=fp.anchors(decision,(rect[3]-rect[1],rect[2]-rect[0]))
    owner,part=decision['owner'].strip(),decision['part'].strip()
    ensure(owner and part and max(len(owner),len(part))<=80,'Не установлен владелец или предмет.')
    prompt=' '.join(decision['moss_prompt'].split())
    ensure(0<len(prompt)<=950 and re.search('[a-zA-Z]',prompt) and not prompt.startswith('-')
           and all(t not in prompt for t in ('<|','|>','\0')),'Нужна корректная инструкция для MOSS.')
    color,basis=fp.resolve_color(text,decision,memory['approved_local_changes'],view,swatches)
    result=dict(provider=provider,owner=owner,part=part,kind=decision['kind'],color=color,
                swatch_revision=fingerprint(swatches),
                palette_basis=basis,point_2d=decision['point_2d'],bbox_2d=decision['bbox_2d'],
                reason=decision['reason'][:340],evidence=decision['evidence'][:390],
                prompt='comic. '+prompt,policy=fingerprint(ai.contract('patch')),
                grounding=fingerprint(dict(data=data,evidence=decision,revision=req['before'])),
                inputs=data['images'])
    studio._patch_plan=(cache,result.copy())
    return result


def generate(scan,hint,prompt,job):
    """One local native pass. The normal story renderer does not accept coloured inputs."""
    import os
    import subprocess
    import story_release as sr
    from mip.runtime import digest
    from mip.moss_native import full_geometry
    ensure(isinstance(prompt,str) and 0<len(prompt)<=1024 and prompt.startswith('comic. ')
           and not any(t in prompt for t in ('<|','|>','\0')),'Неверное описание.')
    ensure(scan.dtype==np.uint8 and scan.ndim==2 and hint.shape==scan.shape+(3,)
           and hint.dtype==np.uint8,'Неверный формат подсказки.')
    padded=full_geometry(*scan.shape[::-1])
    root=bp.ROOT
    logs=root/'Logs'
    job=local(logs,job)
    job.mkdir(parents=True,exist_ok=False)
    gray,guide=job/'scan.png',job/'hint.png'
    bp.exclusive(gray,bp._png(scan))
    bp.exclusive(guide,bp._png(hint))
    inputs=digest(gray),digest(guide)
    log=job/'worker.log'
    cmd=[str(sr.STUDIO),'-B','-u','-X','utf8',str(sr.WORKER),
         '--scan',str(gray.relative_to(logs)),'--hint',str(guide.relative_to(logs)),'--prompt',prompt]
    with log.open('xb') as f:
        r=subprocess.run(cmd,cwd=root,stdout=f,stderr=subprocess.STDOUT,
                         env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
                              'PYTHONDONTWRITEBYTECODE':'1'})
    text=log.read_text('utf8',errors='replace')
    tags=re.findall(r'^SCENE_PROBE ([a-f0-9]{64})\s*$',text,re.M)
    if r.returncode or len(tags)!=1:
        if 'локальная задача' in text or 'local_gpu' in text:
            raise ValueError('Видеокарта уже занята. Повторите после завершения другой задачи.')
        raise ValueError('MOSS не завершил фрагмент. Журнал в Logs/'+job.relative_to(logs).as_posix()+'/worker.log')
    tag=tags[0]
    base=local(logs,Path('scene-moss',tag))
    trial=sr.read(base/'trial.json')
    recipe=trial['recipe']
    proof=sr.read(base/'native.json')
    rec=proof['receipt']
    raw=base/'raw.png'
    size=list(scan.shape[::-1])
    ensure(fingerprint(recipe)==tag and digest(base/'native.json')==trial['native'] and
           inputs==(digest(gray),digest(guide))==(recipe['source'],recipe['hint']) and
           recipe['prompt']==prompt and recipe['fan']==0 and recipe['adapter'] is None and
           proof['source']==recipe['source'] and proof['version']=='moss-native-full-2' and
           proof['size']==size and proof['padded']==list(padded) and
           proof['weights']['model']==digest(root/'Config/moss-probe.json') and
           proof['weights']['worker']==digest(root/'engine/moss_worker.py') and
           proof['sha256']==trial['sha256']==digest(raw) and rec['layers']==252 and
           rec['seed']==7 and rec['steps']==30 and rec['cfg']==3 and rec['sampler']=='er_sde' and
           rec['text']['key']==tag and len(trial['cue'])==1 and trial['cue'][0]['size']==size and
           trial['cue'][0]['changed']==int(np.any(scan[...,None]!=hint,-1).sum()),
           'Не подтверждены сетка, цвета или параметры локального MOSS.')
    report=dict(tag=tag,sha256=trial['sha256'],seconds=trial['elapsed'],peak=trial['peak'],
                source=inputs[0],guide=inputs[1],seed=7,steps=30,cfg=3,sampler=rec['sampler'],
                size=size,text=prompt,weights=proof['weights'])
    bp.exclusive(job/'receipt.json',bp.serialize(report))
    return bp.pixels(raw.read_bytes(),'RGB',size),report


def preview(studio,item,req,rgb,protected):
    """Offer one copy-on-write candidate for the selected edition. No automatic apply."""
    import uuid
    method=req.get('patch_mode')
    rect=req['rectangle']
    view=req['view']
    strength=req.get('strength',1.)
    ensure(method in ('tone','moss') and type(strength) in (float,int) and 0<strength<=1
           and req.get('point') is None and req.get('exclude') is None,
           'Выберите рамку и способ обработки без дополнительных точек.')
    read,wp=fp.bounds(rgb.shape,rect,160)
    l,t,r,b=rect
    ensure(min(r-l,b-t)>=16,'Обведите деталь с небольшим запасом.')
    ensure(not fp.rectangle(protected,rect).all(),'Рамка целиком внутри защищённого текста.')
    scan=source(item)
    plan=analyze(studio,item,req,rgb,scan,rect,read)
    crop=fp.rectangle(rgb,rect)
    segment,info=fp.silhouette(crop,plan)
    segment &= ~fp.rectangle(protected,rect)
    ensure(segment.any(),'Объект закрыт защищённым текстом.')
    donor=None
    extra={}
    if method=='moss':
        a=fp.rectangle(scan,read)
        prev=fp.rectangle(rgb,read)
        guard=fp.rectangle(protected,read)
        target=np.zeros_like(a,bool)
        fp.rectangle(target,wp)[:]=segment
        hint=fp.reference(a,prev,target,plan['color'])
        cache=fingerprint([plan['prompt'],bp.sha(hint.tobytes()),bp.sha(a.tobytes()),a.shape])
        saved=getattr(studio,'_patch_render',None)
        if saved and saved[0]==cache:
            raw,receipt=saved[1:]
        else:
            job=bp.ROOT/'Logs'/'fix-patch'/uuid.uuid4().hex
            raw,receipt=generate(a,hint,plan['prompt'],job)
            studio._patch_render=(cache,raw,receipt)
        proposal,quality=fp.prepare(view,a,prev,raw,guard)
        donor=fp.rectangle(proposal,wp)
        extra=dict(moss=receipt,registration=quality)
    patch,area,stats=fp.finish(view,crop,fp.rectangle(scan,rect),fp.rectangle(protected,rect),
                               segment,plan['color'],donor,strength)
    out=fp.paste(rgb,rect,patch,protected)
    active=np.zeros_like(protected)
    fp.rectangle(active,rect)[:]=area
    x,y=info['point']
    mode='MOSS · свет и цвет' if method=='moss' else 'Палитра · исходные тени'
    meta=dict(**plan,version=fp.VERSION,request=req['text'],method=method,rectangle=list(rect),
              read_window=list(read),strength=strength,mask_pixels=int(area.sum()),
              segmenter='Рамка · SAM 2.1 · '+mode,score=info['score'],segmentation=info,
              changed=stats['pixels'],tone_stats=stats,
              location=dict(point=[l+x,t+y],part=plan['part'],material=plan['kind']),**extra)
    return out,active,meta
