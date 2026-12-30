"""Reference-aware advice for one reversible local edit. No image output from the provider."""
import io
import json
from pathlib import Path
import re
from PIL import Image

import ai_memory
import book_pairs as bp
import manga_ai as ai
from mip import fix_local as fx
from mip.cloth_book import ensure
from mip.runtime import fingerprint,local


def advice(studio,item,req,rgb,protected):
    provider=ai.check_provider(req['provider'])
    text=req['text']
    strength=req.get('strength',1)
    ensure(isinstance(text,str) and 0<len(text.strip())<=560 and type(strength) in (float,int)
           and 0<strength<=1,'Опишите одну правку и задайте её силу.')
    h,w=protected.shape
    scan=item['scan']
    view=req['view']
    number=scan['position']+1
    data=dict(request=text,number=number,view=view,images=['current edition'],resolution=[w,h])
    for key in ('point','exclude'):
        xy=req.get(key)
        if xy is not None:
            ensure(isinstance(xy,(list,tuple)) and len(xy)==2 and all(
                type(x) is int and 0<=x<n for x,n in zip(xy,[w,h])),'Проверьте точку на листе.')
            ensure(not protected[xy[1],xy[0]],'Точка в защищённом тексте. Выберите сам предмет.')
            data[key]=[round(1000*x/n) for x,n in zip(xy,(w,h))]
    images=[Image.fromarray(rgb)]
    path=local(bp.ROOT/'input',Path(scan['file']))
    if path.is_file():
        source=path.read_bytes()
        ensure(bp.sha(source)==scan['sha256'],'Изменился исходник. Сверьте страницу перед Fix.')
        images.append(Image.fromarray(bp.pixels(source,'RGB',scan['size'])))
        data['images'].append('original scan')
    # Only actual neighbours, never the next item in a sparse selection.
    for neighbor in studio.pages:
        pos=neighbor['scan']['position']
        if abs(pos-scan['position'])==1:
            raw=studio.current(neighbor,view)[1]
            with Image.open(io.BytesIO(raw)) as im:
                im.thumbnail((720,896),Image.Resampling.LANCZOS)
                images.append(im.convert('RGB'))
            data['images'].append('context page '+str(pos+1))
    memory=ai_memory.snapshot(studio.base,studio.pages)
    data['memory']=ai_memory.compact(memory,number,view=view)
    data['panels_1000']=[[round(1000*x/n) for x,n in zip(panel,(w,h,w,h))] for panel in item['panels'][:30]]
    evidence=ai.ask(provider,'fix',data,images)
    ensure(re.fullmatch(r'#[a-fA-F0-9]{6}',evidence['color']) and evidence['part'].strip()
           and evidence['owner'].strip(),'Нужны материал, владелец и цвет объекта.')
    part=evidence['part'].strip()[:60]
    owner=evidence['owner'].strip()[:60]
    key=owner+"'s "+part if owner!='scene' else part
    loc=fx.parse_box(json.dumps(dict(evidence,material=evidence['kind'],key=key)),rgb.shape)
    if req.get('point') is not None:
        x,y=req['point']
        l,t,r,b=loc['box']
        ensure(l-w*.02<=x<=r+w*.02 and t-h*.02<=y<=b+h*.02,
               'Ответ не совпадает с отмеченной точкой. Уточните объект.')
    pin=re.search(r'#([a-fA-F0-9]{6})\b',text)
    color=(pin[1] if pin else evidence['color'][1:]).lower()
    return dict(provider=provider,owner=owner,kind=evidence['kind'],location=loc,
                color=color,reason=('Цвет указан вручную. ' if pin else '')+evidence['reason'][:340],
                evidence=evidence['evidence'][:390],policy=fingerprint(ai.contract('fix')),
                grounding=fingerprint(dict(data=data,evidence=evidence,revision=req['before'])))
