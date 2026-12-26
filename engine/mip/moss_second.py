"""One optional, neutral MOSS-I2I pass to arbitrate material conflicts.

Only bounding boxes of lettering are included in conditioning. Never send
text from OCR, user prompts, identities or previous pages to this adapter.
The worker imports the top of this module without OpenCV or the Guide.
"""
import json
import os
from pathlib import Path
import time

from .runtime import digest,local


VERSION = 'moss-second-1'
FILE = 'moss_colorize_v5.safetensors'
ADAPTER = '98b12ac5abc4df97b002ed1107ec3db6a3c216db83823d6561fed21e56ecc09b'
STEPS = 16
NEGATIVE = 'worst quality, greyscale, blurry, jpeg artifact'


def weights(root):
    manifest = root/'Config/moss-second.json'
    row = json.loads(manifest.read_text('utf-8-sig'))['v5']
    p = local(root/'models/moss-probe',Path(FILE))
    if (row['name']!=FILE or row['sha256']!=ADAPTER or p.stat().st_size!=row['bytes']
            or digest(p)!=ADAPTER):
        raise ValueError('Изменился контрольный адаптер MOSS')
    return p,digest(manifest)


def lettering(shape,size,layout):
    h,w = shape
    width,height = size
    items = []
    for row in layout.get('texts',[]):
        if row.get('score',0.)<.40:
            continue
        x,y,r,b = row['rect']
        if not (0<=x<r<=w and 0<=y<b<=h):
            raise ValueError('Некорректная рамка текста')
        box = [round(y*height/h-height/2),round(x*width/w-width/2),
               round(b*height/h-height/2),round(r*width/w-width/2)]
        items.append(dict(label='text',caption='text',bbox=box))
    if len(items)>96:
        raise ValueError('Слишком много текстовых вставок для второго прохода')
    return dict(summary=dict(caption='comic'),items=items,bbox_coord_space='abs_centralized',bbox_format='yxyx')


def text(geometry):
    # Rebuild from integer boxes even if the private job file has been edited.
    boxes = geometry['items']
    if not isinstance(boxes,list) or len(boxes)>96:
        raise ValueError('Некорректная схема страницы')
    items = []
    for box in boxes:
        rect = box['bbox']
        if not (isinstance(rect,list) and len(rect)==4 and
                all(type(n)==int and -576<=n<=576 for n in rect)):
            raise ValueError('Некорректные координаты области')
        items.append(dict(label='text',caption='text',bbox=rect))
    safe = dict(summary=dict(caption='comic'),items=items,bbox_coord_space='abs_centralized',bbox_format='yxyx')
    if safe!=geometry:
        raise ValueError('Схема может содержать только рамки текста')
    return json.dumps(safe,separators=(',',':'))


def conditioning(comfy,weights,folder,torch):
    from .moss_resident import second_encoder
    p = local(folder,Path('geometry.json'))
    prompt = text(json.loads(p.read_text('utf-8')))
    clip,encoder = second_encoder(comfy,torch,weights['mossclip'])

    def encode(s):
        return clip.encode_from_tokens_scheduled(clip.tokenize(s))

    return (encode(prompt),encode(NEGATIVE)),dict(mode=VERSION,geometry=digest(p)),encoder


def load_result(folder,manifest,model,source,geometry,size):
    from PIL import Image
    import numpy as np

    file = folder/'raw.png'
    proof = json.loads((folder/'raw.json').read_text('utf-8'))
    needed = dict(source=source,sha256=digest(file),manifest=model,seed=7,layers=252,
                  steps=STEPS,cfg=3,sampler='er_sde',second=manifest,adapter=ADAPTER,
                  text=dict(mode=VERSION,geometry=geometry))
    if not all(proof.get(k)==v for k,v in needed.items()):
        raise ValueError('Не совпали параметры контрольного прохода')
    shapes = proof['reference_shapes']
    if (not shapes or not all(m==[1,42,2,size[0]*size[1]//256,3072] for m in shapes)
            or len(proof['calls'])!=2 or min(proof['calls'])<STEPS-2):
        raise ValueError('Не подтверждено чтение оригинала во втором проходе')
    if digest(folder/'scan.png')!=source or digest(folder/'geometry.json')!=geometry:
        raise ValueError('Во время проверки изменился вход')
    with Image.open(file) as im:
        if im.size!=size or im.mode!='RGB':
            raise ValueError('Неверные размеры контрольного изображения')
        return np.array(im),proof


def refine(root,folder,gray,base,result,lock,layout,light,materials,model,size,stop,*,handoff=None):
    """The input is the complete, verified 1.2 result. An abstention is a no-op."""
    from . import moss_color,surface_maps,surface_warmth
    from PIL import Image
    import registration

    record = dict(version=VERSION,status='inactive')
    path = root/'models/moss-probe'/FILE
    if not path.is_file() or os.environ.get('MANGA_MOSS_SECOND')=='0':
        return result,record
    if model.get('status')!='hypothesis' or not light.get('rows'):
        return result,dict(record,status='no-evidence')
    if stop():
        raise InterruptedError('Проверка цвета остановлена')
    start = time.monotonic()
    evidence = folder/'field'
    if (digest(evidence/'result.json')!=model['report'] or
            digest(folder.parent/'scan.png')!=model['scan']):
        raise ValueError('Изменился источник разметки материалов')
    report = json.loads((evidence/'result.json').read_text('utf-8-sig'))
    field = surface_maps.read_field(evidence,0,report,model['scan'])
    view = surface_warmth.View(gray,result,lock,layout['panels'],light['rows'],materials,field,size)
    record.update(probe=view.preflight(),code=digest(Path(__file__)),
                  filter=digest(Path(surface_warmth.__file__)))
    if not record['probe']['needed']:
        return result,dict(record,status='no-conflict')
    print('MOSS+ · проверяю возможный холодный оттенок на коже',flush=True)
    _,signature = weights(root)
    directory = folder/'second'
    directory.mkdir()
    geometry = lettering(gray.shape,size,layout)
    im = directory/'scan.png'
    Image.fromarray(gray).save(im)
    src = digest(im)
    if src!=model['scan']:
        raise ValueError('Изменился скан для контрольного прохода')
    prompt = directory/'geometry.json'
    prompt.write_text(text(geometry),encoding='utf-8')
    geo = digest(prompt)
    main = digest(root/'Config/moss-probe.json')
    moss_color.run(root,directory,stop,resident=True,second=True)
    draft,proof = load_result(directory,signature,main,src,geo,size)
    if stop():
        raise InterruptedError('Проверка цвета остановлена')
    source,alignment = registration.align(gray,draft)
    record.update(adapter=ADAPTER,source=src,secondary=digest(directory/'raw.json'),
                  aligned=round(float(alignment['selected']),5),peak_torch_mib=proof.get('peak_torch_mib'))
    if alignment['selected']<=.81:
        return result,dict(record,status='alignment')
    out,change = view.apply(base,source)
    if handoff is not None and not change['changed']:
        handoff.update(field=field,source=source,match=float(alignment['selected']))
    if change['changed']:
        path = directory/'prior.png'
        Image.fromarray(result).save(path)
        record['prior'] = digest(path)
    return out,dict(record,status='applied' if change['changed'] else 'abstained',
                    transfer=change,seconds=round(time.monotonic()-start,3))
