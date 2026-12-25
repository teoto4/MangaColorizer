"""Versioned, work-scoped adapters. Private crops and weights stay on the PC."""
import json
import shutil
import subprocess
from pathlib import Path
from uuid import uuid4

from .runtime import digest, fingerprint, local_gpu_job

KIND = 'studio.adapter'
RUNTIME = Path('engine/studio_runtime')
LORAS = RUNTIME/'comfy/models/loras'


def catalog(repo, work, card):
    records = {}
    manifest = repo.root/'studio-weights.json'
    if manifest.exists():
        for entry in json.loads(manifest.read_text('utf-8-sig')):
            if entry['path']=='loras/neromashin_v1.safetensors':
                records['nero'] = dict(id='nero',kind='style',name='Neromashin · jk348',
                    file='neromashin_v1.safetensors',sha256=entry['sha256'],trigger='@jk348',
                    strength=.85,source='external',pages=[])
    page_hashes = {r['page_sha'] for r in card['refs'].values()}
    for row in repo.db.latest(work, KIND):
        item = row.value
        if item['kind']=='character':
            if item['owner'] != card['id'] or not set(item['anchors']) <= card['refs'].keys():
                continue
        if not page_hashes.intersection(item['book_pages']):
            continue
        records[item['id']] = item
    return records


def resolve(repo, work, card, request):
    options = catalog(repo, work, card)
    selected = []
    for kind in ('style','character'):
        key = request.get(kind+'_adapter')
        if not key:
            continue
        item = options.get(key)
        if not item or item['kind']!=kind:
            raise ValueError('Этот адаптер недоступен для текущего произведения или персонажа.')
        strength = float(request.get(kind+'_weight',item['strength']))
        if not 0 <= strength <= 1.3:
            raise ValueError('Выберите вес от 0 до 1,3.')
        if strength:
            selected.append(dict(item,strength=strength))
    return selected


def publish(repo, work, card, dataset, weights, name, strength, anchors, *, crops=()):
    """Publish immutable content before making the entry visible to the editor."""
    data = json.loads(dataset.read_text('utf-8-sig'))
    # Read only the metadata here. The GPU worker loads the actual tensors.
    with weights.open('rb') as stream:
        size = int.from_bytes(stream.read(8), 'little')
        if not 0 < size < 8 * 1024**2:
            raise ValueError('Некорректный заголовок весов.')
        header = json.loads(stream.read(size))
    meta = header.pop('__metadata__')
    if not header or meta['dataset']!=digest(dataset) or meta['kind']!=data['kind']:
        raise ValueError('Версия весов и выборка не совпали.')
    manifest = json.loads((repo.root/'studio-weights.json').read_text('utf-8-sig'))
    expected = next(row['sha256'] for row in manifest if row['path'].startswith('diffusion_models/anima-base-'))
    if meta['base']!=expected:
        raise ValueError('Версия Anima отличается от обучающей.')
    if not anchors or not set(anchors) <= card['refs'].keys():
        raise ValueError('Нужны исходные появления героя.')
    identifier = digest(weights)
    target = repo.root/LORAS/'library'/(identifier+'.safetensors')
    target.parent.mkdir(exist_ok=True,parents=True)
    if not target.exists():
        temporary = target.with_suffix('.'+uuid4().hex+'.tmp')
        shutil.copyfile(weights,temporary)
        if digest(temporary)!=identifier:
            raise ValueError('Повреждены веса.')
        temporary.replace(target)
    if digest(target)!=identifier:
        raise ValueError('Повреждён файл в библиотеке.')
    kind = data['kind']
    owner = card['id'] if kind=='character' else None
    key = fingerprint([identifier,work,owner])
    pages = sorted({item['page_sha256'] for item in data['samples']})
    references = [dict(path=p.resolve().relative_to(repo.root.resolve()).as_posix(),sha256=digest(p))
                  for p in crops]
    record = dict(id=key,kind=kind,name=name,owner=owner,sha256=identifier,
                  file='library/'+target.name,source='trained',trigger=meta['trigger'],
                  pages=pages,book_pages=sorted({r['page_sha'] for r in card['refs'].values()}),
                  anchors=sorted(anchors),strength=strength,steps=int(meta['steps']),
                  samples=len(data['samples']),dataset=meta['dataset'],crops=references)
    if not repo.db.get(work,KIND,key):
        repo.db.append(work,KIND,key,record,dict(source='studio-training',trainer=meta['trainer']),
                       status='measured',expected=0)
    return key


def original_crops(repo, adapters):
    from PIL import Image
    results = []
    for adapter in adapters:
        for record in adapter.get('crops',[]):
            path = (repo.root/record['path']).resolve()
            if not path.is_relative_to((repo.root/'Logs').resolve()) or digest(path)!=record['sha256']:
                raise ValueError('Исходные фрагменты обучения изменились.')
            with Image.open(path) as image:
                results.append(image.convert('RGB'))
    return results


def prepare(repo, card, selected, kind, output, crowd):
    """Build a reproducible small experiment from reviewed source crops."""
    from PIL import Image
    from .studio_layers import isolate
    if kind not in ('character','style') or not set(selected) <= card['refs'].keys():
        raise ValueError('Проверьте выбранные оригиналы.')
    refs = [card['refs'][key] for key in sorted(set(selected))]
    pages = sorted({r['page_sha'] for r in refs})
    if len(pages) < 4:
        raise ValueError('Выберите оригиналы минимум с четырёх страниц, одну оставим для проверки.')
    holdout = pages[::6]
    trigger = ('@ink' if kind=='style' else 'hero') + fingerprint([pages,kind,card['id']])[:9]
    samples = []
    seen = set()
    for ref in refs:
        if ref['page_sha'] in holdout:
            continue
        if kind=='character':
            body,box = isolate(repo,ref,crowd)
            crops = [(body,box,'figure'), (repo.image(ref,'portrait'),ref['portrait'],'portrait')]
        else:
            crops = [(repo.image(ref,'body'),ref['body'],'manga panel')]
        for crop,box,desc in crops:
            if min(crop.size)<64 or (ref['page_sha'],tuple(box)) in seen:
                continue
            seen.add((ref['page_sha'],tuple(box)))
            width,height = crop.size
            scale = min(2., 768/max(crop.size), (320000/(width*height))**.5)
            size = tuple(max(64, round(v*scale/16)*16) for v in crop.size)
            path = output/f'crop-{len(samples):04d}.png'
            crop.resize(size,Image.Resampling.LANCZOS).save(path)
            samples.append(dict(image=path.name,sha256=digest(path),page=ref['path'],
                                page_sha256=ref['page_sha'],box=box,ref=ref['id'],
                                caption=f'{trigger}, monochrome, greyscale, manga, {desc}'))
    if len({s['page_sha256'] for s in samples})<3:
        raise ValueError('Слишком мало разных страниц с крупными фрагментами.')
    path = output/'dataset.json'
    path.write_text(json.dumps(dict(kind=kind,trigger=trigger,samples=samples,holdout=holdout),
                               ensure_ascii=False,indent=2),encoding='utf8')
    return path


def train(controller, group, request):
    _,work = controller.work(group)
    repo = controller.repo
    revision,state = repo.load(work)
    if request['revision']!=revision:
        raise ValueError('Обновите карточку перед обучением.')
    card = state['cards'][request['id']]
    kind = request['kind']
    with local_gpu_job(repo.root):
        folder = repo.root/'Logs'/'studio-training'/uuid4().hex
        folder.mkdir(parents=True)
        crowd = [ref for c in state['cards'].values() for ref in c['refs'].values()]
        dataset = prepare(repo,card,request['refs'],kind,folder,crowd)
        steps = 160 if kind=='style' else 240
        output = folder/'training'
        controller.status.update(message=f'Идёт локальное обучение · {steps} шагов')
        with (folder/'training.log').open('wb') as log:
            result = subprocess.run([str(repo.root/RUNTIME/'py/python.exe'),'-X','utf8','-u',
                str(repo.root/'engine/studio_train.py'),str(dataset),str(output),'--steps',str(steps),
                '--lr','0.000065' if kind=='style' else '0.000075'],
                cwd=repo.root,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode or not (output/f'step-{steps:04d}.safetensors').exists():
            raise ValueError(f'Обучение прервано. Журнал в {folder}')
        if repo.load(work)[0]!=revision:
            raise ValueError(f'Карточка изменилась. Веса сохранены отдельно в {output}')
        label = 'Стиль' if kind=='style' else card['name']
        publish(repo,work,card,dataset,output/f'step-{steps:04d}.safetensors',
                f'{label} · {folder.name[:6]}',.7,request['refs'])
    controller.status.update(phase='done',message='Адаптер доступен на вкладке «Ракурсы».')
