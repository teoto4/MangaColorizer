"""Only explicit, local references. Do not query Guide responses or Fix history."""
from io import BytesIO
import json
from pathlib import Path
import re
from uuid import uuid4

from PIL import Image, ImageOps

from . import atelier_plan as plan
from .knowledge import Knowledge
from .runtime import digest, fingerprint, local
from .studio_cards import Studio, work_key, effective_palette

RUN = re.compile(r'[0-9]{8}-[0-9]{6}-[a-f0-9]{10}')
ITEM = re.compile(r'(?:anchor|page|0[1-4])')
AREA = Path('Result/Atelier')
LOGS = Path('Logs/atelier')
WORK = 'atelier/local'


def write(path, value):
    tmp = path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sign(root, registry, cache, key):
    spec = registry[key]
    path = local(root/'engine/studio_runtime/comfy/models',Path(spec['path']))
    stat = path.stat()
    stamp = str(path),stat.st_size,stat.st_mtime_ns,spec['sha256']
    if stamp not in cache:
        if spec['bytes']!=stat.st_size or digest(path)!=spec['sha256']:
            raise ValueError('Изменились веса '+path.name)
        cache[stamp] = True
    return spec['sha256']


def verify(root, jobs, cache):
    if jobs[0]['engine']=='moss4':
        from . import context_backends as back
        cfg = read(root/'Config/moss-probe.json')
        names = ('moss','mossclip')
        back.weights(root,names,cache,pack='moss')
        checksums = {cfg[k]['name']:cfg[k]['sha256'] for k in names}
        vae = next(x for x in read(root/'artifacts.json') if x['kind']=='model' and x['name']=='flux2-vae.safetensors')
        path = local(root/'models',Path(vae['name']))
        stamp = str(path),path.stat().st_size,path.stat().st_mtime_ns,vae['sha256']
        if stamp not in cache:
            if digest(path)!=vae['sha256']:
                raise ValueError('Изменились веса VAE для MOSS.')
            cache[stamp] = True
        checksums[path.name] = vae['sha256']
        if any(job['refs'] for job in jobs):
            manifest = root/'Config/atelier-moss.json'
            spec = read(manifest)['adapter']
            checksums[spec['path']] = sign(root,{'moss4':spec},cache,'moss4')
            checksums[manifest.name] = digest(manifest)
        return checksums
    catalog = {row['path']:row for path in ('studio-weights.json','Config/atelier-weights.json')
               for row in read(root/path)}
    keys = ['text_encoders/qwen_3_06b_base.safetensors','vae/qwen_image_vae.safetensors',
            'diffusion_models/'+('anima-base-v1.0' if jobs[0]['backbone']=='base'
                                else 'anima-aesthetic-v1.1')+'.safetensors']
    if any(job['refs'] and job['engine']!='role31' for job in jobs):
        keys.append('loras/snapref_v3.safetensors')
    for job in jobs:
        if job.get('sides'):
            from . import atelier_space
            atelier_space.parameters(job)
        for record in job.get('adapters',[]):
            key = 'loras/'+record['file']
            sha = record['sha256']
            if record['file']=='neromashin_v1.safetensors':
                if catalog[key]['sha256']!=sha:
                    raise ValueError('Изменился адаптер стиля.')
            elif (job['backbone']=='base' and re.fullmatch('[a-f0-9]{64}',sha)
                  and record['file']=='library/'+sha+'.safetensors'):
                path = local(root/'engine/studio_runtime/comfy/models',Path(key))
                catalog[key] = dict(path=key,sha256=sha,bytes=path.stat().st_size)
            else:
                raise ValueError('Неизвестный адаптер.')
            if key not in keys:
                keys.append(key)
    if any(job.get('body') for job in jobs):
        body = read(root/'Config/atelier-pose.json')['adapter']
        catalog[body['path']] = body
        keys.append(body['path'])
    signed = {key:sign(root,catalog,cache,key) for key in keys}
    if any(job['engine']=='role31' for job in jobs):
        from . import role_assets as role
        signed.update(role.verify(root))
        for job in jobs:
            role.inputs(job,Path(job['output']).parent)
    return signed


def nero(root):
    item = next(x for x in read(root/'studio-weights.json') if x['path']=='loras/neromashin_v1.safetensors')
    return dict(file='neromashin_v1.safetensors',sha256=item['sha256'],strength=.85)


def find_receipt(root,run):
    if not RUN.fullmatch(run):
        raise ValueError('Некорректный номер серии.')
    base = local(root,AREA/run)
    record = read(local(base,Path('receipt.json')))
    if record.get('run')!=run or record.get('version')!=plan.VERSION:
        raise ValueError('Другая версия серии.')
    return record


def archive(root):
    rows = []
    area = local(root,AREA)
    if area.is_dir():
        for folder in sorted(area.iterdir(),key=lambda p:p.name,reverse=True):
            if not RUN.fullmatch(folder.name):
                continue
            try:
                data = find_receipt(root,folder.name)
                frames = [{k:row[k] for k in ('id','title','sha256','seed','observations')}
                          for row in data['frames'] if ITEM.fullmatch(row['id'])]
                if frames:
                    rows.append(dict(run=folder.name,frames=frames,request=plan.validate(data['request']),
                                     status=data['status'],seconds=data['seconds'],peak_mib=data.get('peak_mib')))
            except (KeyError,ValueError,OSError,TypeError):
                continue
    return rows


def frame(root,token):
    run,sep,key = token.partition('.')
    if not sep or not ITEM.fullmatch(key):
        raise ValueError('Некорректный код иллюстрации.')
    data = find_receipt(root,run)
    row = next((v for v in data['frames'] if v['id']==key),None)
    if not row:
        raise ValueError('Изображение отсутствует в серии.')
    path = local(local(root,AREA/run),Path(key+'.png'))
    if digest(path)!=row['sha256']:
        raise ValueError('Изображение изменилось после проверки.')
    return path,row,data


def image(root,token,preview):
    if token.startswith('learn-'):
        from . import atelier_learned
        return atelier_learned.image(root,token,preview)
    path,_,_ = frame(root,token)
    if not preview:
        return path.read_bytes()
    with Image.open(path) as im:
        im.thumbnail((300,330),Image.Resampling.LANCZOS)
        buf = BytesIO()
        im.convert('RGB').save(buf,'JPEG',quality=87)
        return buf.getvalue()


def approved(repo,groups):
    """Fetch only after an explicit Studio selection. Use current revisions."""
    seen = set()
    for group in groups:
        work = work_key(repo.source,repo.source/group)
        if work in seen:
            continue
        seen.add(work)
        revision,state = repo.load(work)
        for card in state['cards'].values():
            if not card.get('approved') or not card['refs']:
                continue
            refs = list(card['refs'].values())
            ref = max(refs,key=lambda r:('portrait' in r.get('preferred',[]),
                (r['face'][2]-r['face'][0])*(r['face'][3]-r['face'][1])))
            main = card.get('main')
            token = 'card-'+fingerprint([work,card['id'],revision,ref['id'],main])[:32]
            yield token,dict(work=work,revision=revision,name=card['name'],card=card,ref=ref,main=main)


def studio_list(root,groups):
    repo = Studio(root)
    return [dict(id=token,name=item['name'],work=item['work'],revision=item['revision'],
                 primary=bool(item['main'])) for token,item in approved(repo,groups)]


def chosen_card(root,groups,token):
    repo = Studio(root)
    selected = next((item for uid,item in approved(repo,groups) if uid==token),None)
    if selected is None:
        raise ValueError('Карточка изменилась. Загрузите список заново.')
    card = selected['card']
    ref = selected['ref']
    repo.source_file(ref)
    main = selected['main']
    palettes = effective_palette(card)
    proof = dict(kind='card',work=selected['work'],revision=selected['revision'],id=card['id'],
                 original=ref['page_sha'],ref=ref['id'],portrait=ref['portrait'],palette=palettes)
    if main:
        rows = repo.generation_rows(selected['work'],card)
        selected_row = next((r for r in rows if r['id']==main),None)
        if not selected_row or card.get('variant_decisions',{}).get(main)!='confirmed':
            raise ValueError('Выбранный образ не подтверждён.')
        for key in set(selected_row.get('inputs',[])+selected_row.get('training_inputs',[])):
            repo.source_file(card['refs'][key])
        path = repo.candidate_file(selected_row)
        with Image.open(path) as im:
            return im.convert('RGB'),dict(proof,primary=main,primary_sha256=digest(path))
    return repo.image(ref,'portrait').convert('RGB'),proof


def source(root,groups,token):
    if token.startswith('learn-'):
        from . import atelier_learned
        return atelier_learned.choose(root,token)
    if token.startswith('scan-'):
        from . import atelier_originals
        return atelier_originals.choose(root,groups,token)
    if token.startswith('card-'):
        return chosen_card(root,groups,token)
    path,row,data = frame(root,token)
    if row['id']=='page':
        raise ValueError('Выберите один кадр, чтобы не смешать персонажей.')
    with Image.open(path) as opened:
        return opened.convert('RGB'),dict(kind='generation',id=token,sha256=row['sha256'],
                                           cast=data['request']['cast'],adult=data['request']['adult'])


def store_sources(root,groups,request,folder):
    evidence = {}
    for key in ('first','second','look','gesture'):
        if not request.get(key):
            continue
        picture,meta = source(root,groups,request[key])
        if key=='first' and request.get('tint'):
            from . import atelier_color
            picture,meta = atelier_color.choose(root,meta,request['tint'])
        if key!='look' and meta.get('cast') in plan.DUOS:
            raise ValueError('Для персонажа нужен отдельный портрет.')
        if meta.get('adult') and not request['adult']:
            raise ValueError('Выберите обычный образец для обычной сцены.')
        picture.thumbnail((1536,1536),Image.Resampling.LANCZOS)
        if key=='gesture':
            if meta['kind']!='generation':
                raise ValueError('Для образца позы выберите целую фигуру из Ателье.')
            side = max(picture.size)
            picture = ImageOps.pad(picture,(side,side),color=(248,248,248))
        path = folder/(key+'.png')
        picture.save(path)
        evidence[key] = dict(meta,copy_sha256=digest(path))
    return evidence


def record(root,run,receipt,db=None):
    """The result is a draft even when every metric looks favourable."""
    database = db or Knowledge(root/'Logs/platform/knowledge.sqlite3')
    evidence = receipt['references']
    work = evidence.get('first',{}).get('work',WORK)
    return database.append(work,'generation.study',run,
        dict(collection=WORK,frames=[dict(id=f['id'],sha256=f['sha256']) for f in receipt['frames']],
             parameters=receipt['request'],references=evidence,manifest=fingerprint(receipt)),
        dict(source='atelier',version=plan.VERSION,branch='alternative'),status='hypothesis',expected=0)
