"""One character LoRA per explicit primary portrait. No cross-work fallback."""
import json
from pathlib import Path
import re
import shutil
from uuid import uuid4

from . import atelier_store as store, studio_library as library
from .knowledge import Knowledge
from .runtime import digest, fingerprint, local

KIND = 'generation.portrait_adapter'
VERSION = 'portrait-adapter-1'
SHA = re.compile('[a-f0-9]{64}')
TRIGGER = re.compile('[a-zA-Z0-9_-]{1,48}')
BASE = 'diffusion_models/anima-base-v1.0.safetensors'


def _db(root):
    return Knowledge(root/'Logs/platform/knowledge.sqlite3')


def _base(root):
    return next(x['sha256'] for x in store.read(root/'studio-weights.json') if x['path']==BASE)


def metadata(root,path):
    """Read the bounded safetensors header. Never import pickle or user code."""
    if path.suffix!='.safetensors' or not 8<path.stat().st_size<=512*1024**2:
        raise ValueError('Нужны локальные веса персонажа в safetensors.')
    with path.open('rb') as f:
        n = int.from_bytes(f.read(8),'little')
        if not 0<n<min(8*1024**2,path.stat().st_size-8):
            raise ValueError('Повреждён заголовок адаптера.')
        data = json.loads(f.read(n))
    if not isinstance(data,dict):
        raise ValueError('Неверные данные адаптера.')
    meta = data.pop('__metadata__',{})
    if (not data or meta.get('kind')!='character' or meta.get('base')!=_base(root)
            or not TRIGGER.fullmatch(meta.get('trigger',''))
            or not SHA.fullmatch(meta.get('dataset','')) or not SHA.fullmatch(meta.get('trainer',''))
            or int(meta.get('steps',0))<1):
        raise ValueError('Нужен проверенный адаптер персонажа Anima Base.')
    prefix,suffix = 'diffusion_model.',('.alpha','.lora_A.weight','.lora_B.weight')
    if all(k.startswith('lora_unet_') for k in data):
        prefix,suffix = 'lora_unet_',('.alpha','.lora_down.weight','.lora_up.weight')
    layers = {k.removesuffix(suffix[1]) for k in data if k.startswith(prefix) and k.endswith(suffix[1])}
    if not layers or set(data)!={k+s for k in layers for s in suffix}:
        raise ValueError('Неверный состав слоёв адаптера персонажа.')
    return meta,len(layers)


def _identity(item):
    if item.get('source')=='atelier-manga':
        return fingerprint([KIND,VERSION,{k:v for k,v in item.items() if k!='id'}])
    return fingerprint([KIND,VERSION,item['anchor'],item['original'],item['sha256'],item['strength']])


def _file(root,record):
    sha = record['sha256']
    if not SHA.fullmatch(sha) or record['file']!='library/'+sha+'.safetensors':
        raise ValueError('Некорректная запись адаптера.')
    return local(root,library.LORAS/record['file'])


def _verify(root,r,*,source=None):
    path = _file(root,r) if source is None else source
    if digest(path)!=r['sha256']:
        raise ValueError('Изменились веса адаптера персонажа.')
    meta,layers = metadata(root,path)
    if (meta['trigger']!=r['trigger'] or meta['dataset']!=r['dataset'] or int(meta['steps'])!=r['steps']
            or (r.get('source') in ('atelier-local','atelier-manga') and meta['trainer']!=r.get('trainer'))
            or not (0<float(r['strength'])<=1.3)):
        raise ValueError('Сведения об обучении и профиль не совпадают.')
    return layers


def _copy(path,target,sha):
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.is_file():
        temp = target.with_name(target.name+'.'+uuid4().hex+'.tmp')
        shutil.copyfile(path,temp)
        if digest(temp)!=sha:
            raise ValueError('Не совпал отпечаток копии.')
        temp.rename(target)
    if digest(target)!=sha:
        raise ValueError('Существующая копия отличается и сохранена без изменений.')


def _register(root,profile,weights,db):
    key = profile['id']
    if profile.get('kind')!='character' or profile.get('version')!=VERSION or _identity(profile)!=key:
        raise ValueError('Идентификатор профиля изменился.')
    _,frame,receipt = store.frame(root,profile['anchor'])
    if (frame['id']=='page' or frame['sha256']!=profile['original']
            or profile['cast']!=receipt['request']['cast'] or profile['cast'] not in ('woman','man')):
        raise ValueError('Требуется исходный одиночный образ из Ателье.')
    if digest(weights)!=profile['sha256']:
        raise ValueError('Контрольная сумма адаптера не совпадает.')
    _copy(weights,_file(root,profile),profile['sha256'])
    _verify(root,profile)
    db = db or _db(root)
    previous = db.get(store.WORK,KIND,key)
    if previous:
        if previous.value!=profile or previous.status!='measured':
            raise ValueError('Такая ревизия уже зарегистрирована с другими данными.')
    else:
        db.append(store.WORK,KIND,key,profile,dict(source='atelier-local',version=VERSION),
                  status='measured',expected=0)
    return profile


def register(root,token,dataset,weights,name,strength=.88,*,db=None):
    """Bind a private experimental adapter to the exact observed portrait, never a work."""
    dataset = local(root/'Logs',dataset.absolute())
    weights = local(root/'Logs',weights.absolute())
    if not name.strip() or len(name)>70 or not 0<float(strength)<=1.3 or dataset.stat().st_size>8*1024**2:
        raise ValueError('Проверьте название, параметры и размер описания выборки.')
    meta,_ = metadata(root,weights)
    data = store.read(dataset)
    if (data.get('kind')!='character' or meta['dataset']!=digest(dataset)
            or data.get('trigger')!=meta['trigger']):
        raise ValueError('Адаптер обучен на другой выборке.')
    _,anchor,receipt = store.frame(root,token)
    hashes = set()
    for r in data['samples']:
        for key in ('image','mask'):
            if not r.get(key) and key=='mask':
                continue
            path = local(dataset.parent,Path(r[key]))
            if digest(path)!=r['sha256' if key=='image' else 'mask_sha256']:
                raise ValueError('Изменился один из обучающих примеров.')
        if not SHA.fullmatch(r['page_sha256']):
            raise ValueError('Нет контрольной суммы оригинала.')
        if r.get('source') and digest(local(root,Path(r['source'])))!=r['page_sha256']:
            raise ValueError('Изменился исходник обучения.')
        hashes.add(r['page_sha256'])
    holdout = sorted(set(data.get('holdout',())))
    if anchor['sha256'] not in hashes or hashes.intersection(holdout) or not all(SHA.fullmatch(t) for t in holdout):
        raise ValueError('Проверьте привязку портрета и разделение контрольных кадров.')
    sha = digest(weights)
    item = dict(kind='character',version=VERSION,source='atelier-local',anchor=token,original=anchor['sha256'],
                cast=receipt['request']['cast'],name=name.strip(),strength=float(strength),sha256=sha,
                file='library/'+sha+'.safetensors',steps=int(meta['steps']),samples=len(data['samples']),
                trainer=meta['trainer'],dataset=meta['dataset'],trigger=meta['trigger'],holdout=holdout)
    item['id'] = _identity(item)
    return _register(root,item,weights,db)


def _inventory(directory, record):
    """Bound the archive to the generated series. Never follow a filename from JSON."""
    run,sep,key = record['anchor'].partition('.')
    if not sep or not store.RUN.fullmatch(run) or not store.ITEM.fullmatch(key) or key=='page':
        raise ValueError('Неизвестный портрет в копии профиля.')
    manifest = local(directory,Path('receipt.json'))
    if manifest.stat().st_size>8*1024**2:
        raise ValueError('Слишком большое описание серии.')
    receipt = store.read(manifest)
    if (receipt.get('run')!=run or receipt.get('version')!=store.plan.VERSION
            or receipt['request']['cast']!=record['cast'] or record['cast'] not in ('woman','man')):
        raise ValueError('Другая серия или версия Ателье.')
    files = {'receipt.json':digest(manifest)}
    for frame in receipt['frames']:
        name = frame['id']+'.png'
        if not store.ITEM.fullmatch(frame['id']) or name in files:
            raise ValueError('Некорректный номер кадра.')
        path = local(directory,Path(name))
        if (not path.is_file() or path.stat().st_size>100*1024**2 or digest(path)!=frame['sha256']):
            raise ValueError('В копии изменился кадр '+name)
        files[name] = frame['sha256']
    if files.get(key+'.png')!=record['original']:
        raise ValueError('Исходный портрет не совпадает с профилем.')
    return run,files


def _seal(path, data):
    if not path.exists():
        with path.open('x',encoding='utf8') as f:
            json.dump(data,f,indent=2,ensure_ascii=False)
    if store.read(path)!=data:
        raise ValueError('Предыдущая копия отличается и сохранена без изменений.')


def _bundle(files, manifest):
    return dict(format='atelier-local-1',files=files,profile=digest(manifest))


def backup(root,item):
    if item.get('source')=='atelier-manga':
        from . import atelier_learned
        return atelier_learned.backup(root,item)
    _verify(root,item)
    if item['id']!=_identity(item):
        raise ValueError('Идентификатор профиля изменился.')
    path,_,_ = store.frame(root,item['anchor'])
    _,files = _inventory(path.parent,item)
    dst = local(root,Path('Result/Recovery/Atelier')/item['id'])
    dst.mkdir(parents=True,exist_ok=True)
    _copy(_file(root,item),local(dst,Path('character.safetensors')),item['sha256'])
    manifest = local(dst,Path('profile.json'))
    _seal(manifest,item)
    for name,sha in files.items():
        _copy(local(path.parent,Path(name)),local(dst,Path('series')/name),sha)
    _seal(local(dst,Path('bundle.json')),_bundle(files,manifest))
    return dst


def restore(root,directory,*,db=None):
    if directory.drive.startswith('\\\\'):
        raise ValueError('Нужен локальный каталог.')
    manifest = local(directory,Path('profile.json'))
    if manifest.stat().st_size>8*1024**2:
        raise ValueError('Слишком большой профиль.')
    record = store.read(manifest)
    if record.get('source')=='atelier-manga':
        from . import atelier_learned
        return atelier_learned.restore(root,directory,record,db=db)
    path = local(directory,Path('character.safetensors'))
    _verify(root,record,source=path)
    if record.get('id')!=_identity(record) or record.get('kind')!='character' or record.get('version')!=VERSION:
        raise ValueError('Идентификатор профиля изменился.')
    bundle = local(directory,Path('bundle.json'))
    if bundle.is_file():
        source = local(directory,Path('series'))
        run,files = _inventory(source,record)
        if store.read(bundle)!=_bundle(files,manifest):
            raise ValueError('Файлы не совпадают с описью резервной копии.')
        target = local(root,store.AREA/run)
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            staging = local(target.parent,Path('.restore-'+uuid4().hex))
            staging.mkdir()
            for name,sha in files.items():
                _copy(local(source,Path(name)),staging/name,sha)
            staging.rename(target)
        elif _inventory(target,record)[1]!=files:
            raise ValueError('Существующая серия отличается и сохранена без изменений.')
    return _register(root,record,path,db=db)


def candidates(root,groups,token,*,db=None):
    """IDs are returned to the browser. The browser never supplies a weights path."""
    if not token or token.startswith('scan-'):
        return
    if token.startswith('learn-'):
        from . import atelier_learned
        yield from atelier_learned.options(root,token,db=db)
        return
    if token.startswith('card-'):
        repo = store.Studio(root)
        selection = next((v for t,v in store.approved(repo,groups) if t==token),None)
        if selection is None:
            raise ValueError('Перечитайте карточку персонажа.')
        card = selection['card']
        for r in library.catalog(repo,selection['work'],card).values():
            if r['kind']=='character' and r['owner']==card['id'] and r['source']=='trained':
                for key in r['anchors']:
                    repo.source_file(card['refs'][key])
                yield r
        return
    _,anchor,receipt = store.frame(root,token)
    if anchor['id']=='page' or receipt['request']['cast'] not in ('woman','man'):
        return
    for row in (db or _db(root)).latest(store.WORK,KIND):
        r = row.value
        if (row.status=='measured' and r.get('anchor')==token and r.get('version')==VERSION and
                r.get('original')==anchor['sha256'] and r['id']==_identity(r)):
            yield r


def menu(root,groups,token,*,db=None):
    options = []
    for r in candidates(root,groups,token,db=db):
        if not _file(root,r).is_file():
            continue
        options.append({k:r.get(k) for k in ('id','name','steps','samples','strength','cast')})
    return sorted(options,key=lambda o:(o['name'],o['steps'],o['id']))


def resolve(root,groups,request,*,db=None):
    key = request['profile']
    r = next((r for r in candidates(root,groups,request['first'],db=db) if r['id']==key),None)
    if not r or r.get('cast',request['cast'])!=request['cast']:
        raise ValueError('Этот профиль обучен для другого портрета или изменился.')
    layers = _verify(root,r)
    proof = {k:r[k] for k in ('id','name','source','sha256','steps','samples','dataset','strength','trigger')}
    return dict(proof,layers=layers,version=VERSION)


def attach(job,record):
    if job['backbone']!='base' or job.get('two_characters') or not job['refs']:
        raise ValueError('Личный профиль применяется к одной фигуре в Anima Base.')
    adapter = dict(file='library/'+record['sha256']+'.safetensors',sha256=record['sha256'],
                   strength=record['strength'])
    job.setdefault('adapters',[]).append(adapter)
    job['text'] = record['trigger']+', '+job['text']


def check_trace(job,proof,sha,profile=None):
    entries = proof.get('adapters')
    specs = job['adapters']
    if (proof.get('sha256')!=sha or proof.get('seed')!=job['seed'] or
            not isinstance(entries,list) or len(entries)!=len(specs)):
        raise ValueError('Не совпала запись о применении адаптеров.')
    for spec,row in zip(specs,entries):
        if (not isinstance(row,dict) or any(row.get(k)!=v for k,v in spec.items())
                or type(row.get('layers'))!=int or row['layers']<1 or type(row.get('tensors'))!=int
                or row['tensors']<row['layers']):
            raise ValueError('Не подтверждено применение всех адаптеров.')
    if profile:
        last = entries[-1]
        if (last['sha256']!=profile['sha256'] or last['strength']!=profile['strength']
                or last['layers']!=profile['layers'] or last['tensors']!=3*profile['layers']):
            raise ValueError('Не совпала версия или число слоёв адаптера персонажа.')
    return entries
