"""Private, explicitly selected training examples from original manga.

The visible sample is a derived cutout, not a confirmed identity. The
registration step verifies the training set against Input. Replay uses an
immutable copy so moving the chapter cannot silently rebind a profile.
"""
from io import BytesIO
from pathlib import Path
import re

from PIL import Image,ImageOps

from . import atelier_profiles as ap, atelier_store as store, atelier_originals as originals
from .runtime import digest, fingerprint, local


KIND = 'generation.training_portrait'
VERSION = 'training-portrait-1'
LEARNED = re.compile('learn-[0-9a-f]{64}')
AREA = Path('Logs/platform/atelier-portraits')
ORIGIN = 'atelier-manga'


def _token(record):
    return 'learn-'+fingerprint([VERSION, record['source_page'], record['rect'], record['original'],
                                 record['cast'],record['adult']])


def _path(root,r):
    if not LEARNED.fullmatch(r['anchor']) or r['anchor']!=_token(r):
        raise ValueError('Оригинал и образец не связаны.')
    return local(root,AREA/(r['anchor']+'.png'))


def _portrait(file,sha):
    if file.stat().st_size>24*1024**2:
        raise ValueError('Слишком большое изображение портрета.')
    raw = file.read_bytes()
    import hashlib
    if hashlib.sha256(raw).hexdigest()!=sha:
        raise ValueError('Изменился обучающий фрагмент.')
    with Image.open(BytesIO(raw)) as im:
        if im.format!='PNG' or getattr(im,'is_animated',False) or not (32<=min(im.size)<=max(im.size)<=4096):
            raise ValueError('Нужен один фрагмент PNG.')
        im.load()
        rgb = im.convert('RGB')
        rgb.info.clear()
        return rgb


def _check(r):
    if (r['source']!=ORIGIN or r['version']!=ap.VERSION or r['kind']!='character'
            or r['format']!=VERSION or r['id']!=ap._identity(r) or _token(r)!=r['anchor']
            or r['cast'] not in ('woman','man') or type(r['adult']) is not bool
            or not r['name'].strip() or len(r['name'])>70 or not ap.SHA.fullmatch(r['original'])
            or not ap.SHA.fullmatch(r['source_page']) or not ap.SHA.fullmatch(r['trainer'])
            or not 1<=r['samples']<=4096 or r['source_page'] not in r['pages']
            or len(r['pages'])>r['samples'] or set(r['pages']).intersection(r['holdout'])
            or any(not ap.SHA.fullmatch(v) for v in r['pages']+r['holdout'])):
        raise ValueError('Неверные сведения о происхождении учебного портрета.')
    originals.bounds(r['rect'], r['page_size'])


def _store(root,record,image,weights,db):
    _check(record)
    sample = _path(root,record)
    target = ap._file(root,record)
    _portrait(image,record['original'])
    ap._verify(root,record,source=weights)
    db = db or ap._db(root)
    previous = db.get(store.WORK,KIND,record['id'])
    if previous and (previous.value!=record or previous.status!='measured'):
        raise ValueError('У этой версии уже есть другое описание.')
    ap._copy(image,sample,record['original'])
    ap._copy(weights,target,record['sha256'])
    if not previous:
        db.append(store.WORK,KIND,record['id'],record,
                  dict(source=ORIGIN,version=VERSION,dataset=record['dataset']),
                  status='measured',expected=0)
    return record


def register(root,dataset,weights,key,name,cast,strength=.88,*,adult=False,db=None):
    """Only for locally trained character adapters with original-page provenance."""
    dataset = local(root/'Logs',dataset.absolute())
    weights = local(root/'Logs',weights.absolute())
    if not key or not 0<float(strength)<=1.3 or dataset.stat().st_size>8*1024**2:
        raise ValueError('Проверьте образец и параметры профиля.')
    meta,_ = ap.metadata(root,weights)
    data = store.read(dataset)
    if (data.get('kind')!='character' or meta['dataset']!=digest(dataset)
            or data.get('trigger')!=meta['trigger'] or not 1<=len(data['samples'])<=4096):
        raise ValueError('Адаптер обучен на другой выборке.')
    pages = {}
    matches = []
    for row in data['samples']:
        loc = Path(row['source'])
        if loc.is_absolute() or loc.drive or any(s=='..' for s in loc.parts):
            raise ValueError('Нужен относительный путь к исходнику.')
        source = local(root/'input',local(root,loc))
        if source not in pages:
            with Image.open(source) as im:
                size = list(ImageOps.exif_transpose(im).size)
            pages[source] = (digest(source),size)
        page,size = pages[source]
        if page!=row['page_sha256']:
            raise ValueError('Исходник обучения изменился.')
        originals.bounds(row['rect'],size)
        for field in ('image','mask'):
            if field=='mask' and not row.get(field):
                continue
            name_in_set = Path(row[field])
            if name_in_set.is_absolute() or name_in_set.drive:
                raise ValueError('Файл вне обучающего набора.')
            file = local(dataset.parent,name_in_set)
            if digest(file)!=row['sha256' if field=='image' else 'mask_sha256']:
                raise ValueError('Обучающий фрагмент или маска изменились.')
        if row.get('key')==key:
            matches.append((row,size))
    if len(matches)!=1:
        raise ValueError('Выберите один однозначно заданный образец из выборки.')
    row,size = matches[0]
    sha = digest(weights)
    record = dict(source=ORIGIN,format=VERSION,kind='character',version=ap.VERSION,
                  name=name.strip(),cast=cast,adult=adult,source_page=row['page_sha256'],
                  rect=row['rect'],page_size=size,original=row['sha256'],pages=sorted({h for h,_ in pages.values()}),
                  file='library/'+sha+'.safetensors',sha256=sha,steps=int(meta['steps']),
                  trainer=meta['trainer'],dataset=meta['dataset'],trigger=meta['trigger'],
                  samples=len(data['samples']),holdout=sorted(set(data.get('holdout',[]))),strength=float(strength))
    record['anchor'] = _token(record)
    record['id'] = ap._identity(record)
    return _store(root,record,local(dataset.parent,Path(row['image'])),weights,db)


def options(root,token=None,*,db=None):
    if token is not None and not LEARNED.fullmatch(token):
        return
    for row in (db or ap._db(root)).latest(store.WORK,KIND):
        r = row.value
        if row.status!='measured' or (token and r.get('anchor')!=token):
            continue
        try:
            _check(r)
            path = _path(root,r)
            if path.is_file() and digest(path)==r['original']:
                yield r
        except (KeyError,ValueError,TypeError,OSError):
            continue


def catalogue(root,*,db=None):
    data = {}
    for r in options(root,db=db):
        token = r['anchor']
        item = data.setdefault(token,dict(id=token,name=r['name'],cast=r['cast'],adult=r['adult'],
                                          versions=0,pages=len(r['pages']),samples=r['samples']))
        if ap._file(root,r).is_file():
            item['versions'] += 1
    return sorted(data.values(),key=lambda x:(x['name'],x['id']))


def choose(root,token,*,db=None):
    r = next(options(root,token,db=db),None)
    if not r:
        raise ValueError('Этот учебный портрет больше недоступен.')
    image = _portrait(_path(root,r),r['original'])
    return image,dict(kind='training-sample',version=VERSION,status='hypothesis',cast=r['cast'],
                      id=token,adult=r['adult'],page=r['source_page'],rect=r['rect'],sha256=r['original'])


def image(root,token,preview):
    pic,_ = choose(root,token)
    out = BytesIO()
    if preview:
        pic.thumbnail((300,330),Image.Resampling.LANCZOS)
        pic.save(out,'JPEG',quality=87)
    else:
        pic.save(out,'PNG')
    return out.getvalue()


def _manifest(directory):
    return dict(format=VERSION,files={n:digest(local(directory,Path(n)))
                for n in ('profile.json','character.safetensors','sample.png')})


def backup(root,r):
    _check(r)
    ap._verify(root,r)
    dst = local(root,Path('Result/Recovery/Atelier')/r['id'])
    dst.mkdir(parents=True,exist_ok=True)
    ap._copy(_path(root,r),local(dst,Path('sample.png')),r['original'])
    ap._copy(ap._file(root,r),local(dst,Path('character.safetensors')),r['sha256'])
    ap._seal(local(dst,Path('profile.json')),r)
    ap._seal(local(dst,Path('bundle.json')),_manifest(dst))
    return dst


def restore(root,directory,r,*,db=None):
    _check(r)
    bundle = local(directory,Path('bundle.json'))
    if bundle.stat().st_size>4096 or store.read(bundle)!=_manifest(directory):
        raise ValueError('Нарушена целостность копии учебного профиля.')
    return _store(root,r,local(directory,Path('sample.png')),
                  local(directory,Path('character.safetensors')),db)


def _training_files(dataset,r):
    if dataset.stat().st_size>8*1024**2 or digest(dataset)!=r['dataset']:
        raise ValueError('Копия выборки не соответствует профилю.')
    data = store.read(dataset)
    if (data['kind']!='character' or data['trigger']!=r['trigger'] or len(data['samples'])!=r['samples']
            or sorted(set(data['holdout']))!=r['holdout']
            or sorted({t['page_sha256'] for t in data['samples']})!=r['pages']):
        raise ValueError('Состав обучающей выборки не совпадает с профилем.')
    files = {}
    total = 0
    for row in data['samples']:
        for key in ('image','mask'):
            if key=='mask' and not row.get(key):
                continue
            name = row[key]
            if not re.fullmatch(r'[A-Za-z0-9_-]{1,120}\.png',name):
                raise ValueError('В переносимой выборке поддерживаются только локальные образцы PNG без подкаталогов.')
            src = local(dataset.parent,Path(name))
            sha = row['sha256' if key=='image' else 'mask_sha256']
            total += src.stat().st_size
            if (total>2*1024**3 or src.stat().st_size>24*1024**2 or digest(src)!=sha
                    or files.setdefault(name,sha)!=sha):
                raise ValueError('Проверьте размер и контрольные суммы выборки.')
    if r['original'] not in files.values():
        raise ValueError('Учебный портрет отсутствует в выборке.')
    return files


def _training_info(root,r,items):
    meta,layers = ap.metadata(root,ap._file(root,r))
    return dict(format='atelier-training-1',profile=r['id'],dataset=r['dataset'],
                parameters=meta,layers=layers,files=items)


def backup_training(root,r,dataset):
    """Optional working set for training. Does not include full pages or holdout images."""
    folder = backup(root,r)
    dataset = local(root/'Logs',dataset.absolute())
    files = _training_files(dataset,r)
    dst = local(folder,Path('training'))
    # Never follow a subdirectory link outside the existing profile.
    for name,sha in files.items():
        ap._copy(local(dataset.parent,Path(name)),local(dst,Path(name)),sha)
    ap._copy(dataset,local(dst,Path('manifest.json')),r['dataset'])
    ap._seal(local(dst,Path('training.json')),_training_info(root,r,files))
    return verify_training(root,r,folder)


def verify_training(root,r,folder):
    _check(r)
    ap._verify(root,r)
    dataset = local(folder,Path('training/manifest.json'))
    files = _training_files(dataset,r)
    inventory = local(folder,Path('training/training.json'))
    if inventory.stat().st_size>8*1024**2 or store.read(inventory)!=_training_info(root,r,files):
        raise ValueError('Файлы для повторного обучения изменились.')
    return dataset
