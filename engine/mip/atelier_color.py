"""Link an optional MOSS+ colour hypothesis to a verified original portrait.

The anchor remains the original for identity and LoRA selection. No generated
colour is ever written to a card, training sample or automatic chapter memory.
"""
from io import BytesIO
import hashlib
from pathlib import Path
import re

from PIL import Image,ImageOps

from . import atelier_learned as learned, atelier_originals as scans
from . import atelier_profiles as profiles, atelier_store as store
from .runtime import digest, fingerprint, local


VERSION = 'portrait-color-1'
KIND = 'generation.portrait_color'
AREA = Path('Logs/platform/atelier-colors')
RECOVERY = Path('Result/Recovery/AtelierColors')
TOKEN = re.compile('tint-[a-f0-9]{64}')
SHA = scans.SCAN


def anchor(token):
    return isinstance(token,str) and bool(scans.ID.fullmatch(token) or learned.LEARNED.fullmatch(token))


def _id(data):
    return 'tint-'+fingerprint({k:v for k,v in data.items() if k!='id'})


def _check(row):
    if (row['version']!=VERSION or row['status']!='hypothesis' or row['id']!=_id(row)
            or not anchor(row['anchor']) or type(row['adult']) is not bool
            or not re.fullmatch(r'moss-plus-[0-9]+(?:[.][0-9]+){1,2}',row['engine'])
            or any(not SHA.fullmatch(row[k]) for k in ('page','output','run','report','parent',
                                                       'models','source','sha256','settings'))
            or len(row['size'])!=2 or len(row['dimensions'])!=2
            or any(type(n)!=int or n<=0 for n in row['size']+row['dimensions'])
            or max(row['size'])>4096
            or not isinstance(row['matte'],str)
            or (row['matte'] and (not SHA.fullmatch(row['matte']) or not row['anchor'].startswith('learn-')))):
        raise ValueError('Недействительная версия цветного портрета.')
    scans.bounds(row['rect'],row['dimensions'])


def _source(root,groups,token,*,book=None,db=None):
    if scans.ID.fullmatch(token):
        pic,info = scans.choose(root,groups,token,book=book,db=db)
    else:
        pic,info = learned.choose(root,token,db=db)
    return pic,info


def _match(record,info):
    return (info.get('id')==record['anchor'] and info['rect']==record['rect']
            and record['adult']==info.get('adult',False)
            and info.get('original',info.get('page'))==record['page']
            and info.get('original',info.get('sha256'))==record['source'])


def _raster(path,sha,*,png=False):
    if path.stat().st_size>256*1024**2:
        raise ValueError('Слишком большая страница.')
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest()!=sha:
        raise ValueError('Страница изменилась после прогона.')
    with Image.open(BytesIO(blob)) as opened:
        if ((png and (opened.format!='PNG' or opened.mode!='RGB'))
                or opened.width*opened.height>46_000_000 or getattr(opened,'n_frames',1)!=1):
            raise ValueError('Для образца нужен один кадр. Раскраска должна быть в RGB PNG.')
        im = ImageOps.exif_transpose(opened)
        if 'A' in im.getbands() or 'transparency' in im.info:
            rgba = im.convert('RGBA')
            im = Image.new('RGB',rgba.size,'white')
            im.paste(rgba,mask=rgba.getchannel('A'))
        return im.convert('RGB')


def read_run(root,path):
    """CLI only. Link a completed clean, non-fallback MOSS+ run by two reports."""
    path = local(root/'Logs',path.absolute())
    if path.name!='run.json' or path.stat().st_size>24*1024**2:
        raise ValueError('Укажите журнал одной страницы run.json.')
    run_sha = digest(path)
    run = store.read(path)
    cfg,cp = run['config'],run['color_pass']
    page,output = run['source_hash'],run['output_hash']
    if (run['personal_guidance'] is not False or cfg['personal_guidance'] is not False
            or cfg['fix_memory'] is not False or cfg['character_studio'] is not False
            or run['chapter']['approved'] is not False or run['ink_errors']!=0 or cp['ink_errors']!=0
            or not cfg['color_engine']==cp['requested_mode']==cp['mode']=='moss_plus'
            or cp['page']!=page or 'moss_plus' not in cp or 'moss' not in cp):
        raise ValueError('Нужен проверенный MOSS+ без анкет, Fix, палитр Studio и отката.')
    base,extra = cp['moss'],cp['moss_plus']
    for entry,ref in [(base,'report.json'),(extra,'plus/report.json')]:
        if entry['page']['passed'] is not True:
            raise ValueError('Итоговая проверка геометрии не пройдена.')
        report = local(path.parent,Path('color-engine/moss')/ref)
        if report.stat().st_size>24*1024**2 or digest(report)!=entry['report_sha256']:
            raise ValueError('Изменился отчёт MOSS.')
        raw = store.read(report)
        if (raw.get('source')!=page or raw.get('status')!='hypothesis'
                or not raw.get('checks') or any(r.get('passed') is not True for r in raw['checks'])
                or any(entry.get(k)!=raw[k] for k in ('source','status','version'))
                or any(entry[k]!=raw[k] for k in raw.keys() & entry.keys() if k!='portraits')
                or ('weights' if entry is base else 'parent') not in raw):
            raise ValueError('Отчёт другой версии или страницы.')
    if (extra['parent']!=base['report_sha256'] or extra['version']!=cp['version']
            or extra.get('warnings') or not base['weights'] or digest(path)!=run_sha):
        raise ValueError('Нарушена связь MOSS и итоговой страницы.')
    src = local(root/'input',Path(run['source']))
    dst = local(root,Path(run['output']))
    if (not (dst.is_relative_to((root/'Result').resolve()) or dst.is_relative_to((root/'Logs').resolve()))
            or any(s.casefold()=='study' for s in src.relative_to((root/'input').resolve()).parts)):
        raise ValueError('Требуется страница из Input и локальный результат.')
    before,after = _raster(src,page),_raster(dst,output,png=True)
    if before.size!=after.size:
        raise ValueError('Масштаб результата изменился.')
    info = dict(page=page,output=output,run=run_sha,parent=base['report_sha256'],engine=extra['version'],
                report=extra['report_sha256'],models=fingerprint(base['weights']),settings=fingerprint(cfg),
                dimensions=list(before.size))
    return before,after,info


def _matte(file,rect):
    import numpy as np
    x,y,r,b = rect
    h,w = b-y,r-x
    if w*h>16_777_216 or file.stat().st_size!=w*h*4:
        raise ValueError('Размер маски не совпадает с исходным фрагментом.')
    raw = file.read_bytes()
    arr = np.frombuffer(raw,dtype='<f4').reshape(h,w,1)
    if not np.isfinite(arr).all() or arr.min()<0 or arr.max()>1:
        raise ValueError('Недопустимая прозрачность в маске.')
    return arr,hashlib.sha256(raw).hexdigest()


def _cut(im,rect,size,alpha):
    piece = im.crop(rect)
    if alpha is not None:
        import numpy as np
        pixels = np.rint(np.asarray(piece)*alpha+252*(1-alpha)).clip(0,255).astype('uint8')
        piece = Image.fromarray(pixels)
    if piece.size!=size:
        piece = piece.resize(size,Image.Resampling.LANCZOS)
    piece.info.clear()
    return piece


def _folder(root,token,*,backup=False):
    if not TOKEN.fullmatch(token):
        raise ValueError('Недопустимый код варианта.')
    return local(root,(RECOVERY if backup else AREA)/token)


def _cached(root,record):
    return local(_folder(root,record['id']),Path('portrait.png'))


def _put(root,row,data,db):
    _check(row)
    if hashlib.sha256(data).hexdigest()!=row['sha256']:
        raise ValueError('Копия цветного фрагмента изменилась.')
    key = row['id']
    old = db.get(store.WORK,KIND,key)
    if old and (old.status!='hypothesis' or row!=old.value):
        raise ValueError('Вариант с этим кодом уже занят.')
    file = _cached(root,row)
    file.parent.mkdir(parents=True,exist_ok=True)
    if not file.exists():
        with file.open('xb') as f:
            f.write(data)
    if list(learned._portrait(file,row['sha256']).size)!=row['size']:
        raise ValueError('Формат цветного фрагмента изменился.')
    if not old:
        db.append(store.WORK,KIND,key,row,dict(source='moss-plus',version=VERSION,report=row['report']),
                  status='hypothesis',expected=0)
    return row


def _pair(root,base,info,run,db,matte):
    before,after,proof = run
    token = info['id']
    box = scans.bounds(info['rect'],before.size)
    alpha,signature = None,''
    if matte is not None:
        if not learned.LEARNED.fullmatch(token):
            raise ValueError('Маска относится к учебному фрагменту.')
        alpha,signature = _matte(local(root/'Logs',matte.absolute()),box)
    if (min(base.size)<32 or max(base.size)>4096 or
            info.get('original',info.get('page'))!=proof['page']
            or base.tobytes()!=_cut(before,box,base.size,alpha).tobytes()):
        raise ValueError('Исходные пиксели фрагмента не совпадают. Для вырезанного образца нужна та же маска.')
    fresh = _cut(after,box,base.size,alpha)
    buf = BytesIO()
    fresh.save(buf,'PNG')
    data = buf.getvalue()
    row = dict(proof,version=VERSION,status='hypothesis',anchor=token,rect=box,
               source=info.get('original',info.get('sha256')),adult=info.get('adult',False),
               size=list(fresh.size),matte=signature,sha256=hashlib.sha256(data).hexdigest())
    row['id'] = _id(row)
    return _put(root,row,data,db)


def register(root,groups,path,*,token='',matte=None,book=None,db=None):
    """Without an explicit ID, consider both crops of all scanned faces from exactly this page."""
    if token and not anchor(token):
        raise ValueError('Укажите оригинал из главы или учебный фрагмент.')
    if matte is not None and not learned.LEARNED.fullmatch(token):
        raise ValueError('Для маски выберите учебный фрагмент.')
    db = db or profiles._db(root)
    run = read_run(root,path)
    if token:
        base,info = _source(root,groups,token,book=book,db=db)
        return [_pair(root,base,info,run,db,matte)]
    if book is None:
        book = scans.catalogue(root,groups,db=db)
    matched = []
    for key,item in book.items():
        if item['info']['original']==run[2]['page']:
            pic,info = _source(root,groups,key,book=book,db=db)
            if min(pic.size)>=32 and max(pic.size)<=4096:
                matched.append(_pair(root,pic,info,run,db,None))
    return matched


def menu(root,groups,token,*,book=None,db=None):
    if not anchor(token):
        return []
    db = db or profiles._db(root)
    _,info = _source(root,groups,token,book=book,db=db)
    items = []
    for rev in db.latest(store.WORK,KIND):
        row = rev.value
        if row.get('anchor')!=token or rev.status!='hypothesis':
            continue
        try:
            _check(row)
            if _match(row,info) and digest(_cached(root,row))==row['sha256']:
                items.append(dict(id=row['id'],engine=row['engine'],code=row['output'][:8],
                                  adult=row['adult'],status='hypothesis'))
        except (OSError,ValueError,TypeError,KeyError):
            continue
    return sorted(items,key=lambda q:(q['engine'],q['code'],q['id']),reverse=True)


def choose(root,info,token,*,db=None):
    if not TOKEN.fullmatch(token):
        raise ValueError('Неверный код цветного фрагмента.')
    rev = (db or profiles._db(root)).get(store.WORK,KIND,token)
    if not rev or rev.status!='hypothesis' or rev.value['id']!=token:
        raise ValueError('Этот вариант больше не существует.')
    row = rev.value
    _check(row)
    if not _match(row,info):
        raise ValueError('Цветной образец относится к другому портрету.')
    pic = learned._portrait(_cached(root,row),row['sha256'])
    if list(pic.size)!=row['size']:
        raise ValueError('Изменились размеры образца.')
    return pic,dict(info,tint=row)


def preview(root,groups,token,variant,*,book=None,db=None):
    if not anchor(token):
        raise ValueError('Нужен оригинальный портрет.')
    _,info = _source(root,groups,token,book=book,db=db)
    pic,_ = choose(root,info,variant,db=db)
    pic.thumbnail((300,330),Image.Resampling.LANCZOS)
    buf = BytesIO()
    pic.save(buf,'JPEG',quality=90)
    return buf.getvalue()


def backup(root,row):
    _check(row)
    folder = _folder(root,row['id'],backup=True)
    folder.mkdir(parents=True,exist_ok=True)
    profiles._copy(_cached(root,row),local(folder,Path('portrait.png')),row['sha256'])
    profiles._seal(local(folder,Path('proof.json')),row)
    return folder


def restore(root,directory,*,db=None):
    """An archive is inert until the identical source is available again."""
    directory = local(root/RECOVERY,directory.absolute())
    file = local(directory,Path('proof.json'))
    if file.stat().st_size>64*1024:
        raise ValueError('Слишком большое описание образца.')
    row = store.read(file)
    _check(row)
    if directory.name!=row['id']:
        raise ValueError('Код образца не совпадает с именем каталога.')
    image = local(directory,Path('portrait.png'))
    learned._portrait(image,row['sha256'])
    return _put(root,row,image.read_bytes(),db or profiles._db(root))
