"""Validate original-only identity evidence and MOSS+ material/ownership maps."""
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import atelier_color, book_palette as palette, cast_index, color_engine
from .runtime import digest, fingerprint, local


def _bytes(path,expected,limit=24):
    if path.stat().st_size>limit*1024**2:
        raise ValueError('Слишком большой файл для сверки палитры.')
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=expected:
        raise ValueError('Файл изменился после анализа главы.')
    return data


def _map(folder,name,expected,size,*,ids=False):
    data = _bytes(local(folder,Path(name+'.png')),expected,128)
    with Image.open(BytesIO(data)) as img:
        modes = ('I;16','L','I') if ids else ('L',)
        if img.format!='PNG' or img.mode not in modes or img.size!=size or img.n_frames!=1:
            raise ValueError('Карта не совпадает с исходным листом.')
        return np.array(img)


def _box(rect,size):
    x,y,r,b = rect
    if (any(type(n)!=int for n in rect) or not 0<=x<r<=size[0] or not 0<=y<b<=size[1]):
        raise ValueError('Недопустимая область головы или лица.')


def _membership(index):
    roster = {}
    seen = set()
    for group in index['groups']:
        if (group['id'] in seen or group['status']!='hypothesis' or not group['members']):
            raise ValueError('Противоречивые группы в указателе.')
        seen.add(group['id'])
        for key in group['members']:
            if key in roster:
                raise ValueError('У портрета несколько владельцев.')
            roster[key] = (group['id'],group['block'])
    portraits = {}
    for entry in index['portraits']:
        key = entry['id']
        group,block = roster[key]
        page = index['pages'][entry['offset']-1]
        if (key in portraits or entry['status']!='hypothesis' or entry['offset']!=page['offset']
                or entry['page']!=page['page'] or block!=page['block'] or 'duplicate_of' in page):
            raise ValueError('Портрет или раздел главы не совпадает.')
        _box(entry['face'],page['size'])
        _box(entry['head'],page['size'])
        portraits[key] = dict(entry,group=group)
    if set(roster)!=set(portraits):
        raise ValueError('В указателе пропущен портрет.')
    return portraits


def read_index(root,path,files,db):
    path = local(root,Path(path).absolute())
    if (path.name!='cast.json' or not any(path.is_relative_to((root/s).resolve()) for s in ('Logs','Result'))):
        raise ValueError('Нужен локальный указатель cast.json.')
    sha = digest(path)
    index = json.loads(_bytes(path,sha,64))
    files,work = cast_index.validate_files(root,files)
    if (index['version']!=cast_index.VERSION or index['method']!=cast_index.book.VERSION
            or index['source_only'] is not True or index['status']!='hypothesis' or index['work']!=work
            or len(files)!=len(index['pages']) or type(index['revision'])!=int or index['revision']<1):
        raise ValueError('Нужен указатель оригиналов для той же главы.')
    value = db.get(work,cast_index.KIND,index['entity'],version=index['revision'])
    if (not value or value.status!='hypothesis' or value.provenance['source']!='source-scans'
            or fingerprint(value.value)!=fingerprint({k:v for k,v in index.items() if k!='revision'})):
        raise ValueError('Нет соответствующей версии указателя в локальной базе.')
    for i,(file,entry) in enumerate(zip(files,index['pages']),1):
        if entry['offset']!=i or entry['file']!=file.name or digest(file)!=entry['page']:
            raise ValueError('Исходник, порядок или набор страниц изменился.')
    if len({p['page'] for p in index['pages']})<4:
        raise ValueError('Нужно хотя бы четыре разных страницы одной главы.')
    return index,_membership(index),sha


@dataclass
class Source:
    record: Path
    original: Path
    output: Path
    proof: dict
    panels: list
    observations: list

    def verify(self):
        for file,key in [(self.record/'run.json','run'),(self.original,'page'),(self.output,'output')]:
            if digest(file)!=self.proof[key]:
                raise ValueError('Страница или журнал изменились во время сверки.')


def open_page(root,record,original,entry,roster):
    record = local(root/'Logs',Path(record).absolute())
    path = local(record,Path('run.json'))
    job = json.loads(path.read_bytes())
    if job.get('color_pass',{}).get('mode')=='original':
        # A copied cover belongs in the book, but is not a hair observation.
        from .moss_direct_job import existing_colour
        out = local(root/'Result',Path(job['output']))
        page = job['source_hash']
        if (job.get('color_engine')!='moss_plus' or job.get('personal_guidance') is not False
                or job.get('independent') is not False or job.get('review_skipped') or job.get('jpg')
                or job['config']['format']!='PNG' or job['config']['mode']!='chapter'
                or local(root/'input',Path(job['source']))!=original or page!=entry['page']
                or digest(original)!=page or digest(out)!=job['output_hash'] or not existing_colour(original)):
            raise ValueError('Не подтверждено происхождение цветной страницы.')
        with Image.open(original) as before,Image.open(out) as after:
            src = ImageOps.exif_transpose(before)
            if (after.format!='PNG' or src.size!=after.size or
                    src.convert('RGBA').tobytes()!=after.convert('RGBA').tobytes()):
                raise ValueError('Изменились цвета обложки.')
            proof = dict(engine='colour-scan-1',page=page,output=job['output_hash'],
                         dimensions=list(src.size),run=digest(path))
        return Source(record,original,out,proof,[],[]),None
    source,after,info = atelier_color.read_run(root,path)
    raw = json.loads(_bytes(path,info['run']))
    if (info['page']!=entry['page'] or local(root/'input',Path(raw['source']))!=original
            or info['engine'] not in ('moss-plus-1.3','moss-plus-1.4','moss-plus-1.4.1','moss-plus-1.5','moss-plus-1.6','moss-plus-1.7','moss-plus-1.8','moss-plus-1.9')
            or raw.get('independent') is not False
            or raw['config']['mode']!='chapter' or raw['config']['format']!='PNG'
            or raw.get('review_skipped') or raw.get('jpg')):
        raise ValueError('Нужна полная чистая глава MOSS+ 1.3, 1.4, 1.4.1, 1.5, 1.6, 1.7 или 1.8 в PNG без пропущенных страниц.')
    size = source.size
    output = local(root,Path(raw['output']))
    moss = local(record,Path('color-engine/moss'))
    plus = local(moss,Path('plus'))
    base = json.loads(_bytes(local(moss,Path('report.json')),info['parent']))
    final = json.loads(_bytes(local(plus,Path('report.json')),info['report']))
    layout = json.loads(_bytes(local(moss,Path('layout.json')),base['layout']['sha256']))
    if layout['source']!=info['page'] or (entry.get('size') and tuple(entry['size'])!=size):
        raise ValueError('Перепутаны слои страницы.')
    levels = {v['panel']:v['light'] for v in final['light']['rows']}
    rows = []
    used = set()
    for slot,item in enumerate(base['portraits'],1):
        key = item['id']
        if (key in used or item['status']!='hypothesis' or item['page']!=info['page']):
            raise ValueError('Повтор или подмена портрета в раскраске.')
        used.add(key)
        for rect in ('head','face'):
            _box(item[rect],size)
        match = roster.get(key)
        group = None
        if match and not entry.get('duplicate_of'):
            if any(match[k]!=item[k] for k in ('page','head','face')):
                raise ValueError('Сместились координаты портрета в указателе.')
            group = match['group']
        rows.append(dict(id=key,page=item['page'],head=item['head'],face=item['face'],
                         slot=slot,group=group,light=levels.get(item.get('frame'))))
    for panel in layout['panels']:
        _box(panel['rect'],size)
    if not final.get('model',{}).get('scan'):
        raise ValueError('Для сверки главы нужен подтверждённый снимок карты материалов.')
    gray = _map(moss,'scan',final['model']['scan'],size)
    lock = color_engine.protected(gray,raw)|color_engine.lettering(gray,raw)
    # Reconsidered margins may not become palette evidence or be corrected twice.
    if info['engine'] in ('moss-plus-1.5','moss-plus-1.6','moss-plus-1.7','moss-plus-1.8','moss-plus-1.9'):
        for box in [*raw.get('boxes',[[],[]])[1],*[q['rect'] for q in layout.get('texts',[])]]:
            _box(box,size)
            x,y,r,b = box
            lock[y:b,x:r] = True
    maps = final['maps']
    sheet = palette.Sheet(gray,np.array(after),lock,_map(plus,'materials',maps['materials'],size),
                          _map(moss,'claims',base['claims'],size,ids=True),
                          _map(plus,'owners',maps['owners'],size,ids=True),
                          _map(plus,'strength',maps['strength'],size),rows)
    seen = [] if entry.get('duplicate_of') else [palette.observe(sheet,r) for r in rows if r['group']]
    return Source(record,original,output,info,layout['panels'],seen),sheet
