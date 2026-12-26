"""Read-only portrait selection from the clean chapter analyser."""
from io import BytesIO
from pathlib import Path
import re

from PIL import Image,ImageOps

from . import cast_index
from .knowledge import Knowledge
from .runtime import digest,fingerprint,local
from .studio_cards import work_key


VERSION = 'chapter-portrait-1'
ID = re.compile('scan-[0-9a-f]{40}')
SCAN = re.compile('[0-9a-f]{64}')


def papers(root,groups):
    """Use only the current Guide inventory, never paths from the browser or a cast record."""
    inventory = {}
    folder = root/'input'
    for title,names in groups.items():
        parent = local(folder,Path(title))
        if any(s.casefold()=='study' for s in parent.relative_to(folder.resolve()).parts):
            continue
        work = work_key(folder,parent)
        files = inventory.setdefault(work,{})
        for name in names:
            if Path(name).name!=name or Path(name).suffix.lower() not in ('.png','.jpg','.jpeg','.webp'):
                continue
            path = local(parent,Path(name))
            if path.parent!=parent or not path.is_file():
                continue
            files.setdefault(name,[]).append((title,path))
    return inventory


def bounds(box,size):
    if (len(box)!=4 or not all(type(v)==int for v in box) or
            not (0<=box[0]<box[2]<=size[0] and 0<=box[1]<box[3]<=size[1])):
        raise ValueError('Граница портрета выходит за страницу')
    return list(box)


def crop(head,size,wide):
    x,y,r,b = bounds(head,size)
    if not wide:
        return [x,y,r,b]
    dx = round((r-x)*.26)
    up = round((b-y)*.06)
    down = round((b-y)*.53)
    return [max(0,x-dx),max(0,y-up),min(size[0],r+dx),min(size[1],b+down)]


def entries(work,files,revision,seen,checks):
    data = revision.value
    if (revision.status!='hypothesis' or data.get('version')!=cast_index.VERSION
            or data.get('work')!=work or data.get('source_only') is not True
            or revision.provenance.get('source')!='source-scans'):
        return
    pages = {}
    for page in data['pages']:
        if page.get('duplicate_of') or not SCAN.fullmatch(page['page']):
            continue
        pair = None
        for title,path in files.get(page['file'],[]):
            if path not in checks:
                checks[path] = digest(path)
            if checks[path]==page['page']:
                pair = title,path
                break
        if pair:
            pages[page['offset']] = (page,*pair)
    portraits = {p['id']:p for p in data['portraits']}
    # Keep the chapter index numbering even when folders are listed in a different order.
    ordered = sorted(data['groups'],key=lambda g:(-len(g['members']),portraits[g['members'][0]]['offset']))
    for order,group in enumerate(ordered,1):
        for uid in group['members']:
            row = portraits[uid]
            if row['offset'] not in pages:
                continue
            page,title,path = pages[row['offset']]
            if page['page']!=row['page'] or row['status']!='hypothesis':
                continue
            face = bounds(row['face'],page['size'])
            head = bounds(row['head'],page['size'])
            key = fingerprint([VERSION,work,page['page'],head,face])
            if key in seen:
                continue
            seen.add(key)
            for wide in (False,True):
                rect = crop(head,page['size'],wide)
                token = 'scan-'+fingerprint([key,rect,wide])[:40]
                info = dict(kind='scan',status='hypothesis',version=VERSION,id=token,
                            work=work,original=page['page'],entity=data['entity'],revision=revision.number,
                            group=group['id'],portrait=uid,head=head,face=face,rect=rect,
                            offset=row['offset'],wide=wide)
                yield dict(info=info,path=path,size=page['size'],label=path.stem,folder=title,
                           order=order,area=(face[2]-face[0])*(face[3]-face[1]))


def catalogue(root,groups,*,db=None):
    if db is None:
        file = root/'Logs/platform/knowledge.sqlite3'
        if not file.is_file():
            return {}
        db = Knowledge(file)
    book,checks,seen = {},{},set()
    for work,members in papers(root,groups).items():
        for revision in db.latest(work,cast_index.KIND):
            for entry in entries(work,members,revision,seen,checks):
                book[entry['info']['id']] = entry
    return book


def menu(book):
    """Group IDs are hypotheses local to one run, not persistent character names."""
    buckets = {}
    rows = []
    for entry in book.values():
        info = entry['info']
        if info['wide']:
            continue
        group = info['entity'],info['group']
        key = info['entity'],info['portrait']
        used = buckets.setdefault(entry['folder'],{})
        if group not in used:
            number = entry['order']
            if number in used.values():
                number = max(used.values())+1
            used[group] = number
        row = dict(id=info['id'],group=used[group],
                   folder=entry['folder'],page=entry['label'],offset=info['offset'],
                   area=entry['area'],_key=key)
        rows.append(row)
    variants = {(e['info']['entity'],e['info']['portrait']):v for v,e in book.items() if e['info']['wide']}
    for row in rows:
        row['wide'] = variants[row.pop('_key')]
    return sorted(rows,key=lambda r:(r['folder'],r['group'],r['offset'],-r['area'],r['id']))


def picture(entry):
    """Decode the checked bytes rather than a thumbnail or an earlier painted output."""
    import hashlib
    file = entry['path']
    info = entry['info']
    if file.stat().st_size>256*1024**2:
        raise ValueError('Слишком большая исходная страница')
    raw = file.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=info['original']:
        raise ValueError('Страница изменилась. Пересоберите «Кто в главе».')
    with Image.open(BytesIO(raw)) as page:
        if getattr(page,'n_frames',1)!=1:
            raise ValueError('Для портрета нужна отдельная страница')
        page = ImageOps.exif_transpose(page)
        if list(page.size)!=entry['size']:
            raise ValueError('Изменились размеры исходной страницы')
        piece = page.crop(bounds(info['rect'],page.size))
        if 'A' in piece.getbands() or 'transparency' in piece.info:
            rgba = piece.convert('RGBA')
            piece = Image.new('RGB',rgba.size,'white')
            piece.paste(rgba,mask=rgba.getchannel('A'))
        out = piece.convert('RGB')
        out.info.clear()
        return out,dict(info)


def choose(root,groups,token,*,db=None,book=None):
    if not ID.fullmatch(token):
        raise ValueError('Некорректный код исходного портрета')
    index = catalogue(root,groups,db=db) if book is None else book
    if token not in index:
        raise ValueError('Нет портрета с таким исходником. Откройте «Оригиналы» заново.')
    # Even a cached preview may not resolve outside this input inventory.
    item = index[token]
    path = item['path']
    parent = local(root/'input',Path(item['folder']))
    if (path.name not in groups.get(item['folder'],()) or local(parent,Path(path.name))!=path
            or path.parent!=parent or token!=item['info']['id']):
        raise ValueError('Изменился путь исходной страницы')
    return picture(item)


def preview(root,groups,token,book):
    image,_ = choose(root,groups,token,book=book)
    image.thumbnail((260,290),Image.Resampling.LANCZOS)
    buffer = BytesIO()
    image.save(buffer,'JPEG',quality=90)
    return buffer.getvalue()
