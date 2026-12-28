"""Local, append-only planning for one folder of colour or monochrome scans."""
import re
from pathlib import Path
import numpy as np
from PIL import Image
from .runtime import local,digest,fingerprint
from .moss_native import full_geometry
from .moss_colour_regions import tiled

VERSION='moss-author-native-02.1'
EXTENSIONS={'.png','.jpg','.jpeg','.webp'}


def ensure(ok,why):
    if not ok:
        raise ValueError(why)


def child(base,key):
    ensure(isinstance(key,str) and bool(key.strip()) and key.strip()==key and key not in ('.','..')
           and not key.endswith('.') and not any(c in key for c in r'\/:*?"<>|') and
           not any(ord(c)<32 for c in key),'Ожидается одно имя папки или файла.')
    target=local(base,Path(key))
    ensure(target.parent==base.resolve() and target.name==key,'Недопустимый путь.')
    return target


def natural(path):
    return [int(s) if s.isdecimal() else s.lower() for s in re.split(r'(\d+)',path.name)]


def books(home):
    return sorted((p.name for p in home.iterdir() if p.is_dir() and not p.is_symlink() and
                   not (hasattr(p,'is_junction') and p.is_junction()) and
                   any(v.is_file() and v.suffix.lower() in EXTENSIONS for v in p.iterdir())),
                  key=str.casefold)


def is_coloured(rgb):
    """Treat already coloured and partially coloured art as protected, including muted covers."""
    sample=rgb[::3,::3].astype('i2')
    strength=np.ptp(sample,axis=2)
    return bool((strength>22).mean()>=.002 or (strength>11).mean()>=.018)


def inventory(home,book):
    src=child(home,book)
    ensure(src.is_dir(),'Выберите одну папку книги внутри Input.')
    files=sorted((p for p in src.iterdir() if p.suffix.lower() in EXTENSIONS),key=natural)
    ensure(0<len(files)<=500,'В папке должно быть от 1 до 500 изображений.')
    rows=[]
    seen=set()
    for i,raw in enumerate(files):
        p=child(src,raw.name)
        ensure(p.is_file() and p.stem.casefold() not in seen,'Совпадают имена страниц без расширения.')
        seen.add(p.stem.casefold())
        with Image.open(p) as pic:
            ensure(getattr(pic,'n_frames',1)==1 and min(pic.size)>=240 and max(pic.size)<=8192,
                   'Проверьте размер или число кадров у '+p.name)
            ensure(pic.getexif().get(274,1) in (1,None),'Сначала сохраните поворот в отдельной копии '+p.name)
            size=list(pic.size)
            if 'A' in pic.getbands():
                ensure(pic.convert('RGBA').getchannel('A').getextrema()==(255,255),
                       'В книге есть прозрачность. Оригинал сохранён без изменений.')
            ensure('transparency' not in pic.info,'Нужна непрозрачная копия исходника.')
            coloured=is_coloured(np.asarray(pic.convert('RGB')))
        mode='preserve' if coloured else 'native'
        if not coloured:
            try:
                full_geometry(*size)
            except ValueError:
                mode='oversize'
        record=dict(book=book,position=i,name=p.stem,file=p.relative_to(home).as_posix(),sha256=digest(p),size=size)
        rows.append(dict(scan=record,mode=mode))
    return rows


def selection(rows,address=None,files=None):
    ensure(bool(address)!=bool(files),'Укажите номера страниц либо имена файлов.')
    if files:
        aliases={k.casefold():i for i,row in enumerate(rows)
                 for k in (row['scan']['name'],Path(row['scan']['file']).name)}
        ensure(all(name.casefold() in aliases for name in files),'Нет такого файла в этой книге.')
        indices={aliases[name.casefold()] for name in files}
    elif address.strip()=='*':
        indices=set(range(len(rows)))
    else:
        indices=set()
        for value in address.split(','):
            word=value.strip()
            ensure(re.fullmatch(r'[0-9]{1,4}(-[0-9]{1,4})?',word),'Пример выбора страниц — 1,3-5.')
            span=[int(v)-1 for v in word.split('-')]
            ensure(0<=span[0]<=span[-1]<len(rows),'Номер страницы за границей книги.')
            indices.update(range(span[0],span[-1]+1))
    ensure(indices,'Не выбрано ни одной страницы.')
    return sorted(indices)


def variants(rows,selected):
    """Unique inputs may vote once. Duplicates are copies of the same accepted page."""
    by_hash={}
    refs={}
    for i,item in enumerate(rows):
        if item['mode']=='native':
            first=by_hash.setdefault(item['scan']['sha256'],i)
            if i in selected:
                refs[i]=first
    return refs


def route(rows,author):
    return 'moss-book-'+fingerprint(dict(version=VERSION,inputs=rows,profile=author))[:20]


def usable(mask,targets):
    """Use exactly the regulator's coverage test, even at padded image edges."""
    ensure(mask.ndim==2 and mask.dtype==np.uint8,'Неверный формат маски.')
    keys=set()
    active=False
    for target in targets:
        key=target['key']
        field=mask==key
        ensure(isinstance(key,int) and 1<=key<=254 and key not in keys and
               field.sum()==target['pixels'] and field.any(),'Неверно подтверждена область подсказки.')
        keys.add(key)
        active|=tiled(field)>=7
    ensure(set(map(int,np.unique(mask)))-{0}==keys,'Есть цветовые области без владельца.')
    return bool(active)
