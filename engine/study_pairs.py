"""Read-only pairing and geometry checks. No aligned pixels become training truth."""
from collections import defaultdict
from io import BytesIO
from pathlib import PurePosixPath
import hashlib

import cv2
import numpy as np
from PIL import Image

import registration


def pixels(data, limit=720):
    with Image.open(BytesIO(data), formats=['JPEG','PNG','WEBP']) as im:
        if im.width * im.height > 40_000_000 or getattr(im, 'is_animated', False):
            raise ValueError('Нужно одно статичное изображение до 40 Мп.')
        size = im.size
        im.thumbnail((limit,limit), Image.Resampling.LANCZOS)
        return size,np.asarray(im.convert('RGB'))


def measure(a, b, align=False):
    first,x = pixels(a)
    second,y = pixels(b)
    bw = cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)
    target = cv2.resize(y,bw.shape[::-1],interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(target,cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(bw,70,150)>0
    nearby = cv2.dilate(cv2.Canny(gray,70,150),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0
    result = dict(source=hashlib.sha256(a).hexdigest(),target=hashlib.sha256(b).hexdigest(),
                  size_match=first==second,edge_recall=round(float((edges&nearby).sum()/max(1,edges.sum())),5),
                  mean_gray_delta=round(float(cv2.absdiff(bw,gray).mean()),3),
                  bw_color=float((np.ptp(x,axis=2)>20).mean()),rgb_color=float((np.ptp(y,axis=2)>20).mean()))
    if align:
        # Keep the source lattice intact and adjust only a disposable copy of the colour.
        _,img = pixels(a,1920)
        _,color = pixels(b,1920)
        _,result['registration'] = registration.align(cv2.cvtColor(img,cv2.COLOR_RGB2GRAY),color)
    return result


def inspect_pairs(root, rows):
    groups = defaultdict(list)
    root = root.resolve()
    for row in rows:
        path = PurePosixPath(row['source'])
        if (len(path.parts)>1 and path.parts[0].casefold() in ('pair','pairs')
                and 'credit' not in row and 'sha256' in row):
            groups[path.with_suffix('').as_posix().casefold()].append(row)

    def content(record):
        path = (root/record['source']).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Путь за пределами Study.')
        with path.open('rb') as stream:
            data = stream.read(48*1024**2+1)
        if hashlib.sha256(data).hexdigest()!=record['sha256']:
            raise ValueError('Файл изменился после проверки.')
        return data

    result = []
    for name,pages in sorted(groups.items()):
        row = dict(name=name,files=[r['source'] for r in pages],confirmed=False)
        result.append(row)
        if len(pages)!=2 or sum(p['color_fraction']>.05 for p in pages)!=1:
            row['error']='Нужны два одноимённых файла с разными расширениями. Проверьте долю цвета.'
            continue
        mono,color = sorted(pages,key=lambda r:r['color_fraction'])
        row.update(bw=mono['source'],rgb=color['source'],overlap=mono.get('also_in_input',[]))
        try:
            row.update(measure(content(mono),content(color),align=True))
            if row['mean_gray_delta']<2 and row['size_match']:
                row['note']='Вход почти совпадает с обесцвеченной целью.'
            elif row['registration']['selected']<.60:
                row['note']='Слабое совпадение. Проверьте страницы и поля.'
            else:
                row['note']='Кандидат. Сверьте линии, текст и цвет вручную.'
        except (ValueError,OSError,cv2.error) as error:
            row['error']=str(error)[:160]
    return result
