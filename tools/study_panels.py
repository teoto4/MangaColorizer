"""Export an offline, shuffled panel study from clean, verified MOSS+ runs."""

import argparse
from collections import defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import secrets
import sys
import time

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip.color_compare import Gallery
from mip.runtime import digest, encode, fingerprint, local


VERSION = 'panel-study-1'
METHODS = ('legacy','precise','context','result')
NAMES = dict(legacy='Start 2.2',precise='Precise',context='Context 2.1')


def records(root,folders):
    """Select a complete run folder or a single numbered subfolder, never recurse."""
    found = []
    for path in folders:
        base = local(root/'Logs',path)
        if (base/'run.json').is_file():
            found.append(base)
        else:
            group = [p for p in base.iterdir() if p.name.isdigit() and p.is_dir()]
            if not group:
                raise ValueError('Нет обработанных страниц.')
            found.extend(sorted(group,key=lambda p:int(p.name)))
    return found


def frame(rect,size):
    if (not isinstance(rect,(tuple,list)) or len(rect)!=4 or
            not all(type(a) is int for a in rect) or
            not (0<=rect[0]<rect[2]<=size[0] and 0<=rect[1]<rect[3]<=size[1])):
        raise ValueError('Некорректная рамка проверки.')
    return tuple(rect)


def read_run(root,folder):
    base = local(root/'Logs',folder)
    log = local(base,Path('run.json'))
    job = json.loads(log.read_bytes())
    report = job['color_pass']
    if (job.get('personal_guidance') is not False or job['config'].get('fix_memory',True)
            or job.get('chapter',{}).get('approved') or job.get('review_skipped')
            or job.get('jpg') or report['mode']!='moss_plus' or report.get('moss_fallback')
            or job['config'].get('character_studio',True) or job['config']['format']!='PNG'):
        raise ValueError('Нужны завершённые страницы чистого MOSS+ в PNG.')
    work = base/'color-engine'
    plus = report['moss_plus']
    view = Gallery(root)
    images = {}
    evidence = {}
    def load(name,parent,target,h):
        k = view.image(parent,target,h)
        data = view.read(k)[0]
        with Image.open(BytesIO(data)) as im:
            img = ImageOps.exif_transpose(im).convert('RGB')
        if images and img.size!=images['scan'].size:
            raise ValueError('Размер страницы изменился.')
        images[name] = img
        evidence[name] = h
    load('scan',root/'input',Path(job['source']),job['source_hash'])
    load('legacy',base,work/'legacy.png',report['legacy_sha256'])
    load('precise',base,work/'precise.png',report['precise_sha256'])
    load('result',root/'Result',Path(job['output']),job['output_hash'])
    fallback = bool(report.get('context_fallback'))
    if fallback:
        if report['moss']['base']!='precise' or report.get('context_sha256'):
            raise ValueError('Не удалось проверить замену Context.')
        images['context'] = images['precise']
        evidence['context'] = evidence['precise']
    else:
        load('context',base,work/'context-2.1.png',report['context_sha256'])
    # An export identifies results by hash. Paths, prompts and the chapter title stay private.
    src = images['scan']
    detected = [frame(row['rect'],src.size) for row in job.get('color_panels',[])]
    sections = detected or [(0,0,*src.size)]
    row = dict(source=evidence['scan'],hashes=evidence,record=digest(log),
               context_fallback=fallback,version=plus['version'])
    return row,images,sections


def save_crop(dest,name,im,rect):
    crop = im.crop(rect)
    path = dest/(name+'.png')
    with path.open('xb') as f:
        clean = Image.frombytes('RGB',crop.size,crop.tobytes())
        clean.save(f,'PNG')
    return dict(url='images/'+path.name,sha=digest(path))


def build(root,folders,*,seed=None,regions=None,suffix=None):
    """Write fresh crops. Scores entered in the viewer never update project memory."""
    root = root.resolve()
    runs = records(root,folders)
    if not runs:
        raise ValueError('Нужна хотя бы одна страница.')
    chosen = defaultdict(list)
    if regions is not None:
        for q in regions:
            chosen[q['page']].append(q['rect'])
        if not chosen:
            raise ValueError('Пустой список рамок.')
    seed = secrets.randbits(48) if seed is None else seed
    rng = random.Random(seed)
    stub = suffix or time.strftime('%Y%m%d-%H%M%S')+'-'+secrets.token_hex(4)
    if not stub or not stub.replace('-','').isalnum() or len(stub)>72:
        raise ValueError('Некорректное имя проверки.')
    folder = local(root,root/'Result'/'PanelTests'/stub)
    folder.mkdir(exist_ok=False,parents=True)
    assets = folder/'images'
    assets.mkdir()
    entries = []
    cards = []
    seen = set()
    for i,base in enumerate(runs):
        row,imgs,default = read_run(root,base)
        page = row['source']
        if page in seen or (regions is not None and page not in chosen):
            raise ValueError('Дважды добавлена страница или отсутствуют рамки.')
        seen.add(page)
        entries.append(row)
        boxes = chosen[page] if regions is not None else default
        used = set()
        for j,box in enumerate(boxes):
            rect = frame(box,imgs['scan'].size)
            if rect in used:
                raise ValueError('Одна и та же область запрошена дважды.')
            used.add(rect)
            order = list(METHODS)
            rng.shuffle(order)
            number = str(len(cards)+1).zfill(4)
            images = [save_crop(assets,number+'-'+str(z),imgs[key],rect)
                      for z,key in enumerate(['scan',*order])]
            cards.append(dict(page=i,index=j+1,rect=rect,order=order,images=images))
    if regions is not None and set(chosen)!=seen:
        raise ValueError('Для части выбранных рамок отсутствует страница.')
    template = Path(__file__).with_suffix('.html')
    report = dict(protocol=VERSION,seed=seed,methods=NAMES,pages=entries,cards=cards,
                  code=digest(Path(__file__)),viewer=digest(template))
    report['study'] = fingerprint(report)
    payload = encode(report)
    with (folder/'protocol.json').open('x',encoding='utf8') as f:
        f.write(payload)
    html = template.read_text('utf8')
    if html.count('/*DATA*/null')!=1:
        raise ValueError('Изменился шаблон проверки.')
    escaped = payload.replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    dest = folder/'Сравнить.html'
    with dest.open('x',encoding='utf8') as f:
        f.write(html.replace('/*DATA*/null',escaped))
    return dest


def main():
    parser = argparse.ArgumentParser(description='Сравнение четырёх вариантов по одним и тем же кадрам')
    parser.add_argument('folders',type=Path,nargs='+',help='Папки прогонов внутри Logs')
    parser.add_argument('--seed',type=int)
    parser.add_argument('--regions',type=Path,help='Локальный JSON с полями page (SHA256 оригинала) и rect')
    args = parser.parse_args()
    regions = None
    if args.regions:
        regions = json.loads(local(ROOT,args.regions.absolute()).read_bytes())
    print(build(ROOT,[p.absolute() for p in args.folders],seed=args.seed,regions=regions))


if __name__=='__main__':
    main()
