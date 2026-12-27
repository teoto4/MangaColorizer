"""Pin explicitly selected pages and fill missing FLUX/MOSS layers, one GPU job at a time."""
from pathlib import Path
import argparse
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from colour_trial import read,save,checked,check,entry
from fusion_archive import Archive,work_size
from mip.runtime import digest,local
from mip import moss_direct_job,moss_native
import acquire_fusion as acquire
import paint


def pin(path):
    path=local(ROOT/'input',Path(path))
    check(path.is_file() and path.parent.parent==ROOT/'input' and
          path.suffix.lower() in ('.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff'))
    return path


def plan(job,pages):
    check(not job.exists() and pages)
    lookup=Archive(ROOT)
    rows=[]
    for number,spec in enumerate(pages,1):
        path=pin(spec['path'])
        source=entry(path)
        check(source['sha256']==spec['sha'],'Source changed since selection')
        colour=bool(moss_direct_job.existing_colour(path))
        gray=paint.read(path)
        size=gray.shape[::-1]
        layers={}
        if not colour:
            work_size(size)
            layers=lookup.find(path)
            check(not lookup.suspect(path),'An older donor needs verification. No inference started.')
        check(digest(path)==source['sha256'])
        rows.append(dict(folder=str(number),book=path.parent.name,name=path.stem,source=source,
                         size=list(size),colour=colour,layers=layers))
    check(len({r['source']['sha256'] for r in rows})==len(rows),'Duplicate page')
    check(len({(r['book'].casefold(),r['name'].casefold()) for r in rows})==len(rows),'Duplicate output')
    job.mkdir(parents=True)
    save(job/'pages.json',rows)
    print('pinned',len(rows),'colour',sum(r['colour'] for r in rows),
          'missing',{k:sum(not r['colour'] and k not in r['layers'] for r in rows) for k in ('flux','raw')},flush=True)


def validate(row):
    src=checked(row['source'])
    check(pin(src)==src and row['book']==src.parent.name and row['name']==src.stem)
    return src


def emitted(folder,row):
    return local(folder,Path('donors')/row['folder'])


def scan_copy(path,image):
    if path.exists():
        with Image.open(path) as old:
            check(old.mode=='L' and old.size==image.size and old.tobytes()==image.tobytes())
    else:
        with path.open('xb') as f:
            image.save(f,format='PNG')
    return entry(path)


def setup(dest,row):
    src=validate(row)
    data=row['layers']
    check(not row['colour'])
    for k in ('scan','flux','raw'):
        if k in data:
            checked(data[k])
    if 'raw' in data and 'flux' in data:
        return None
    work=dest/'1'
    work.mkdir(parents=True,exist_ok=True)
    page=Image.fromarray(paint.read(src))
    check(list(page.size)==row['size'] and page.mode=='L')
    item=dict(folder='1',source=row['source'],name=row['name'],size=row['size'],scan=scan_copy(work/'scan.png',page))
    size=work_size(page.size)
    if size!=page.size:
        item['proxy']=scan_copy(work/'proxy.png',page.resize(size,Image.Resampling.LANCZOS))
    manifest=dest/'selection.json'
    if manifest.exists():
        check(read(manifest)==[item])
    else:
        save(manifest,[item])
    return item


def donors(dest,row,item,signature):
    data=dict(row['layers'])
    work=dest/'1'
    if item is not None:
        data['scan']=item['scan']
    if 'flux' not in data:
        path=work/'flux'
        if not (path/'flux.json').exists():
            check(not path.exists(),'Incomplete FLUX donor. Inspect the GPU log.')
            if not signature:
                signature.update(acquire.flux_signature())
            acquire.acquire_flux(path,item['scan'],signature)
        data['flux']=acquire.receipt(item,path,'flux')
    if 'raw' not in data:
        mode='fit' if 'proxy' in item else 'native'
        path=work/mode
        scan=item.get('proxy',item['scan'])
        size=work_size(tuple(item['size']))
        if not (path/'native.json').exists():
            check(not path.exists(),'Incomplete MOSS donor. Inspect the GPU log.')
            acquire.acquire_native(path,scan)
        proof=dict(scan=scan,size=list(size),grid=list(moss_native.geometry(*size)))
        data['raw']=acquire.receipt(proof,path,'native')
        data['origin']=mode
        if mode=='fit':
            data['proxy']=scan
    return data


def check_result(row,layers):
    validate(row)
    check(layers['origin'] in ('native','moss','fit'))
    for key in ('scan','flux','raw'):
        p=checked(layers[key])
        check(local(ROOT/'Logs',p)==p)
        if key in row['layers'] and key!='scan':
            check(layers[key]['sha256']==row['layers'][key]['sha256'])
        with Image.open(p) as im:
            check(im.mode==('L' if key=='scan' else 'RGB'))
            if key=='scan':
                check(list(im.size)==row['size'] and np.array_equal(np.asarray(im),paint.read(checked(row['source']))))
    check(layers['raw']['sha256']!=layers['flux']['sha256'])
    return layers


def record(job,row):
    p=emitted(job,row)/'ready.json'
    if p.exists():
        doc=read(p)
        check(doc['page']==row)
        return check_result(row,doc['layers'])
    if 'flux' in row['layers'] and 'raw' in row['layers']:
        return check_result(row,row['layers'])


def generate(job):
    signature={}
    rows=read(job/'pages.json')
    for row in rows:
        if (job/'PAUSE').exists():
            print('Paused after the last complete page',flush=True)
            return
        if row['colour'] or record(job,row):
            continue
        print(time.strftime('%Y-%m-%d %H:%M:%S'),row['folder'],row['book'],row['name'],'acquire',flush=True)
        dest=emitted(job,row)
        item=setup(dest,row)
        layers=donors(dest,row,item,signature)
        check_result(row,layers)
        temp=dest/'verified.json'
        if temp.exists():
            check(read(temp)==dict(page=row,layers=layers))
        else:
            save(temp,dict(page=row,layers=layers))
        temp.rename(dest/'ready.json')
        print(time.strftime('%Y-%m-%d %H:%M:%S'),row['folder'],layers['origin'],'verified',flush=True)
    print('All donors verified',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('action',choices=['plan','generate'])
    cli.add_argument('--selection',type=Path,help='JSON under Logs, array of path and sha pairs')
    args=cli.parse_args()
    folder=local(ROOT/'Logs',args.job)
    if args.action=='plan':
        if not args.selection:
            cli.error('Choose the exact source list first')
        plan(folder,read(local(ROOT/'Logs',args.selection)))
    else:
        generate(folder)
