"""Prepare and resume a reviewed book. CPU by default. Rendering requires --render.
Private job manifests, source scans and outputs live in Logs. No network or publication.
"""
import argparse
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]
from mip.runtime import digest, fingerprint, local
from mip.moss_native import full_geometry
from moss_story_report import trial

EXT = {'.png', '.webp', '.jpg', '.jpeg'}
WORKER = ROOT/'tools/moss_scene_probe.py'
STUDIO = ROOT/'engine/studio_runtime/py/python.exe'
VERSION = 'reading-release/1'


def unique(d):
    if len(set(d)) != len(d):
        raise ValueError('Duplicate source or page')


def read(path):
    return json.loads(path.read_bytes())


def exclusive(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.'+uuid.uuid4().hex)
    with tmp.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    # One filesystem, no replace even if another publisher appears.
    try:
        os.link(tmp, path)
    except FileExistsError:
        if path.read_bytes() != data:
            raise
    finally:
        tmp.unlink()


def write(path, doc):
    exclusive(path, json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8'))


def code():
    return {f: digest(ROOT/f) for f in ('tools/moss_scene_probe.py','engine/moss_worker.py',
            'engine/mip/moss_native.py','engine/mip/moss_prompts.py','Config/moss-probe.json')}


def path_for(root, work, value):
    relative = Path(value)
    if relative.is_absolute() or relative.drive or any(s in ('.','..') for s in relative.parts):
        raise ValueError('Expected a relative source')
    p = local(root, relative)
    if not (p.is_relative_to((root/'input').resolve()) or p.is_relative_to((work/'zip').resolve())):
        raise ValueError('Source must be under input or the reviewed ZIP staging folder')
    if not p.is_file() or p.suffix.lower() not in EXT:
        raise ValueError('Missing source or unsupported extension')
    return p


def check_order(root, work, rows):
    if len(rows) < 2:
        raise ValueError('Expected a complete book')
    names = [path_for(root,work,r['source']) for r in rows]
    unique(names)
    unique([r['sha256'] for r in rows if r.get('action')=='color'])
    if len({r['book'] for r in rows}) != 1:
        raise ValueError('Mixed books')
    for item in rows:
        mode = item['action']
        text = item.get('prompt', '')
        if mode not in ('color','keep'):
            raise ValueError('Incomplete book or unresolved review hold')
        if isinstance(text,str) and len(text)>1024:
            from moss_hex import check
            check(text)
        if not isinstance(text,str) or any(t in text for t in ('<|','|>','\0')):
            raise ValueError('Invalid prompt')
        if mode == 'color' and (not text.startswith('comic. ') or len(text.strip()) < 50):
            raise ValueError('Specify visible subjects and materials before rendering')
        if mode == 'keep' and text:
            raise ValueError('An original page must bypass the renderer')
        if not item.get('language'):
            raise ValueError('Missing language review')
    return names


def scan(p, out, item):
    if digest(p) != item['sha256']:
        raise ValueError('Original changed: '+p.name)
    with Image.open(p) as original:
        if getattr(original,'n_frames',1) != 1 or original.width*original.height > 32_000_000:
            raise ValueError('Unexpected scan')
        im = ImageOps.exif_transpose(original)
        if im.size != original.size:
            raise ValueError('Resolve rotated originals explicitly')
        row = dict(item, size=list(im.size))
        if item['action']=='keep':
            return row
        full_geometry(*im.size)
        if 'A' in im.getbands() and im.getchannel('A').getextrema()[0] != 255:
            raise ValueError('Resolve transparency explicitly')
        rgb=im.convert('RGB')
        colored=0
        for y in range(0,im.height,256):
            a=np.asarray(rgb.crop((0,y,im.width,min(im.height,y+256))))
            colored+=int(np.count_nonzero(a.max(2)-a.min(2)>=18))
        if colored > im.width*im.height*.10:
            raise ValueError('Check color original '+p.name)
        b=io.BytesIO()
        metadata = {}
        if item.get('restoration'):
            from PIL.PngImagePlugin import PngInfo
            info = PngInfo()
            info.add_text('MangaColorizer.restore',item['restoration'])
            metadata['pnginfo'] = info
        im.convert('L').save(b,format='PNG',**metadata)
        exclusive(out,b.getvalue())
        row['scan']=digest(out)
        return row


def prepare(work,job,rows):
    names=check_order(ROOT,work,rows)
    entries=[]
    for j,(p,item) in enumerate(zip(names,rows,strict=True),1):
        row=scan(p,local(job,Path(f'scans/{j:03}.png')),item)
        entries.append(dict(row,index=j))
    plan=dict(version=VERSION,code=code(),pages=entries)
    write(job/'plan.json',plan)
    return plan


@contextmanager
def lock(job):
    flag=job/'queue.lock'
    with flag.open('a+b') as f:
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_NB|fcntl.LOCK_EX)
        yield


def verify(job,row,tag):
    name=f"{row['index']:03}"
    sc=local(job,Path('scans',name+'.png'))
    if digest(sc)!=row['scan']:
        raise ValueError('Changed input')
    raw,info=trial(ROOT,tag,row['scan'],dict(text=row['prompt'],cfg=3),row['size'])
    proof=read(raw.parent/'native.json')
    if (proof['version']!='moss-native-full-2' or proof['padded']!=list(full_geometry(*row['size']))
            or proof['weights']['model']!=digest(ROOT/'Config/moss-probe.json')
            or proof['weights']['worker']!=digest(ROOT/'engine/moss_worker.py')
            or proof['receipt']['layers']!=252):
        raise ValueError('Native recipe changed')
    return raw,info


def worker(job,row,log):
    scan_file=local(job,Path('scans',f"{row['index']:03}.png"))
    if digest(scan_file)!=row['scan']:
        raise ValueError('Scan changed')
    line=[str(STUDIO),'-B','-u','-X','utf8',str(WORKER),'--scan',
          str(scan_file.relative_to(ROOT/'Logs')),'--prompt',row['prompt']]
    with log.open('xb') as f:
        subprocess.run(line,check=True,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,
                       env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
                            'PYTHONDONTWRITEBYTECODE':'1'})


def released(work,job,row,render):
    index=row['index']
    name=f'{index:03}'
    src=path_for(ROOT,work,row['source'])
    if digest(src)!=row['sha256']:
        raise ValueError('Changed original')
    receipt=local(job,Path('proof',name+'.json'))
    out=local(job,Path('Raw',name+('.png' if row['action']=='color' else src.suffix.lower())))
    record=dict(source=row['sha256'],index=index,file=out.name,action=row['action'],
                size=row['size'],instruction=fingerprint(row))
    if row['action']=='keep':
        record['sha256']=row['sha256']
        asset=src
    else:
        log=local(job,Path(name+'.log'))
        if not log.exists():
            if out.exists() or receipt.exists():
                raise FileExistsError('Output exists without receipt log')
            if not render:
                return None
            if code()!=read(job/'plan.json')['code']:
                raise ValueError('Source code changed')
            print(time.strftime('%Y-%m-%d %H:%M:%S'),job.name,name,'GPU',flush=True)
            worker(job,row,log)
        tags=re.findall(r'^SCENE_PROBE ([a-f0-9]{64})\s*$',log.read_text('utf8',errors='replace'),re.M)
        if len(tags)!=1:
            raise ValueError('Unfinished log. Inspect before retrying '+str(log))
        asset,info=verify(job,row,tags[0])
        record.update(sha256=info['sha256'],details=info)
    if render:
        exclusive(out,asset.read_bytes())
        write(receipt,record)
    if not out.exists() or not receipt.exists():
        return None
    if digest(out)!=record['sha256'] or read(receipt)!=record:
        raise ValueError('Changed edition')
    return record


def execute(work,job,render):
    p=job/'plan.json'
    plan=read(p)
    if plan['version']!=VERSION or plan['code']!=code():
        raise ValueError('Edition mismatch')
    rows=plan['pages']
    check_order(ROOT,work,rows)
    if [r['index'] for r in rows]!=list(range(1,len(rows)+1)):
        raise ValueError('Order changed')
    snapshot=digest(p)
    records=[]
    for row in rows:
        if render and ((work/'STOP').exists() or (job/'STOP').exists()):
            print('Stopped between pages')
            break
        if digest(p)!=snapshot:
            raise ValueError('Plan changed')
        rec=released(work,job,row,render)
        if rec is not None:
            records.append(rec)
            if render:
                print(time.strftime('%Y-%m-%d %H:%M:%S'),job.name,rec['file'],
                      rec.get('details',{}).get('seconds',0),flush=True)
    if len(records)==len(rows):
        manifest=dict(plan=snapshot,pages=records)
        if render:
            write(job/'edition.json',manifest)
        if (job/'edition.json').exists() and read(job/'edition.json')!=manifest:
            raise ValueError('Changed manifest')
    print(job.name,len(records),'/',len(rows),snapshot,flush=True)
    return len(records)==len(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('book')
    choice=parser.add_mutually_exclusive_group()
    choice.add_argument('--prepare',type=Path,help='Reviewed JSON in Logs, in reading order')
    choice.add_argument('--render',action='store_true')
    choice.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}',args.book):
        raise ValueError('Use a short job ID')
    work=local(ROOT/'Logs',args.work)
    job=local(work,Path('jobs')/args.book)
    if args.prepare:
        job.mkdir(exist_ok=True,parents=True)
        with lock(job):
            plan=prepare(work,job,read(local(ROOT/'Logs',args.prepare)))
        print('Prepared',len(plan['pages']),'pages',digest(job/'plan.json'))
    elif args.render:
        with lock(job):
            if not execute(work,job,True):
                raise SystemExit(2)
    else:
        execute(work,job,False)


if __name__=='__main__':
    main()
