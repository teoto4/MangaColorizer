"""Copy only finished books to an explicitly chosen local reader library.

Pages are verified independently and staged outside the watched directory.
The new directory becomes visible with a single rename on the same volume.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))
from mip.runtime import digest,local

TYPES={'.png','.jpg','.jpeg','.webp','.avif'}


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def atomic(path,data):
    if path.exists() and read(path)==data:
        return
    temp=path.with_name(uuid.uuid4().hex+'.tmp')
    with temp.open('x',encoding='utf8') as stream:
        json.dump(data,stream,ensure_ascii=False,indent=2,allow_nan=False)
    temp.replace(path)


def component(name):
    require(isinstance(name,str) and name and name[0]!='.' and name==name.strip() and
            not any(c in name for c in ('/',chr(92),':','\x00')) and not name.endswith('.'),
            'Expected one safe item name')
    return name


def collections(rows,windows):
    result=defaultdict(list)
    for row in rows:
        key=component(row['folder'])
        require(key.isdecimal() and int(key)>0,'Invalid page ID')
        result[component(row['book'])].append(row)
    # A set explicitly marked as independent test images is not a chapter.
    return {name:pages for name,pages in result.items()
            if len(pages)==1 or not all(windows.get(p['folder'])==[p['folder']] for p in pages)}


def title(name,rows):
    return component(name)+(' — оригинал' if all(w['colour'] for w in rows) else ' — FLUX-MOSS 2')


def checked(path,sha,size):
    require(path.is_file() and not path.is_symlink() and digest(path)==sha,
            f'File checksum mismatch: {path.name}')
    with Image.open(path) as image:
        require(list(image.size)==size,'Page geometry mismatch')
        image.verify()


def sources(job,target,rows,revision):
    files={}
    for row in rows:
        key=row['folder']
        part=local(job,Path('parts')/key)
        publish=read(part/'published.json')
        release=read(part/'release/audit.json')
        final=read(part/'scene/audit.json')
        require(publish['source']==row['source'] and publish['output']==release['original'] and
                release['version']['source']==revision and final['version']['assembly']==revision,
                'Incompatible book receipts')
        original=local(ROOT,Path(row['source']['file']))
        require(original.is_relative_to(ROOT/'input') and original.parent.name==row['book'] and
                original.stem==row['name'] and digest(original)==row['source']['sha256'],
                'Source file changed')
        scene=read(part/'scene/panels.json')
        require(scene['source']==row['source'] and scene['release']==release['best'],'Stale scene metadata')
        if not final['changes']:
            require(final['best']==release['best'],'Unverified difference from release')
        asset=final['best']
        path=local(ROOT,Path(asset['file']))
        require(path.is_relative_to(target) and path.parent.name==row['book'] and
                path.stem==row['name'] and path.suffix.lower() in TYPES,'Unexpected publication path')
        if row['colour']:
            require(asset['sha256']==row['source']['sha256'],'Changed colour original')
        else:
            require(path.suffix.lower()=='.png','Expected a lossless print')
        checked(path,asset['sha256'],row['size'])
        require(path.name.casefold() not in files,'Duplicate filename')
        files[path.name.casefold()]=(path,asset['sha256'],row['size'])
    return list(files.values())


def verify(directory,files):
    require(not directory.is_symlink() and directory.is_dir(),'Expected a regular directory')
    found={f.name for f in directory.iterdir() if f.is_dir() or f.suffix.lower() in TYPES}
    require(found=={f.name for f,_,_ in files},'Different pages already exist in reader folder')
    for path,sha,size in files:
        checked(directory/path.name,sha,size)


def transfer(staging,library,name,files):
    require(files and staging.stat().st_dev==library.stat().st_dev,'Need a complete book on the same volume')
    destination=library/component(name)
    if destination.exists():
        require(destination.resolve()==destination and destination.is_dir(),'Destination redirects elsewhere')
        verify(destination,files)
        return 'existing'
    temp=local(staging,Path(uuid.uuid4().hex))
    temp.mkdir()
    for path,sha,size in files:
        with path.open('rb') as src,(temp/component(path.name)).open('xb') as dst:
            shutil.copyfileobj(src,dst,1024*1024)
    verify(temp,files)
    require(not destination.exists(),'Destination appeared during export')
    os.rename(temp,destination)
    verify(destination,files)
    return 'copied'


def serve(job,directory,watch=False,finish_scenes=False):
    require(directory.is_absolute() and not str(directory).startswith(chr(92)*2),'Expected a local reader directory')
    library=directory.resolve(strict=True)
    require(library.is_dir() and not library.is_relative_to(ROOT),'Select a separate reader library')
    revision=digest(job/'assembly.json')
    plan=read(job/'assembly.json')
    require(digest(job/'pages.json')==plan['pages']['sha256'],'Page list changed')
    target=local(ROOT/'Result',Path(plan['target']))
    groups=collections(read(job/'pages.json'),plan['windows'])
    stamp=hashlib.sha256(str(library).casefold().encode('utf8')).hexdigest()[:16]
    base=local(job,Path('exports')/stamp)
    stage=base/'staging'
    stage.mkdir(exist_ok=True,parents=True)
    done={}
    def complete(pages,step):
        return all((job/'parts'/row['folder']/step/'audit.json').is_file() for row in pages)
    while True:
        before=len(done)
        if (job/'PAUSE').exists():
            break
        pending={k:v for k,v in groups.items() if k not in done and complete(v,'release')}
        if finish_scenes and any(not complete(p,'scene') for p in pending.values()):
            # For the older in-flight producer only. The new queue already publishes scenes.
            subprocess.run([sys.executable,'-B','-u','-X','utf8',str(ROOT/'tools/fusion_book.py'),
                            job.relative_to(ROOT/'Logs').as_posix(),'--preview'],cwd=ROOT,check=True)
        for book,pages in pending.items():
            if not complete(pages,'scene') or (job/'PAUSE').exists():
                continue
            files=sources(job,target,pages,revision)
            folder=title(book,pages)
            state=transfer(stage,library,folder,files)
            done[book]=dict(folder=folder,pages=len(files),files={p.name:s for p,s,_ in files})
            print(time.strftime('%H:%M:%S'),state,folder,len(files),flush=True)
        if before!=len(done) or not done:
            atomic(base/'index.json',dict(books=done,assembly=revision,total=len(groups)))
            print('verified',len(done),'of',len(groups),'books',sum(r['pages'] for r in done.values()),'pages',flush=True)
        if not watch or len(done)==len(groups) or (job/'PAUSE').exists():
            break
        time.sleep(20)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job',type=Path)
    parser.add_argument('--library',required=True,type=Path)
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--finish-scenes',action='store_true')
    args=parser.parse_args()
    serve(local(ROOT/'Logs',args.job),args.library,args.watch,args.finish_scenes)
