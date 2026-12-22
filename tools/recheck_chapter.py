"""Recheck immutable chapter drafts with the saved cast and scene corrections."""
from pathlib import Path
import sys
import time
import json
import argparse
import os

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))
import guide
import direction
import review
import batch
import paint


def read(path):
    return json.loads(path.read_text('utf8'))


def prepare(folder):
    logs=(ROOT/'Logs').resolve()
    if folder.resolve().parent!=logs or (folder/'active').exists():
        raise ValueError('Выберите завершённый запуск из Logs')
    records=sorted([p for p in folder.iterdir() if p.name.isdecimal() and p.is_dir()],key=lambda p:int(p.name))
    if not records:raise ValueError('Нет черновиков')
    jobs=[read(record/'draft.json') for record in records]
    files=[Path(j['source']) for j in jobs]
    store=logs/'guides'/guide.signature(files)
    data=read(store/'scan.json')
    answers=read(store/'answers.json')
    plan=direction.compile_plan(data,answers)
    if len(plan)!=len(jobs) or len({p.parent for p in files})!=1:raise ValueError('Нужна одна глава')
    segment=0
    for j,f,rec in zip(jobs,files,records):
        if not (rec/'run.json').is_file():raise ValueError('Есть незавершённые страницы')
        if j.get('chapter_error') or j['jpg'] or j['fast']:raise ValueError(f'Нет контекста {f.name}')
        if review.digest(f)!=j['source_hash'] or plan[f.name]['sha']!=j['source_hash']:
            raise ValueError('Оригинал изменился')
        if review.digest(Path(j['draft']))!=j['draft_hash']:raise ValueError('Черновик изменился')
        state=j['chapter']
        scene=plan[f.name]['scene']
        if scene['cut']:segment+=1
        state['segment']=segment
        state['frames']={int(k):v for k,v in state.get('frames',{}).items()}
        state['guide']=plan[f.name]
        direction.frame_overrides(state,j['boxes'][0])
        j['recheck']=dict(original=str(rec.resolve()),answers=review.digest(store/'answers.json'),
                          scope='final review only, no FLUX regeneration',review_version='2.1')
    return jobs,answers


def run(folder,name,pages=()):
    jobs,answers=prepare(folder)
    if pages:
        selected=set(pages)
        if not selected.issubset({Path(j['source']).name for j in jobs}):
            raise ValueError('В журнале нет одной из указанных страниц')
        jobs=[j for j in jobs if Path(j['source']).name in selected]
    if not name or Path(name).name!=name or name in ('.','..'):raise ValueError('Нужно имя новой папки')
    dest=(ROOT/'Result'/name).resolve()
    if dest.parent!=(ROOT/'Result').resolve():raise ValueError('Укажите имя папки внутри Result')
    dest.mkdir()
    log=ROOT/'Logs'/(time.strftime('%Y%m%d-%H%M%S')+'-'+str(os.getpid())+'-review')
    log.mkdir()
    guide.write(log/'answers.json',answers)
    print(log,flush=True)
    records=[]
    for n,j in enumerate(jobs,1):
        rec=log/str(n)
        rec.mkdir()
        j['destination']=str(dest)
        guide.write(rec/'draft.json',j)
        records.append((rec,j,dest))
    with batch.Stop(log) as stop:
        return review.publish(records,ROOT,paint.read,stop)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('name',help='New folder name inside Result')
    parser.add_argument('--page',action='append',default=[],help='Exact source filename, repeat to select multiple pages')
    args=parser.parse_args()
    sys.exit(run(args.folder,args.name,args.page))
