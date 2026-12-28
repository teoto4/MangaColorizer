"""Collect verified, unmodified MOSS images for a movable local comparison."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import quote,unquote

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import digest,local
from moss_author_set import read,write
from moss_author_scores import examples,require


def copy(path,destination,folder):
    destination=local(folder,destination)
    require(path.suffix.lower()=='.png' and destination.suffix.lower()=='.png')
    destination.parent.mkdir(exist_ok=True,parents=True)
    with path.open('rb') as src,destination.open('xb') as dst:
        shutil.copyfileobj(src,dst,1024*1024)
    require(digest(path)==digest(destination))
    return quote(destination.relative_to(folder).as_posix(),safe='/')


def publish(job,target,pages,tests,control,notes=None):
    template=Path(__file__).with_name('moss_author_gallery.html').read_text('utf8')
    require(template.count('/*DATA*/[]')==1)
    target.mkdir(exist_ok=False,parents=True)
    gallery=[]
    main_setup=read(local(job/'render',pages)/'setup.json')
    remarks=read(local(job,notes)) if notes is not None else {}
    for name,run,old in [('Пять страниц',pages,None),('Контроль цвета',tests,control)]:
        directory=local(job/'render',run)
        spec=read(directory/'setup.json')
        require(spec['group']==('pages' if old is None else 'test'))
        require(all(spec[k]==main_setup[k] for k in ('proof','strength','code','data')))
        scores=read(directory/'scores.json')
        scored={row['index']:row for row in scores['rows']}
        data=[]
        for i,labels,scan,ref,trial,truth,receipt in examples(job,run,old):
            row=scored[i]
            require(row['label']==labels and row['adapted_sha']==receipt['raw'] and row['preview_sha']==digest(ref))
            note=remarks.get(spec['group'],{}).get(str(i),'')
            require(isinstance(note,str) and len(note)<=450)
            if truth is None:
                title=labels['name']
                folder=target
                filename=labels['book']+' · '+title+'.png'
                book=labels['book']
            else:
                title=labels['name']+(' А' if labels['mode']=='gray' else ' Б')
                folder=target/'Контроль'
                filename=title+'.png'
                book='Серый вход' if labels['mode']=='gray' else 'Вход с растром'
                copy(scan,folder/'Вход'/filename,target)
            data.append(dict(name=title,book=book,note=note,size=row['size'],before=row['before'],after=row['after'],
                    source=copy(truth or scan,folder/('Автор' if truth else 'Скан')/filename,target),
                    base=copy(ref,folder/'MOSS RAW'/filename,target),trial=copy(trial,folder/'MOSS + LoRA'/filename,target)))
        require(len(data)==len(scored)>0)
        meta=f"Шаг {spec['proof']['step']}  ·  Сила {spec['strength']:g}  ·  Seed 7"
        gallery.append(dict(name=name,pages=data,meta=meta))
    for group in gallery:
        for record in group['pages']:
            for key in ('base','trial','source'):
                require(local(target,Path(unquote(record[key]))).is_file())
    write(target/'Проверка.json',dict(adapter=main_setup['proof'],strength=main_setup['strength'],
                                 groups=gallery,measurements=[read(local(job/'render',r)/'scores.json') for r in (pages,tests)]))
    js=json.dumps(gallery,separators=(',',':'),ensure_ascii=False).replace('<','\\u003c')
    with (target/'Сравнить.html').open('x',encoding='utf8') as stream:
        stream.write(template.replace('/*DATA*/[]',js))
    print(target,'native pages',len(gallery[0]['pages']),'control pairs',len(gallery[1]['pages']))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('job','output','pages','tests','control'):
        cli.add_argument(key,type=Path)
    cli.add_argument('--notes',type=Path)
    opt=cli.parse_args()
    publish(local(ROOT/'Logs',opt.job),local(ROOT/'Result',opt.output),opt.pages,opt.tests,opt.control,opt.notes)
