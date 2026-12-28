"""Make a local comparison without copying earlier RAWs or modifying finished books."""
from pathlib import Path
from urllib.parse import quote,unquote
from uuid import uuid4
import argparse
import os
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from PIL import Image
from mip.runtime import digest,local,fingerprint
from mip.wardrobe import check
from moss_author_set import entry,checked,read,write
from moss_continuity_publish import child,pack,TEMPLATE

SCHEMA='moss-author-tone-album-1'


def verify(folder):
    obj=read(folder/'evidence.json')
    check(obj['schema']==SCHEMA and digest(TEMPLATE)==obj['template'] and
          (folder/'Сравнить.html').read_text('utf8')==pack(obj['data']))
    count=0
    for group in obj['data']:
        for page in group['pages']:
            for key,rec in page['variants'].items():
                file=local(ROOT,folder/Path(unquote(rec['path'])))
                check(file.is_file() and rec['sha256']==digest(file))
                with Image.open(file) as im:
                    im.verify()
                with Image.open(file) as im:
                    check(list(im.size)==rec['size'] and (key=='raw' or im.size==tuple(page['variants']['scan']['size'])))
                count+=1
    return count


def variant(home,file,name,goal=None):
    with Image.open(file) as im:
        size=list(im.size)
    text=f'{size[0]} × {size[1]}   ·   {name}'
    if goal is not None and size!=goal:
        text+='   ·   архив другого размера, только визуально'
    return dict(name=name,caption=text,size=size,quality=None,sha256=digest(file),
                path=quote(Path(os.path.relpath(file,home)).as_posix()))


def copy(path,folder,book,name):
    folder=child(child(folder,'Готовые'),book)
    folder.mkdir(parents=True,exist_ok=True)
    file=child(folder,name+'.png')
    with path.open('rb') as src,file.open('xb') as out:
        shutil.copyfileobj(src,out)
    check(digest(file)==digest(path))
    return file


def archive_rows(home,source,title):
    names=dict(scan='Оригинал',raw='MOSS без LoRA',model='LoRA 02 до согласования',
               prior='02.2 · прежний итог',final=title)
    groups={}
    for rec in source['pages']:
        variants={}
        name=rec['name']
        group=rec['group']
        src=rec['versions']
        for key in ('scan','raw','model','prior','final'):
            if key not in src:
                continue
            path=checked(src[key],ROOT/'Logs') if key!='prior' else checked(src[key],ROOT/'Result')
            if key=='final':
                path=copy(path,home,rec['book'],name)
            variants[key]=variant(home,path,names[key],variants.get('scan',{}).get('size'))
        check('prior' in variants and 'final' in variants)
        note='Прежний результат 02.2 и поправка от 17 цветных оригиналов автора. Другие этапы новых выпусков сюда не добавлены. '
        note+='Готовый RAW не пересчитывался. Число изменённых пикселей '+format(rec['stats']['pixels'],',').replace(',',' ')+'.'
        if 'raw' not in variants:
            note+=' Чистый MOSS для этой страницы в архиве отсутствует.'
        groups.setdefault(group,[]).append(dict(book=rec['book'],name=name,variants=variants,
                                    kind='Сохранённые страницы',note=note))
    return [dict(name=name,pages=pages,left='prior') for name,pages in groups.items()]


def control_rows(home,report,title):
    rows=[]
    for p in report['pages']:
        versions={}
        for key,field,label in [('scan','scan','Серый вход'),('raw','raw','MOSS с LoRA 02'),
                                ('prior','before','02.6 до проверки текста'),('final','after',title),
                                ('truth','source','Печатный оригинал')]:
            path=checked(p[field],ROOT/('input' if key=='truth' else 'Logs'))
            versions[key]=variant(home,path,label)
        a,b=[p['values'][k]['outer']['ab_error'] for k in ('before','after')]
        note=('Полный лист из печатного оригинала. Из расчёта исключены все ранее изученные фрагменты. '
              f'Средняя ошибка цвета a*b* на остальных участках {a:.2f} → {b:.2f}. Меньше означает точнее. '
              'На обеих сторонах один RAW. Выберите «Печатный оригинал» в списке слева для проверки.')
        rows.append(dict(book='Проверка по авторскому цвету',name=p['name'],kind='Контроль без обучения на этой странице',
                         variants=versions,note=note))
    return dict(name='Печать и прогноз',pages=rows,left='truth')


def album(archive,proof,output):
    src=read(archive)
    verdict=read(proof)
    check(src['recipe']['schema']=='moss-tone-archive-1' and verdict['recipe']['schema']=='moss-author-print-audit-1'
          and src['recipe']['profile']==verdict['recipe']['method'])
    checked(src['recipe']['profile'],ROOT/'Logs')
    title='Оттенки автора' if verdict['summary']['checks']['passed'] else 'Пробный цвет'
    tmp=child(output.parent,'.tone-'+uuid4().hex)
    tmp.mkdir()
    groups=archive_rows(tmp,src,title)+[control_rows(tmp,verdict,title)]
    doc=dict(schema=SCHEMA,archive=entry(archive),checks=entry(proof),template=digest(TEMPLATE),data=groups,
             accepted=verdict['summary']['checks']['passed'],recipe=digest(Path(__file__)))
    write(tmp/'evidence.json',doc)
    with (tmp/'Сравнить.html').open('x',encoding='utf-8') as f:
        f.write(pack(groups))
    count=verify(tmp)
    check(not output.exists())
    tmp.rename(output)
    check(verify(output)==count)
    print('Verified',count,'images',fingerprint(doc)[:10],output/'Сравнить.html')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive',type=Path)
    cli.add_argument('proof',type=Path)
    cli.add_argument('output')
    args=cli.parse_args()
    destination=child(ROOT/'Result',args.output)
    check(not destination.exists())
    album(local(ROOT/'Logs',args.archive)/'report.json',local(ROOT/'Logs',args.proof)/'report.json',destination)
