"""Assemble a pinned local library from intact RAW donors. No generative calls here."""
import argparse
from collections import Counter
import html
import json
from pathlib import Path
import shutil
import sys
import time
from urllib.parse import quote

import cv2
import numpy as np
from PIL import Image,ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from colour_trial import read,save,checked,check,entry
from score_colour_trial import rgb
from mip.runtime import digest,local,fingerprint
import fusion_donors as donors
import fusion_chapter as chapter
import fusion_trial as trial
import publish_fusion_chapter as publish
from mip import fusion_people as cast, fusion_hair as hair, fusion_montage as montage
from mip import moss_direct as direct


def stamp():
    return dict(chapter=chapter.signature(),driver={Path(p).name:digest(Path(p)) for p in
        (__file__,trial.__file__,donors.__file__,publish.__file__,donors.native.__file__)})


def match(row,data):
    check(row['name']==data['name'] and data['whole'])
    check(all(data[k]['sha256']==row['layers'][k]['sha256'] for k in ('scan','flux','raw')))
    if 'source' in data:
        check(row['source']['sha256']==data['source']['sha256'])


def contexts(pages,isolated=()):
    """Keep reading order even for colour inserts. Do not send information across books."""
    result={}
    for i,row in enumerate(pages):
        if row['colour']:
            continue
        key=row['folder']
        if row['book'] in isolated:
            result[key]=[key]
            continue
        start=max(0,i-4)
        result[key]=[r['folder'] for r in pages[start:i+5] if not r['colour'] and r['book']==row['book']]
    return result


def initialize(job,target,options):
    check(not target.exists() and not (job/'assembly.json').exists())
    source=entry(job/'pages.json')
    pages=read(checked(source))
    check(pages and [r['folder'] for r in pages]==[str(i+1) for i in range(len(pages))])
    lookup={}
    for row in pages:
        donors.validate(row)
        if 'raw' in row['layers'] and 'flux' in row['layers']:
            key=row['layers']['scan']['sha256']
            check(key not in lookup,'Identical scans in selection')
            lookup[key]=row
    reuse={}
    for relative in options.get('chapters',[]):
        folder=local(ROOT/'Logs',Path(relative))
        book=set()
        for number,data,prior,run,*_ in publish.verify(folder):
            row=lookup[data['scan']['sha256']]
            match(row,data)
            book.add(row['book'])
            base=folder/str(number)
            check(row['folder'] not in reuse)
            reuse[row['folder']]=dict(observation=entry(base/'observation.json'),
                material=entry(base/'material.json'),ledger=entry(folder/'selection-proof.json'))
        check(len(book)==1,'Reference chapter mixes books')
    for spec in options.get('baselines',[]):
        where=[local(ROOT/'Logs',Path(spec[k])) for k in ('evidence','baseline')]
        for n in spec['numbers']:
            pack,data,prior=chapter.source(*where,n)
            row=lookup[data['scan']['sha256']]
            match(row,data)
            check(row['folder'] not in reuse)
            reuse[row['folder']]=dict(baseline=pack)
    isolated=options.get('isolated',[])
    check(set(isolated)<={r['book'] for r in pages})
    windows=contexts(pages,isolated)
    target.mkdir(parents=True)
    save(job/'assembly.json',dict(pages=source,code=stamp(),target=target.relative_to(ROOT/'Result').as_posix(),
         reuse=reuse,windows=windows))
    print('frozen library',len(pages),'reused',len(reuse),flush=True)


def part(job,key):
    check(key.isdecimal() and int(key)>0)
    return local(job,Path('parts')/key)


def observe(job,row,reuse,cache):
    key=row['folder']
    where=part(job,key)
    if 'observation' in reuse:
        doc=reuse['observation']
        checked(reuse['ledger'])
        checked(reuse['material'])
    else:
        if 'baseline' in reuse:
            pack=reuse['baseline']
            data=trial.validated(read(checked(pack['layers'])))
            prior=read(checked(pack['baseline']))
            match(row,data)
        else:
            layer=donors.record(job,row)
            if not layer:
                return None
            args=dict(layer,name=row['name'],source=row['source'],folder='1',whole=True)
            data=trial.layers(where/'input/1',args,cache['layer'])
            trial.render(where/'input',where/'base',1)
            pack,data,prior=chapter.source(where/'input',where/'base',1)
        chapter.observe(pack,data,prior,where/'view',cache['cast'])
        doc=entry(where/'view/observation.json')
    item=read(checked(doc))
    checked(item['maps'])
    return doc


def audit(gray,lock,panels,base,image,mask,report,inherited):
    check(base.shape==image.shape==(*gray.shape,3))
    check(mask.shape==gray.shape and int(mask.max())<len(publish.LEGEND))
    check(np.array_equal(mask!=0,np.any(base!=image,axis=2)))
    check(not np.any(mask[lock|(gray<=52)]))
    check(np.count_nonzero(mask)==report['changed'])
    original=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
    check(np.array_equal(image[lock],original[lock]))
    result=direct.audit(gray,original,image,lock,panels)
    check(all(r['retained']==r['edges'] for r in result),'Stroke retention verification failed')
    flags=[r['panel'] for r in result if not r['passed']]
    check(result==report['checks'] and report['review']==flags)
    check(set(flags)<=set(inherited),'New print warning')
    return dict(protected=int(lock.sum()),edges=result[-1]['edges'],review=flags,
                changed=report['changed'],panels=len(panels))


def compose(job,row,reuse,context,docs):
    key=row['folder']
    where=part(job,key)
    where.mkdir(parents=True,exist_ok=True)
    record=read(checked(docs[key]))
    data=trial.validated(read(checked(record['pack']['layers'])))
    prior=read(checked(record['pack']['baseline']))
    check(row['name']==data['name']==prior['name'] and data['whole'])
    if 'source' in data:
        check(row['source']==data['source'])
    path=where/'material.json'
    if 'material' in reuse:
        path=checked(reuse['material'])
        proof=dict(ledger=reuse['ledger'])
        kind='archive'
    else:
        proof=dict(index=context.index(key),inputs=[docs[k] for k in context])
        kind='hybrid'
        if not path.exists():
            observed=[read(checked(docs[k])) for k in context]
            links,distances,heads=cast.chapter([chapter.vector(z) for z in observed])
            i=proof['index']
            pairs=montage.candidates(i,heads,distances)
            strands=hair.plan(i,[z['hair'] for z in observed],heads,distances)
            try:
                image,mask,report=chapter.process(record,data,prior,i,[z['rows'] for z in observed],
                                                 links,pairs,strands)
            except ValueError as exc:
                if str(exc) not in ('This material proposal fails the original checks',
                                    'Material pass damaged a line'):
                    raise
                # Preserve the already checked internal print. No new donor or retouch.
                image=chapter.rgb(prior['final'])
                mask=np.zeros(image.shape[:2],np.uint8)
                gray,_,_,_,_,lock,panels=trial.inputs(data)
                checks=direct.audit(gray,cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB),image,lock,panels)
                report=dict(changed=0,review=[r['panel'] for r in checks if not r['passed']],
                            checks=checks,fallback=str(exc))
            out=dict(name=row['name'],proof=proof,report=report,final=trial.png(where/'material.png',image),
                     mask=trial.png(where/'changes.png',mask))
            save(path,out)
    run=read(path)
    if kind=='hybrid':
        check(run['proof']==proof)
    if 'fallback' in run['report']:
        kind='fallback'
    gray,_,_,_,_,lock,panels=trial.inputs(data)
    check(list(gray.shape[::-1])==row['size'] and np.array_equal(gray,donors.paint.read(donors.validate(row))))
    old=chapter.rgb(prior['final'])
    new=chapter.rgb(run['final'])
    with Image.open(checked(run['mask'])) as change:
        mask=np.asarray(change)
    score=audit(gray,lock,panels,old,new,mask,run['report'],prior['report']['direct_review'])
    return dict(kind=kind,record=entry(path),image=run['final'],origin=data['origin'],**score)


def publish_one(job,target,row,result):
    src=donors.validate(row)
    asset=checked(result['image'])
    check(asset==src if row['colour'] else asset.is_relative_to(ROOT/'Logs'))
    name=src.name if row['colour'] else src.stem+'.png'
    dest=local(target,Path(row['book'])/name)
    dest.parent.mkdir(parents=True,exist_ok=True)
    path=part(job,row['folder'])
    path.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        temp=path/'checked.part'
        if not temp.exists():
            with asset.open('rb') as f,temp.open('xb') as g:
                shutil.copyfileobj(f,g)
        check(digest(temp)==result['image']['sha256'])
        temp.rename(dest)
    check(digest(dest)==result['image']['sha256'],'User result changed. Refusing to overwrite.')
    with Image.open(dest) as im:
        check(list(ImageOps.exif_transpose(im).size)==row['size'])
        im.load()
    return dict(result,source=row['source'],output=entry(dest),size=row['size'])

def atomic(path,text):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(text,encoding='utf8')
    for attempt in range(10):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt==9:
                raise
            time.sleep(.15)


def status(job,target,rows,done,action):
    totals=Counter(r['book'] for r in rows)
    per=Counter(r['book'] for r in rows if r['folder'] in done)
    warnings=sum(bool(r.get('review')) for r in done.values())
    fallback=sum(r['kind']=='fallback' for r in done.values())
    color=sum(r['kind']=='colour' for r in done.values())
    cached=sum('raw' in r['layers'] and 'flux' in r['layers'] for r in rows)
    fresh=sum(1 for _ in (job/'donors').glob('*/ready.json'))
    stamp=time.strftime('%Y-%m-%d %H:%M:%S')
    snapshot=dict(time=stamp,status=action,count=len(done),total=len(rows),colour=color,
                  ready_pairs=cached+fresh,pairs=sum(not r['colour'] for r in rows),
                  review=warnings,fallback=fallback,books=dict(per))
    atomic(job/'status.json',json.dumps(snapshot,ensure_ascii=False,indent=2))
    report=['<!doctype html><html lang="ru"><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            '<title>Гибрид 2 · Библиотека</title>',
            '<style>body{background:#10161e;color:#edf2f7;font:17px/1.53 "Segoe UI",sans-serif;max-width:970px;margin:36px auto;padding:0 22px}'
            'h1{font-size:clamp(28px,6vw,48px);letter-spacing:-.03em;margin:8px 0}h2{font-size:21px;margin:0 0 8px}small,p{color:#b5c3d6}'
            'progress{accent-color:#5bdac3;width:100%;height:13px}a{color:#9eebd8;text-decoration:none}'
            'a:hover{text-decoration:underline}article{padding:18px 0;border-top:1px solid #293848}'
            'span{float:right;color:#c3d0dc}nav{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}'
            'nav a{font-size:15px;background:#1b3035;padding:3px 9px;border-radius:4px}a.wait{color:#ffe0a2}</style>',
            '<small>FLUX.2 KLEIN  ×  MOSS &nbsp; / &nbsp; ГИБРИД 2</small>',
            f'<h1>Готово {len(done)} из {len(rows)}</h1>',
            f'<progress value="{len(done)}" max="{len(rows)}"></progress>',
            f'<p>{html.escape(action)} · {stamp}<br>Пары RAW {cached+fresh} из {snapshot["pairs"]} · '
            f'Раскрашено {len(done)-color} · Цветных оригиналов {color}</p>',
            f'<p>Жёлтым отмечены страницы для просмотра ({warnings}). '
            f'Сохранена предыдущая сборка после проверки линий на {fallback} стр.</p>']
    if len(done)!=len(rows):
        report.append('<meta http-equiv="refresh" content="45">')
    for name,count in totals.items():
        report.append(f'<article><span>{per[name]} / {count}</span><h2>{html.escape(name)}</h2><nav>')
        for row in rows:
            if row['book']!=name or row['folder'] not in done:
                continue
            data=done[row['folder']]
            link=quote((ROOT/data['output']['file']).relative_to(target).as_posix())
            css='wait' if data.get('review') or data['kind']=='fallback' else 'ok'
            title='Исходная цветная страница' if row['colour'] else ' × '.join(map(str,row['size']))
            report.append(f'<a href="{link}" class="{css}" title="{title}">{html.escape(row["name"])}</a>')
        report.append('</nav></article>')
    report.append('<p>Все файлы локальные. Обновляется каждые 45 секунд, пока идёт сборка.</p></html>')
    atomic(target/'Прогресс.html','\n'.join(report))


def collect(job,target,rows):
    done={}
    for row in rows:
        key=row['folder']
        path=part(job,key)/'published.json'
        if not path.exists():
            continue
        data=read(path)
        check(data['source']==row['source'])
        donors.validate(row)
        check(checked(data['output']).parent==target/row['book'])
        check(data['image']['sha256']==data['output']['sha256'])
        done[key]=data
    return done


def adopt_native(job):
    """Pin new acquisition code without rewriting any historical proof or accepted image."""
    plan=read(job/'assembly.json')
    code=stamp()
    check(plan['code']['chapter']==code['chapter'],'Material code changed')
    for module in (trial,publish):
        name=Path(module.__file__).name
        check(plan['code']['driver'][name]==code['driver'][name])
    rows=read(checked(plan['pages']))
    target=local(ROOT/'Result',Path(plan['target']))
    done=collect(job,target,rows)
    for row in rows:
        donors.validate(row)
    report=dict(assembly=entry(job/'assembly.json'),code=code,
                previous={key:data['output'] for key,data in done.items()})
    save(job/'source-grid.json',report)


def check_stamp(job,plan):
    code=stamp()
    if code==plan['code']:
        return
    upgrade=read(job/'source-grid.json')
    check(checked(upgrade['assembly'])==job/'assembly.json' and upgrade['code']==code,
          'Software changed. Inspect the chapter plan.')
    for asset in upgrade['previous'].values():
        checked(asset)


def sparse_print(gray):
    """No scene to colour on an almost blank sheet of lettering."""
    return float(np.mean(gray>=247))>.94 and float(np.mean(gray<=65))<.022


def fallback(job,row,message):
    """Use only the original grid. Never regard an unreadable proof as a rendering problem."""
    where=part(job,row['folder'])
    layer=donors.record(job,row)
    gray=donors.paint.read(donors.validate(row))
    scan=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
    boxes=trial.layout.layout(gray,session=trial.layout.new_session())
    frames=[dict(id=str(n),rect=box) for n,box in enumerate(boxes[0])]
    fixed,_=direct.paper(gray,boxes,ROOT,lambda:False)
    from mip.fusion_light import protect_chapters
    locked=protect_chapters(gray,fixed,boxes[1])
    if sparse_print(gray):
        image=scan
        origin='source-lettering'
    else:
        for donor in ('raw','flux'):
            try:
                image,_=direct.render(gray,rgb(layer[donor]),locked,frames)
                origin='direct-'+donor
                break
            except ValueError as exc:
                if str(exc) not in GEOMETRY_ERRORS:
                    raise
        else:
            raise ValueError('Neither donor passed geometry. Keep both RAWs for inspection.')
    audit=direct.audit(gray,scan,image,locked,frames)
    check(all(r['retained']==r['edges'] for r in audit))
    out=where/'checked-fallback.png'
    if out.exists():
        check(np.array_equal(rgb(entry(out)),image))
    else:
        trial.png(out,image)
    return dict(kind='fallback',image=entry(out),origin=origin,isolated=True,
                reason=message,protected=int(locked.sum()),edges=audit[-1]['edges'],panels=len(frames),
                review=[r['panel'] for r in audit if not r['passed']])


GEOMETRY_ERRORS={'MOSS не удержал расположение линий. Сырой слой сохранён отдельно.',
                 'Геометрия не прошла проверку. Сырой слой сохранён отдельно.',
                 'Local line protection failed. Keep the two original layers.',
                 'A panel lost a stroke','Ослаблены штрихи скана'}


def unbroken(context,key,docs):
    """A missing page must not create artificial adjacency between two scenes."""
    start=context.index(key)
    left=right=start
    while left>0 and docs[context[left-1]] is not None:
        left-=1
    while right+1<len(context) and docs[context[right+1]] is not None:
        right+=1
    return context[left:right+1]


def assemble(job,watch):
    cv2.setNumThreads(5)
    plan=read(job/'assembly.json')
    check_stamp(job,plan)
    target=local(ROOT/'Result',Path(plan['target']))
    rows=read(checked(plan['pages']))
    done=collect(job,target,rows)
    docs={key:None for key,r in done.items() if r.get('isolated')}
    cache=dict(layer={},cast={})
    reuse=plan['reuse']
    def finish(row,data):
        key=row['folder']
        if key in done:
            return
        result=publish_one(job,target,row,data)
        save(part(job,key)/'published.json',result)
        done[key]=result
        print(time.strftime('%H:%M:%S'),len(done),row['book'],row['name'],data['kind'],data.get('review',[]),flush=True)
        status(job,target,rows,done,'Сборка библиотеки')
    def paused():
        if (job/'PAUSE').exists():
            status(job,target,rows,done,'Приостановлено')
            return True
        return False
    status(job,target,rows,done,'Проверка сохранённых результатов')
    for row in rows:
        if paused():
            return
        key=row['folder']
        source=reuse.get(key,{})
        if row['colour']:
            finish(row,dict(kind='colour',image=row['source']))
        elif 'observation' in source:
            docs[key]=observe(job,row,source,cache)
            if key not in done:
                finish(row,compose(job,row,source,[key],docs))
    while len(done)<len(rows):
        progress=False
        for row in rows:
            key=row['folder']
            if row['colour'] or key in docs:
                continue
            if paused():
                return
            required=key not in done or any(key in window and k not in done for k,window in plan['windows'].items())
            if not required:
                continue
            if 'raw' not in row['layers'] and not (donors.emitted(job,row)/'ready.json').is_file():
                continue
            if 'flux' not in row['layers'] and not (donors.emitted(job,row)/'ready.json').is_file():
                continue
            status(job,target,rows,done,'Разбор страницы · '+row['book']+' / '+row['name'])
            try:
                doc=observe(job,row,reuse.get(key,{}),cache)
                check(doc)
            except ValueError as exc:
                if str(exc) not in GEOMETRY_ERRORS or key in done:
                    raise
                finish(row,fallback(job,row,str(exc)))
                doc=None
            docs[key]=doc
            progress=True
            for other in rows:
                k=other['folder']
                if k in done or k not in docs:
                    continue
                context=plan['windows'][k]
                if all(n in docs for n in context):
                    if paused():
                        return
                    finish(other,compose(job,other,reuse.get(k,{}),unbroken(context,k,docs),docs))
        if not progress:
            status(job,target,rows,done,'Ожидание следующих RAW')
            if not watch:
                return
            time.sleep(20)
    check(len(collect(job,target,rows))==len(rows))
    status(job,target,rows,done,'Завершено · все файлы проверены')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('action',choices=['init','adopt-native','assemble'])
    cli.add_argument('--target',type=Path)
    cli.add_argument('--options',type=Path)
    cli.add_argument('--watch',action='store_true')
    args=cli.parse_args()
    folder=local(ROOT/'Logs',args.job)
    if args.action=='init':
        if not args.target:
            cli.error('Choose an unused directory in Result')
        initialize(folder,local(ROOT/'Result',args.target),read(local(ROOT/'Logs',args.options)) if args.options else {})
    elif args.action=='adopt-native':
        adopt_native(folder)
    else:
        assemble(folder,args.watch)
