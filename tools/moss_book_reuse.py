"""Replay a measured MOSS RAW from a verified comparison album. Never calls a sampler."""
import argparse
from pathlib import Path
import shutil
import sys
from urllib.parse import unquote
from uuid import uuid4
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
from mip.cloth_book import ensure,child,inventory,selection,variants
from mip import cloth_contracts as rules,cloth_reuse as reuse
from mip.runtime import digest,local
from moss_author_set import entry,checked,read,write
from moss_continuity_report import guided
import moss_book_flow as app


def locate(store,version,index,item,signature):
    found=[child(store,d.name) for d in store.iterdir() if d.is_dir() and
           not d.name.startswith('.') and (d/'setup.json').is_file() and (d/str(index)/item).is_file()
           and digest(d/'setup.json')==version and digest(d/str(index)/item)==signature]
    ensure(len(found)==1,'Входы неоднозначны или перемещены.')
    return found[0]


def environment():
    card=read(app.ADAPTER/'author.json')
    cache=read(app.ADAPTER/'cache/cache.json')
    model=ROOT/'engine/studio_runtime/comfy/comfy/ldm/moss_image/model.py'
    return dict(native=digest(ROOT/'engine/mip/moss_native.py'),implementation=digest(model),
                loader=digest(ROOT/'engine/mip/moss_resident.py'),layers=card['layers'],text=cache['text'],
                weights=dict(model=digest(ROOT/'Config/moss-probe.json'),vae=cache['vae'],
                             worker=digest(ROOT/'engine/moss_worker.py')))


def setup(job,row):
    spec=dict(schema='moss-guided-native-1',guide=row['setup'],strength=1.,capture=True,
              proof=read(app.ADAPTER/'author.json')['proof'],script=digest(ROOT/'tools/moss_guided_render.py'),
              driver=digest(ROOT/'tools/moss_author_render.py'),engine=digest(ROOT/'engine/mip/moss_native.py'),
              code=digest(ROOT/'engine/mip/moss_author.py'),contracts=digest(ROOT/'engine/mip/cloth_contracts.py'))
    if row['policy']:
        spec['palette']=dict(version='moss-sampler-chroma-1',driver=digest(ROOT/'tools/moss_sampler_colour.py'),
                             head=digest(app.ADAPTER/'decoder/head.json'),axes=digest(app.ADAPTER/'directions/proof.json'),
                             rate=.74)
        spec['regions']=digest(job/row['controls']/'setup.json')
    return spec


def sampler(place,plan,index,guide,policy):
    if not policy:
        ensure(not plan.get('regions') and 'palette' not in plan,'Несовместимый контроллер.')
        return None
    doc=place/str(index)/'regions.json'
    parts=read(doc)
    ensure(digest(doc)==policy and digest(place/'setup.json')==parts['spec']==plan['regions'] and
           parts['input']==guide and parts['index']==index and read(place/'setup.json')['guide']==plan['guide'],
           'Изменились условия выбора цвета.')
    checked(parts['regions'],doc.parent)
    return dict(mask=parts['regions']['sha256'],targets=parts['targets'])


def padded(folder,native,source):
    """Check that the cropped RGB and the edge-padded scan really belong to this receipt."""
    origin=folder/'padded'
    record=read(origin/'raw.json')
    scan=origin/'scan.png'
    full=origin/'raw.png'
    ensure(record==native['receipt'] and digest(scan)==record['source'] and digest(full)==record['sha256'],
           'Изменены данные первичного вызова модели.')
    w,h=native['size']
    dw,dh=native['padded']
    with Image.open(scan) as expanded,Image.open(source) as gray:
        ensure(expanded.size==(dw,dh) and expanded.mode=='L' and gray.size==(w,h) and gray.mode=='L' and
               np.array_equal(np.array(expanded),np.pad(np.asarray(gray),((0,dh-h),(0,dw-w)),mode='edge')),
               'Изменены поля исходного скана.')
    with Image.open(full) as rgb,Image.open(folder/'raw.png') as small:
        ensure(rgb.size==(dw,dh) and rgb.mode=='RGB' and small.mode=='RGB' and small.format=='PNG' and
               np.array_equal(np.array(rgb.crop((0,0,w,h))),np.asarray(small)),
               'В RAW попала другая версия раскраски.')


def match(home,album,page,job,row):
    witness=page['proof']
    index=witness['index']
    i=row['index']
    ensure(type(index)==int and index>=0 and witness['source']==row['source']['sha256'] and
           witness['adapter']==read(app.ADAPTER/'author.json')['proof']['sha256'] and
           page['book']==read(job/'book.json')['book'],'Альбом относится к другой книге или LoRA.')
    model=page['variants'].get('model')
    ensure(model and model['size']==row['size'] and model['sha256']==digest(local(album,Path(unquote(model['path'])))),
           'В альбоме отсутствует исходный авторский RAW.')
    old=locate(home,witness['render'],index,'native.json',witness['receipt'])
    source=old/str(index)
    measured=read(old/'setup.json')
    actual=setup(job,row)
    reuse.validate_setup(measured,actual)
    raw,mark,scan,card,native=guided(home,old,index)
    ensure(not mark.get('replay') and mark['raw']==model['sha256']==digest(raw)
           and mark['elapsed']==witness['elapsed'] and mark['peak']==witness['peak']
           and mark['native']==witness['receipt'] and mark['source']==witness['source'],
           'Не подтверждены исходный вызов и его параметры.')
    reuse.validate_native(mark,native,row['size'],environment())
    ensure(mark['latent']['sha256']==digest(source/'final.safetensors'),'Не совпадает конечный тензор.')
    original=locate(home,measured['guide'],index,'guide.json',mark['guide'])
    study=read(original/'setup.json')['profile']
    checked(card['mask'],original/str(index))
    if mark.get('constraint'):
        fields=locate(home,measured['regions'],index,'regions.json',mark['constraint'])
    else:
        fields=None
    before=sampler(fields,measured,index,mark['guide'],mark.get('constraint'))
    after=sampler(job/row['controls'],actual,i,row['guide_sha'],row['policy'])
    next_guide=read(job/row['fields']/str(i)/'guide.json')
    next_setup=read(job/row['fields']/'setup.json')
    omitted=rules.application(ROOT,next_setup,app.ADAPTER,read(app.ADAPTER/'run.json'))
    ensure(mark['source'] not in omitted and next_guide['source']==card['source']==row['source'] and
           mark['scan']==card['scan']['sha256']==next_guide['scan']['sha256'],
           'Это другой исходник, учебный пример или сетка.')
    request=reuse.request(measured,card,study,before)
    reuse.validate_request(request,reuse.request(actual,next_guide,next_setup['profile'],after))
    padded(source,native,scan)
    ensure(mark['cue']['changed']==count_guidance(next_guide),'Не совпадает площадь подсказки.')
    log=dict(version=reuse.VERSION,entry=mark,witness=witness,album=entry(album/'evidence.json'),setup=measured,
             old=entry(source/'accepted.json'),target=actual,request=request,verifier=digest(Path(__file__)))
    return source,log


def count_guidance(guide):
    with Image.open(checked(guide['scan'])) as gray,Image.open(checked(guide['hint'])) as hint:
        ensure(gray.mode=='L' and hint.mode=='RGB' and gray.size==hint.size,'Разные системы координат.')
        return int(np.any(np.array(gray)[...,None]!=np.asarray(hint),axis=2).sum())


def install(job,row,source,log):
    directory=child(job,row['render'])
    directory.mkdir(exist_ok=True)
    spec=directory/'setup.json'
    app.immutable(spec,log['target'])
    i=row['index']
    dest=directory/str(i)
    ensure(not dest.exists(),'Назначение занято. Перезаписи нет.')
    temp=directory/('.partial-'+str(i)+'-'+uuid4().hex)
    temp.mkdir()
    rec=dict(log['entry'],index=i,setup=digest(spec),guide=row['guide_sha'])
    if row['policy']:
        rec['constraint']=row['policy']
    log=dict(log,to={k:rec.get(k) for k in ('index','setup','guide','constraint')})
    for name in ('raw.png','native.json','final.safetensors'):
        with (source/name).open('rb') as old,(temp/name).open('xb') as fresh:
            shutil.copyfileobj(old,fresh)
    ensure(rec['raw']==digest(temp/'raw.png') and rec['native']==digest(temp/'native.json'),
           'Изменились файлы при чтении.')
    write(temp/'replay.json',log)
    rec['replay']=digest(temp/'replay.json')
    reuse.verify_copy(rec,log,temp)
    write(temp/'accepted.json',rec)
    ensure(not dest.exists(),'Повторное назначение результата.')
    temp.rename(dest)
    return app.accepted(job,row,log['witness']['adapter'])


def run(home,album,book,files,apply=False):
    """Separate import path. A failed transfer must never silently launch diffusion."""
    doc=read(album/'evidence.json')
    ensure(doc['schema']=='moss-comparison-2','Нужен проверенный альбом сравнений MOSS.')
    rows=inventory(ROOT/'input',book)
    selected=selection(rows,files=files)
    ids=sorted(set(variants(rows,selected).values()))
    ensure(ids,'Нет подходящих сканов.')
    flow=app.Flow(book,rows)
    with app.lock(flow.job):
        flow.initialize(False)
        plan=flow.prepare(ids)
        ready=flow.done(plan)
        report=[]
        for i,row in plan.items():
            name=rows[i]['scan']['name']
            if i in ready:
                print(name,'уже есть локальный результат')
                continue
            candidates=[page for group in doc['data'] for page in group['pages']
                        if page['proof']['source']==row['source']['sha256'] and page['book']==book]
            if len(candidates)!=1:
                print(name,'пропуск, число источников',len(candidates))
                continue
            try:
                entry_path,info=match(home,album,candidates[0],flow.job,row)
            except (ValueError,OSError,KeyError,TypeError) as error:
                print(name,'отказ',error,flush=True)
                continue
            if apply:
                confirmed=install(flow.job,row,entry_path,info)
                ensure(confirmed['raw']['sha256']==info['entry']['raw'],'Не подтверждено повторное использование.')
            print(name,'проверен' if not apply else 'импортирован',info['entry']['raw'][:12],flush=True)
            report.append(info['entry']['elapsed'])
        print('Совместимых страниц',len(report),'· старое время',round(sum(report),2),'с. Новых генераций нет.')


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--book',required=True)
    args.add_argument('--study',required=True)
    args.add_argument('--album',required=True)
    args.add_argument('--files',nargs='+',required=True)
    args.add_argument('--apply',action='store_true')
    p=args.parse_args()
    run(child(ROOT/'Logs',p.study),child(ROOT/'Result',p.album),p.book,p.files,p.apply)
