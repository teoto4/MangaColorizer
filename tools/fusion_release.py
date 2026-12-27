"""Final catalogue for previously checked prints. This process never runs a generator."""
import argparse
import json
from pathlib import Path
import sys
import time
from urllib.parse import quote

import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from colour_trial import read,checked,check,entry
from mip.runtime import digest,local
from mip import fusion_nearby as near, moss_direct as direct
import fusion_finish as finish
import fusion_library as library
from fusion_trial import inputs,png
from score_colour_trial import rgb


def verify(gray,image,after,locked,panels,changing_light=False):
    check(image.shape==after.shape and after.dtype==np.uint8)
    changed=np.any(image!=after,axis=2)
    check(not changed[locked|(gray<=52)].any())
    if not changing_light:
        check(np.array_equal(near.ml.luma(image),near.ml.luma(after)))
    scan=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
    before=direct.audit(gray,scan,image,locked,panels)
    after_checks=direct.audit(gray,scan,after,locked,panels)
    check(all(z['edges']==z['retained'] for z in after_checks))
    if not changing_light:
        check(before==after_checks)
    if any(old['passed'] and not new['passed'] for old,new in zip(before,after_checks)):
        return None
    return dict(changed=int(changed.sum()),edges=after_checks[-1]['edges'],
                protected=int(locked.sum()),checks=after_checks,light_adjusted=changing_light)


def refine(job,row,plan,delivery,prior,reader):
    key=row['folder']
    kind=delivery['kind']
    details={}
    if kind=='colour':
        return None,details
    image=rgb(prior['best'])
    if kind=='fallback':
        # Only an unregistered reference with the exact source dimensions is eligible.
        folder=library.part(job,key)/'input'/'1'
        layers=folder/'layers.json'
        if not layers.exists() or delivery['origin']!='direct-raw':
            return None,details
        data=read(layers)
        check(data['source']==row['source'])
        gray,moss,flux,_,body,lock,panels=inputs(data)
        check(np.array_equal(gray,library.donors.paint.read(checked(row['source']))))
        if not np.array_equal(image,moss) or lock.sum()!=delivery['protected']:
            return None,details
        after,notes=near.broad(gray,image,flux,body,lock)
        details.update(layers=entry(layers),hypotheses=notes)
        if not notes:
            return None,details
    else:
        run=read(checked(delivery['record']))
        spec,obs=finish.observation(delivery,plan,key,run)
        check(spec==prior['evidence'] and run['final']==delivery['image'])
        layers=read(checked(obs['pack']['layers']))
        baseline=read(checked(obs['pack']['baseline']))
        gray,moss,_,_,_,lock,panels=inputs(layers)
        check(list(gray.shape[::-1])==row['size'])
        fg=rgb(baseline['mask'])[:,:,0].astype('f')/255
        keep=lock|(rgb(run['mask'])[:,:,0]!=0)
        with np.load(checked(obs['maps']),allow_pickle=False) as pack:
            seg,hair=pack['seg'],pack['labels']
        after,kinds,notes=near.restore(gray,image,moss,fg,keep,seg,hair,reader)
        check(np.array_equal(kinds!=0,np.any(after!=image,axis=2)))
        details.update(evidence=spec,hypotheses=notes)
        if not kinds.any():
            return None,details
    report=verify(gray,image,after,lock,panels,kind=='fallback')
    if report is None:
        details['veto']='panel-contrast'
        return None,details
    if not report['changed']:
        return None,details
    return after,dict(details,report=report)


def signature(reader,job):
    return dict(rule=digest(Path(near.__file__)),consumer=digest(Path(__file__)),
                 source=digest(job/'assembly.json'),reader=reader.proof,
                 prior=digest(Path(near.prior.__file__)),edition=digest(Path(finish.__file__)))


def publish(job,target,row,plan,reader,version):
    key=row['folder']
    folder=library.part(job,key)
    edition=folder/'edition/audit.json'
    if not edition.exists():
        return None
    delivery=read(folder/'published.json')
    prior=read(edition)
    check(prior['source']==row['source']==delivery['source'])
    check(checked(prior['source'])==library.donors.validate(row))
    check(prior['version']['assembly']==version['source'])
    check(prior['version']['rule']==version['prior'] and prior['version']['consumer']==version['edition'])
    output=checked(delivery['output'])
    check(output.parent==target/row['book'])
    base=checked(prior['best'])
    check(base.is_relative_to(target) and base.name==output.name)
    directory=folder/'release'
    directory.mkdir(parents=True,exist_ok=True)
    file=directory/'audit.json'
    proof=dict(version=version,edition=entry(edition),input=prior['best'],original=delivery['output'])
    if file.exists():
        result=read(file)
        check(all(result[k]==v for k,v in proof.items()),'Stale catalogue receipt')
        check(checked(result['best']).is_relative_to(target))
        return result
    after,analysis=refine(job,row,plan,delivery,prior,reader)
    best=base
    if after is not None:
        best=local(target/'Детали',Path(row['book'])/base.name)
        best.parent.mkdir(parents=True,exist_ok=True)
        if not best.exists():
            png(best,after)
        check(np.array_equal(rgb(entry(best)),after))
    with Image.open(best) as page:
        check(list(page.size)==row['size'])
    if delivery['kind']=='colour':
        check(digest(best)==row['source']['sha256'])
    result=dict(proof,best=entry(best),status='adjusted' if after is not None else 'unchanged',
                review=delivery.get('review',[]),kind=delivery['kind'],origin=delivery.get('origin'),
                analysis=analysis)
    library.atomic(file,json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    return result


def index(target,pages,ready):
    payload=[]
    def link(asset):
        rel=(ROOT/asset['file']).relative_to(target).as_posix()
        check('..' not in rel.split('/'))
        return quote(rel,safe='/')
    for row in pages:
        key=row['folder']
        data=dict(book=row['book'],name=row['name'],colour=row['colour'])
        if key in ready:
            r=ready[key]
            changed=r['best']['sha256']!=r['original']['sha256']
            if r['origin']=='source-lettering':
                note='Сохранена страница с текстом'
            elif row['colour']:
                note='Цветной оригинал'
            elif r['kind']=='fallback':
                note='Резервная обработка'
            else:
                note='FLUX + MOSS'
            if changed:
                note+=' · уточнён цвет'
            if r['review']:
                note+=' · проверьте контраст'
            data.update(url=link(r['best']),prior=link(r['original']),summary=note,approved=changed)
        payload.append(data)
    text=json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    template=Path(__file__).with_name('fusion_reader.html').read_text('utf8')
    template=template.replace('Гибрид 2','Библиотека').replace('До согласования','До проверок')
    template=template.replace('После согласования','После проверок')
    check(template.count('/*DATA*/[]')==1 and 'current.summary' in template)
    library.atomic(target/'Библиотека.html',template.replace('/*DATA*/[]',text))


def summary(ready,total):
    records=list(ready.values())
    return dict(pages=len(records),total=total,adjusted=sum(r['status']=='adjusted' for r in records),
                different=sum(r['best']['sha256']!=r['original']['sha256'] for r in records),
                colour=sum(r['kind']=='colour' for r in records),
                lettering=sum(r['origin']=='source-lettering' for r in records),
                fallback=sum(r['kind']=='fallback' for r in records),
                review=sum(bool(r['review']) for r in records))


def serve(job,watch=False):
    cv2.setNumThreads(3)
    plan=read(job/'assembly.json')
    target=local(ROOT/'Result',Path(plan['target']))
    pages=read(checked(plan['pages']))
    if (job/'PAUSE').exists():
        return
    reader=near.Inspector(ROOT)
    version=signature(reader,job)
    ready={}
    def refresh():
        index(target,pages,ready)
        stats=summary(ready,len(pages))
        library.atomic(job/'release.json',json.dumps(stats,indent=2))
        print(time.strftime('%H:%M:%S'),'released',len(ready),'of',len(pages),
              'adjusted',stats['adjusted'],flush=True)
    while True:
        count=len(ready)
        for row in pages:
            if (job/'PAUSE').exists():
                break
            key=row['folder']
            if key in ready:
                continue
            result=publish(job,target,row,plan,reader,version)
            if result is None:
                continue
            ready[key]=result
            if result['status']=='adjusted':
                print('adjusted',key,result['analysis']['report']['changed'],flush=True)
            if (len(ready)-count)%10==0:
                refresh()
        if len(ready)!=count or not ready:
            refresh()
        if len(ready)==len(pages) or not watch or (job/'PAUSE').exists():
            break
        time.sleep(20)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('--watch',action='store_true')
    args=cli.parse_args()
    serve(local(ROOT/'Logs',args.job),args.watch)
