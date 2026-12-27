"""Audit disputed local colours on the CPU. Consume frozen shelf receipts without rerendering."""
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
from mip import fusion_prior as choice, moss_direct as direct
import fusion_library as library
from fusion_trial import inputs,png
from score_colour_trial import rgb


def evaluate(obs,run,image,reader):
    prior=read(checked(obs['pack']['baseline']))
    gray,moss,raw,_,body,lock,panels=inputs(read(checked(obs['pack']['layers'])))
    check(gray.shape==image.shape[:2] and gray.shape==moss.shape[:2])
    fg=rgb(prior['mask'])[:,:,0].astype('f')/255
    flux,_=direct.align(gray,raw)
    marks=rgb(run['mask'])[:,:,0]
    # Do not undo a palette decision from a neighbouring page or wardrobe reconciliation.
    protect=lock|(marks!=0)|np.any(image!=rgb(run['final']),axis=2)
    with np.load(checked(obs['maps']),allow_pickle=False) as pack:
        seg,labels=pack['seg'],pack['labels']
    readings={}
    def classify(scan,box):
        key=tuple(box)
        if key not in readings:
            readings[key]=reader(scan,box)
        return readings[key]
    records=choice.discover(gray,moss,flux,fg,body,seg,protect,labels,classify)
    proof=dict(records=records,recheck_faces=[],moves=[],body_pixels=0,textile_pixels=0)
    if not any(z['role'] for z in records):
        return None,proof
    after,kinds,report=choice.arbitration(gray,moss,flux,image,fg,body,seg,protect,labels,
                        records,classify,[p['rect'] for p in panels],obs['meta']['heads'])
    proof.update(report,observations=[dict(box=list(k),tags=v) for k,v in readings.items()])
    changed=np.any(image!=after,axis=2)
    check(not changed[protect|(gray<=52)].any() and np.array_equal(changed,kinds!=0))
    check(np.array_equal(choice.ml.luma(image),choice.ml.luma(after)))
    if not changed.any():
        return None,proof
    checks=direct.audit(gray,cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB),after,lock,panels)
    check(checks==run['report']['checks'] and all(z['edges']==z['retained'] for z in checks))
    proof.update(changed=int(changed.sum()),edges=checks[-1]['edges'],protected=int(lock.sum()))
    return after,proof


def observation(delivery,plan,key,run):
    if delivery['kind']=='archive':
        spec=plan['reuse'][key]['observation']
    else:
        check(delivery['kind']=='hybrid')
        spec=run['proof']['inputs'][run['proof']['index']]
    return spec,read(checked(spec))


def choose(job,target,plan,row,delivery,score,reader,version):
    key=row['folder']
    check(delivery['source']==row['source'] and score['original']==delivery['output'])
    check(score['version']['assembly']==version['assembly'])
    original=checked(row['source'])
    check(original==library.donors.pin(original))
    base=checked(score['best'])
    output=checked(delivery['output'])
    check(output.parent==target/row['book'] and base.is_relative_to(target))
    check(base.name==output.name and delivery['image']['sha256']==delivery['output']['sha256'])
    directory=library.part(job,key)/'edition'
    receipt=directory/'audit.json'
    inputs=dict(version=version,original=score['best'],source=row['source'])
    if receipt.exists():
        result=read(receipt)
        check(all(result[k]==v for k,v in inputs.items()),'Stale supplement receipt')
        check(checked(result['best']).is_relative_to(target))
        return result
    directory.mkdir(parents=True,exist_ok=True)
    result=dict(inputs,status='unchanged',best=score['best'])
    if delivery['kind'] not in ('colour','fallback'):
        run=read(checked(delivery['record']))
        check(run['final']==delivery['image'])
        spec,obs=observation(delivery,plan,key,run)
        check(obs['pack'] and row['name']==run['name'])
        after,proof=evaluate(obs,run,rgb(score['best']),reader)
        result.update(evidence=spec,analysis=proof,run=delivery['record'])
        if after is not None:
            best=local(target/'Уточнения',Path(row['book'])/base.name)
            best.parent.mkdir(parents=True,exist_ok=True)
            if not best.exists():
                png(best,after)
            check(np.array_equal(rgb(entry(best)),after))
            result.update(status='adjusted',best=entry(best))
    with Image.open(checked(result['best'])) as art:
        check(list(art.size)==row['size'])
    library.atomic(receipt,json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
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
            delivery,score,result=ready[key]
            changed=result['status']=='adjusted'
            detail=score['status']=='adjusted'
            prior=result['original'] if changed else score['original']
            data.update(url=link(result['best']),prior=link(prior),
                        approved=changed or detail,review=bool(delivery.get('review')),
                        fallback=delivery['kind']=='fallback',
                        label='Уточнён цвет' if changed else 'Уточнена ткань' if detail else '')
        payload.append(data)
    text=json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    template=Path(__file__).with_name('fusion_reader.html').read_text('utf8')
    template=template.replace('Гибрид 2','Гибрид 2 · Итог').replace('До согласования','До уточнения')
    template=template.replace('После согласования','После уточнения')
    template=template.replace("current.approved?'Уточнена ткань':''","current.label")
    template=template.replace("current.url?'FLUX + MOSS'","current.fallback?'Резервная страница':current.url?'FLUX + MOSS'")
    check(template.count('/*DATA*/[]')==1)
    library.atomic(target/'Итог.html',template.replace('/*DATA*/[]',text))


def summary(ready,total):
    done=list(ready.values())
    reports=[r.get('analysis',{}) for _,_,r in done]
    return dict(pages=len(done),total=total,adjusted=sum(r['status']=='adjusted' for _,_,r in done),
                colour=sum(d['kind']=='colour' for d,_,_ in done),
                fallback=sum(d['kind']=='fallback' for d,_,_ in done),
                warnings=sum(bool(d.get('review')) for d,_,_ in done),
                body=sum(bool(r.get('body_pixels')) for r in reports),
                fabric=sum(bool(r.get('textile_pixels')) for r in reports),
                disputed_faces=sum(len(r.get('recheck_faces',[])) for r in reports))


def serve(job,watch=False):
    cv2.setNumThreads(3)
    plan=read(job/'assembly.json')
    target=local(ROOT/'Result',Path(plan['target']))
    pages=read(checked(plan['pages']))
    if (job/'PAUSE').exists():
        return
    ready={}
    reader=choice.LocalReader(ROOT)
    version=dict(rule=digest(Path(choice.__file__)),consumer=digest(Path(__file__)),
                 assembly=digest(job/'assembly.json'),reader=reader.proof)
    def publish():
        index(target,pages,ready)
        stats=summary(ready,len(pages))
        library.atomic(job/'edition.json',json.dumps(stats,indent=2))
        print(time.strftime('%H:%M:%S'),'verified',len(ready),'of',len(pages),
              'adjusted',stats['adjusted'],flush=True)
    while True:
        count=len(ready)
        for row in pages:
            if (job/'PAUSE').exists():
                break
            key=row['folder']
            if key in ready:
                continue
            folder=library.part(job,key)
            path=folder/'continuity'/'audit.json'
            if not path.exists():
                continue
            try:
                score=read(path)
            except json.JSONDecodeError:
                time.sleep(.5)
                score=read(path)
            delivery=read(folder/'published.json')
            result=choose(job,target,plan,row,delivery,score,reader,version)
            ready[key]=delivery,score,result
            if result['status']=='adjusted':
                r=result['analysis']
                print('adjusted',key,r['body_pixels'],r['textile_pixels'],flush=True)
            if (len(ready)-count)%5==0:
                publish()
        if len(ready)!=count or not ready:
            publish()
        if len(ready)==len(pages) or not watch or (job/'PAUSE').exists():
            break
        time.sleep(20)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('--watch',action='store_true')
    args=cli.parse_args()
    serve(local(ROOT/'Logs',args.job),args.watch)
