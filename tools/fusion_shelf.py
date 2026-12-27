"""Verify the collection, reconcile one-sided wardrobe casts and publish an offline reader."""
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
from colour_trial import read,save,checked,check,entry
from mip.runtime import digest,local
from mip import fusion_pair as twin, moss_direct as direct
import fusion_library as library
from fusion_trial import inputs,png
from score_colour_trial import rgb


def reconcile(folder,view,run,proposals):
    data=read(checked(view['pack']['layers']))
    prior=read(checked(view['pack']['baseline']))
    gray,_,_,_,_,locked,panels=inputs(data)
    proof=run['report']
    baseline=rgb(prior['final'])
    original=rgb(run['final'])
    fg=rgb(prior['mask'])[:,:,0].astype('f')/255
    mask=rgb(run['mask'])[:,:,0]
    with np.load(checked(view['maps']),allow_pickle=False) as pack:
        result,actions=twin.reconcile(gray,baseline,original,fg,locked,pack['seg'],pack['ids'],mask,proposals)
    changed=np.any(result!=original,axis=2)
    if not actions or not changed.any():
        return dict(status='unchanged')
    check(not changed[locked|(fg<=.54)|(gray<=52)|(mask!=0)].any())
    check(np.array_equal(twin.ml.luma(result),twin.ml.luma(original)))
    tested=direct.audit(gray,cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB),result,locked,panels)
    check(tested==proof['checks'] and all(z['edges']==z['retained'] for z in tested))
    folder.mkdir(exist_ok=True,parents=True)
    name=folder/'checked.png'
    if name.exists():
        check(np.array_equal(rgb(entry(name)),result))
    else:
        png(name,result)
    return dict(status='adjusted',changes=actions,changed=int(changed.sum()),image=entry(name))


def select(job,plan,target,row,delivery,version):
    key=row['folder']
    check(delivery['source']==row['source'])
    source=checked(row['source'])
    output=checked(delivery['output'])
    check(source==library.donors.pin(source) and output.parent==target/row['book'])
    check(delivery['image']['sha256']==delivery['output']['sha256'])
    bundle=library.part(job,key)/'continuity'
    file=bundle/'audit.json'
    if file.exists():
        info=read(file)
        check(info['version']==version and info['original']==delivery['output'])
        check(checked(info['best']).is_relative_to(target))
        return info
    result=dict(status='unchanged')
    if delivery['kind'] not in ('colour','fallback'):
        reuse=plan['reuse'].get(key,{})
        run=read(checked(delivery['record']))
        check(run['final']==delivery['image'])
        if 'material' in reuse:
            obs=read(checked(reuse['observation']))
            definition=read(checked(reuse['ledger']))
            index=definition['inputs'].index(obs['pack'])
        else:
            index=run['proof']['index']
            obs=read(checked(run['proof']['inputs'][index]))
        pairs=list(twin.views(run['report'],index,obs['rows']))
        if pairs:
            result=reconcile(bundle,obs,run,pairs)
    best=output
    if result['status']=='adjusted':
        best=local(target/'Согласование',Path(row['book'])/output.name)
        best.parent.mkdir(parents=True,exist_ok=True)
        if not best.exists():
            library.publish.copied(result['image'],best)
        check(digest(best)==result['image']['sha256'])
    bundle.mkdir(parents=True,exist_ok=True)
    info=dict(result,version=version,original=delivery['output'],best=entry(best))
    save(file,info)
    return info


def reader(target,pages,ready):
    payload=[]
    for row in pages:
        book,name,key=row['book'],row['name'],row['folder']
        data=dict(book=book,name=name,colour=row['colour'])
        if key in ready:
            def link(asset):
                relative=(ROOT/asset['file']).relative_to(target).as_posix()
                return quote(relative,safe='/')
            receipt,score=ready[key]
            data.update(url=link(score['best']),prior=link(score['original']),
                        review=bool(receipt.get('review')),approved=score['status']=='adjusted')
        payload.append(data)
    value=json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    template=Path(__file__).with_name('fusion_reader.html').read_text('utf8')
    library.atomic(target/'Читать.html',template.replace('/*DATA*/[]',value))


def serve(job,watch=False):
    cv2.setNumThreads(3)
    plan=read(job/'assembly.json')
    target=local(ROOT/'Result',Path(plan['target']))
    pages=read(checked(plan['pages']))
    version=dict(rule=digest(Path(twin.__file__)),consumer=digest(Path(__file__)),
                 assembly=digest(job/'assembly.json'))
    done={}
    while True:
        count=len(done)
        for row in pages:
            key=row['folder']
            if key in done:
                continue
            doc=library.part(job,key)/'published.json'
            if not doc.exists():
                continue
            try:
                delivery=read(doc)
            except json.JSONDecodeError:
                time.sleep(.5)
                delivery=read(doc)
            score=select(job,plan,target,row,delivery,version)
            done[key]=delivery,score
            if score['status']=='adjusted':
                print('reconciled',key,score['changed'],flush=True)
        if len(done)!=count or not done:
            reader(target,pages,done)
            print('readable',len(done),'of',len(pages),flush=True)
        if len(done)==len(pages) or not watch or (job/'PAUSE').exists():
            break
        time.sleep(20)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('--watch',action='store_true')
    args=cli.parse_args()
    serve(local(ROOT/'Logs',args.job),args.watch)
