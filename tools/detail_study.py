"""Repack the same material observations. Default is text analysis only, no renderer."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import ai_plan
import book_context as context
import book_pairs as bp
import book_quality as quality
import story_release as release
from mip.cloth_book import child,ensure
from mip.runtime import digest,fingerprint,local
from mip import ink_color

WORKER=ROOT/'tools/moss_detail_worker.py'


def replay(base,name,budget):
    page=bp.read_page(base,name)
    pos=page['scan']['position']
    ensure(not page['cover'] and pos not in bp.attention(base),'Лист не подходит для проверки.')
    old=page['context']
    mode=old.get('render',{})
    ensure((mode.get('seed'),mode.get('steps'),mode.get('cfg'),mode.get('sampler'),mode.get('fan'))
           ==(7,30,3,'er_sde',0) and page['algorithm']==ink_color.VERSION and
           page['raw_size']==page['scan']['size'] and page['raw']['sha256']==mode['raw']
           and old.get('analysis',{}).get('status')=='ok','Нет исходного плана с нужным режимом.')
    bp.read_ref(page['raw'])
    prior=[dict(p['context'],number=p['scan']['position']+1) for p in bp.catalog(base)
           if p['scan']['position']<pos and not p['cover']]
    last={tuple(k):v for k,v in prior[-1].get('wardrobe',[])} if prior else {}
    new,_=ai_plan.compile_page(old['analysis'],context.palette(prior,pos+1),last,False,budget=budget)
    ensure(all(old[k]==new[k] for k in ('observations','wardrobe','panels')),
           'Палитра, одежда или панели изменились. Прямое сравнение невозможно.')
    def count(ctx):
        return sum(x['status']=='present' for x in quality.coverage(ctx))
    return page,dict(book=base.name,page=name,budget=budget,before=count(old),after=count(new),
                     total=len(new['observations']),prompt=new['prompt'],baseline=old['prompt'],
                     pair=fingerprint(page),compiler=digest(Path(ai_plan.__file__)),worker=digest(WORKER))


def run(base,name,budget,render=False):
    page,plan=replay(base,name,budget)
    job=local(ROOT/'Logs/reading-detail',Path(fingerprint(plan)))
    job.mkdir(parents=True,exist_ok=True)
    release.exclusive(job/'plan.json',bp.serialize(plan))
    if not render:
        return job
    ensure(1024<len(plan['prompt'])<=budget and plan['after']>plan['before'],
           'Нет добавленных адресов. Генерация не нужна.')
    scan=page['scan']
    n=scan['position']+1
    item=dict(sha256=scan['sha256'],prompt=plan['prompt'],index=n,action='color')
    path=local(ROOT/'input',Path(scan['file']))
    with release.lock(job):
        gray,views,guard,_=quality.layers(base,page)
        source=job/'scans'/f'{n:03}.png'
        record=release.scan(path,source,item)
        ensure(record['scan']==page['context']['render']['source'],'Изменился подготовленный скан.')
        receipt=job/'result.json'
        if receipt.exists():
            previous=release.read(receipt)
            key=previous['tag']
        else:
            log=job/(uuid.uuid4().hex+'.log')
            args=[str(release.STUDIO),'-B','-u','-X','utf8',str(WORKER),
                  '--scan',str(source.relative_to(ROOT/'Logs')),'--prompt',record['prompt']]
            with log.open('xb') as out:
                subprocess.run(args,cwd=ROOT,check=True,stdout=out,stderr=subprocess.STDOUT,
                               env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'})
            keys=re.findall(r'^SCENE_PROBE ([a-f0-9]{64})\s*$',log.read_text('utf8',errors='replace'),re.M)
            ensure(len(keys)==1,'Нет подтверждения результата.')
            key=keys[0]
        raw,info=release.verify(job,record,key)
        trial=release.read(raw.parent/'trial.json')
        ensure(trial['recipe']['script']==plan['worker'] and trial['recipe']['version']=='text-study/1',
               'Ожидался другой обработчик текста.')
        clr=bp.pixels(raw.read_bytes(),'RGB',scan['size'])
        orig,_,alignment=ink_color.transfer(gray,clr,guard)
        if page['translation_mask']:
            t=bp.pixels(bp.read_ref(page['translation_mask']),'L',scan['size'])>0
            clr=clr.copy()
            clr[t]=orig[t]=views['Original'][t]
        ensure(np.array_equal(orig[guard],views['Original'][guard]),'Различается защита печати.')
        versions={}
        for view,img in [('Original',orig),('Remake',clr)]:
            data=bp._png(img)
            bp.exclusive(child(job,view+'.png'),data)
            versions[view]=bp.sha(data)
        bp.exclusive(receipt,bp.serialize(dict(versions=versions,alignment=alignment,tag=key,
                                             tokens=trial['recipe']['tokens'],trial=info)))
    return job


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--book',required=True)
    cli.add_argument('--page',required=True)
    cli.add_argument('--edition')
    cli.add_argument('--budget',type=int,default=1780)
    cli.add_argument('--render',action='store_true')
    args=cli.parse_args()
    base=bp.current_folder(args.book) if args.edition is None else bp.edition_folder(args.book,args.edition)
    folder=run(base,args.page,args.budget,args.render)
    p=json.loads((folder/'plan.json').read_bytes())
    print(folder,p['before'],p['after'],p['total'],len(p['prompt']))
