"""One release worker for the hybrid catalogue, including cross-panel visual agreement."""
import argparse
import json
from functools import lru_cache
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from colour_trial import read,checked,check,entry
from mip.runtime import digest,local
from mip import fusion_scene as scene
import fusion_finish as finish
import fusion_library as library
import fusion_release as release
from fusion_trial import inputs,png
from score_colour_trial import rgb


def references(key,plan,lookup):
    """Only original evidence from the same reading window, no inferred chains."""
    window=plan['windows'].get(key,[key])
    index=window.index(key)
    stop=min(len(window),index+3)
    result=[]
    for other in window[max(0,index-2):stop]:
        check(lookup[other]['book']==lookup[key]['book'])
        if not lookup[other]['colour']:
            result.append(other)
    return result


def signals(job,key,plan,record):
    directory=library.part(job,key)
    delivery=read(directory/'published.json')
    run=read(checked(delivery['record']))
    stamp,obs=finish.observation(delivery,plan,key,run)
    check(record['analysis']['evidence']==stamp)
    data=read(checked(obs['pack']['layers']))
    prior=read(checked(obs['pack']['baseline']))
    gray,moss,_,_,_,locked,panels=inputs(data)
    image=rgb(record['best'])
    fg=rgb(prior['mask'])[:,:,0].astype('f')/255
    protected=locked|(rgb(run['mask'])[:,:,0]!=0)|np.any(image!=rgb(record['original']),axis=2)
    return dict(gray=gray,image=image,moss=moss,fg=fg,locked=locked,
                keep=protected,panels=panels,maps=obs['maps'])


def inspect(job,key,row,plan,record,read_panel):
    path=library.part(job,key)/'scene'/'panels.json'
    proof=dict(source=row['source'],release=record['best'],reader=read_panel.proof,
               engine=digest(Path(scene.__file__)))
    if path.exists():
        info=read(path)
        check(all(info[k]==v for k,v in proof.items()),'Panel evidence changed')
        return info
    notes=[]
    if record['kind'] not in ('colour','fallback'):
        data=signals(job,key,plan,record)
        _,notes=scene.evidence(data['gray'],data['image'],data['moss'],data['fg'],
                              data['locked'],data['panels'],read_panel)
    info=dict(proof,panels=notes)
    path.parent.mkdir(parents=True,exist_ok=True)
    library.atomic(path,json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False))
    return info


def roles(info,role):
    return [p['index'] for p in info['panels'] if role in p['roles']]


def apply(job,key,plan,observations,records):
    @lru_cache(maxsize=2)
    def maps(k):
        page=signals(job,k,plan,records[k])
        gray=page['gray']
        boxes=[p['rect'] for p in page['panels']]
        page['grid'],lines=scene.regions(gray.shape,boxes,scene.separators(gray))
        check(json.dumps(lines)==json.dumps([p['borders'] for p in observations[k]['panels']]))
        return page

    @lru_cache(maxsize=20)
    def describe(k,i,kind):
        data=maps(k)
        covered=(data['grid']==i)&~data['locked']
        if kind=='skin':
            covered&=data['fg']>.70
        return scene.descriptor(data['gray'],data['panels'][i]['rect'],covered)

    def swatch(k,i):
        page=maps(k)
        return scene.ref_hint(page['gray'],page['image'],page['moss'],page['fg'],
                              page['keep'],page['grid'],i)

    own=observations[key]
    cases=roles(own,'recheck-skin')
    devices=roles(own,'equipment')
    if not cases and len(devices)<2:
        return None,[]
    data=maps(key)
    gray,image,moss,fg,guard,grid=(data[k] for k in ('gray','image','moss','fg','keep','grid'))
    result=image.copy()
    changes=[]
    if cases:
        with np.load(checked(data['maps']),allow_pickle=False) as archive:
            seg,hair=archive['seg'],archive['labels']
        for i in cases:
            proposals=[]
            for k,info in observations.items():
                for j in roles(info,'warm-reference'):
                    match=scene.connect(describe(key,i,'skin'),describe(k,j,'skin'),k==key)
                    if match is not None:
                        proposals.append((match['inliers'],k,j,match))
            for _,k,j,match in sorted(proposals,reverse=True):
                ref=swatch(k,j)
                if ref is None:
                    continue
                vote=scene.correct_body(gray,image,moss,fg,guard,seg,hair,grid==i,ref,match)
                if vote is None:
                    continue
                checks=scene.put(image,result,vote)
                changes.append(dict(status='hypothesis',role='repeated-pose',panel=i,donor=k,
                                    other=j,geometry=match,**checks))
                break
    linked=[c for c in changes if c['role']=='repeated-pose']
    for action in linked:
        i,k,j=action['panel'],action['donor'],action['other']
        siblings=[c['panel'] for c in linked if c['panel']!=i and (c['donor'],c['other'])==(k,j)]
        if not siblings or k==key:
            continue
        for other in siblings:
            checks=scene.room(image,result,data,i,other,maps(k),j)
            if checks:
                changes.append(dict(status='hypothesis',role='repeated-wall',panel=i,
                                    donor=k,other=j,peer=other,**checks))
                break
    connected={}
    for pos,i in enumerate(devices):
        for j in devices[pos+1:]:
            match=scene.connect(describe(key,i,'object'),describe(key,j,'object'),True)
            if match:
                connected[i]=dict(source=i,other=j,geometry=match)
                connected[j]=dict(source=i,other=j,geometry=match)
    if connected:
        anchors=[swatch(key,i) for i in roles(own,'warm-reference')]
        tones=[z['tint'] for z in anchors if z is not None]
        anchor=np.median(tones,axis=0).tolist() if tones else None
        panels=list(connected)
        if anchor:
            panels+=roles(own,'oral')
        for i in panels:
            vote=scene.recover_panel(gray,image,moss,guard,grid==i,anchor)
            checks=scene.put(image,result,vote)
            changes.append(dict(status='hypothesis',role='close-up',panel=i,anchor=anchor,
                                pair=connected.get(i),**checks))
    describe.cache_clear()
    maps.cache_clear()
    if not changes or np.array_equal(image,result):
        return None,[]
    check(not np.any(image[guard]!=result[guard]))
    report=release.verify(gray,image,result,data['locked'],data['panels'])
    check(report is not None)
    return result,changes



def choose(job,target,key,plan,lookup,observed,ready,version):
    info=observed[key]
    needs_context=bool(roles(info,'recheck-skin'))
    scope=references(key,plan,lookup) if needs_context else [key]
    if not all(k in observed for k in scope):
        return None
    stamps=[entry(library.part(job,k)/'scene'/'panels.json') for k in scope]
    proof=dict(version=version,inputs=stamps)
    path=library.part(job,key)/'scene'/'audit.json'
    if path.exists():
        memo=read(path)
        check(all(memo[k]==v for k,v in proof.items()),'Old scene decision')
        check(checked(memo['best']).is_relative_to(target))
        return memo
    result,changes=apply(job,key,plan,{k:observed[k] for k in scope},ready)
    base=checked(ready[key]['best'])
    best=base
    if result is not None:
        best=local(target/'Сцены',Path(lookup[key]['book'])/base.name)
        best.parent.mkdir(parents=True,exist_ok=True)
        if not best.exists():
            png(best,result)
        check(np.array_equal(rgb(entry(best)),result))
    memo=dict(proof,changes=changes,best=entry(best))
    library.atomic(path,json.dumps(memo,ensure_ascii=False,indent=2,allow_nan=False))
    return memo


def catalogue(ready,final):
    return {k:dict(r,best=final[k]['best']) if k in final else r for k,r in ready.items()}


def update(job,target,rows,ready,final,preview):
    approved=catalogue(ready,final)
    report=release.summary(approved,len(rows))
    report.update(scene_checks=len(final),scene_adjusted=sum(bool(r['changes']) for r in final.values()))
    library.atomic(job/'scenes.json',json.dumps(report,indent=2))
    if not preview:
        release.index(target,rows,approved)
        library.atomic(job/'release.json',json.dumps(report,indent=2))
    print(time.strftime('%H:%M:%S'),'library',len(ready),'of',len(rows),
          'scenes',len(final),'changed',report['scene_adjusted'],flush=True)


def serve(job,watch=False,preview=False):
    if (job/'PAUSE').exists():
        return
    cv2.setNumThreads(3)
    plan=read(job/'assembly.json')
    target=local(ROOT/'Result',Path(plan['target']))
    pages=read(checked(plan['pages']))
    lookup={w['folder']:w for w in pages}
    check(len(lookup)==len(pages))
    reader=scene.PanelReader(ROOT)
    generator=None if preview else release.near.Inspector(ROOT)
    version=dict(rule=digest(Path(scene.__file__)),consumer=digest(Path(__file__)),
                 assembly=digest(job/'assembly.json'),reader=reader.proof)
    prior_version=None if preview else release.signature(generator,job)
    observed={}
    ready={}
    final={}
    while True:
        before=len(ready)
        for key,row in lookup.items():
            if (job/'PAUSE').exists():
                break
            if key in ready:
                continue
            if preview:
                path=library.part(job,key)/'release'/'audit.json'
                if not path.exists():
                    continue
                record=read(path)
                check(checked(record['best']).is_relative_to(target))
                library.donors.validate(row)
                check(record['version']['source']==version['assembly'])
            else:
                record=release.publish(job,target,row,plan,generator,prior_version)
                if record is None:
                    continue
            ready[key]=record
            observed[key]=inspect(job,key,row,plan,record,reader)
        for key in ready:
            if (job/'PAUSE').exists():
                break
            if key in final:
                continue
            data=choose(job,target,key,plan,lookup,observed,ready,version)
            if data is not None:
                final[key]=data
                if data['changes']:
                    print('scenes',key,[(p['panel'],p['changed']) for p in data['changes']],flush=True)
        if len(ready)!=before or not ready:
            update(job,target,pages,ready,final,preview)
        if len(final)==len(pages) or not watch or (job/'PAUSE').exists():
            break
        check(len(ready)<len(pages),'Unresolved scene context')
        time.sleep(20)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('--watch',action='store_true')
    cli.add_argument('--preview',action='store_true',help='Use existing receipts without changing a running reader')
    args=cli.parse_args()
    serve(local(ROOT/'Logs',args.job),args.watch,args.preview)
