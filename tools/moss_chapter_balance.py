"""Freeze a reproducible optional garment-balance result on top of existing MOSS outputs."""
from pathlib import Path
import argparse
import sys
import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import local,digest
from mip import cloth_balance as bal
from mip.wardrobe import check
from moss_author_set import entry,checked,read,write
from moss_author_scores import pixels,metrics
from moss_continuity_report import guided


def load(job,run,control,i):
    image,meta,gray,guide,native=guided(job,run,i)
    name=run/'setup.json'
    setup=read(name)
    policy=control/str(i)/'regions.json'
    lock=control/'setup.json'
    space=read(lock)
    check(setup['regions']==digest(lock) and space['guide']==setup['guide']
          and digest(policy)==meta['constraint'])
    check(bool(space['owners']))
    region=read(policy)
    check(region['input']==meta['guide'] and region['spec']==setup['regions'] and region['index']==i)
    bitmap=checked(region['regions'],policy.parent)
    labels=pixels(bitmap,'L')
    rgb=pixels(image,'RGB')
    drawing=pixels(gray,'L')
    check(labels.shape==rgb.shape[:2])
    book=Path(guide['source']['file']).parent.as_posix()
    material=[]
    seen=set()
    for part in region['targets']:
        identifier=part['key']
        check(identifier>0 and identifier not in seen and int((labels==identifier).sum())==part['pixels'])
        seen.add(identifier)
        if part.get('material','cloth')!='cloth':
            continue
        who=guide['figures'][str(part['person'])]
        check(who['track']==part['track'] and who['mode']=='cloth' and
              len({r[0] for r in who['support']})>=2)
        key=bal.unique_key(book,part['track'],part['ab'])
        coverage=bal.aligned(drawing,rgb,labels==identifier)
        obs=bal.observe(rgb,labels==identifier,part['ab']) if coverage>=.83 else None
        if obs:
            obs.update(aligned=coverage,witnesses=[r[:2] for r in who['votes']])
        material.append((identifier,key,obs))
    check(set(np.unique(labels).tolist())-{0}==seen)
    signature=dict(owners=space['owners'],raw=entry(image),scan=entry(gray),native=entry(image.with_name('native.json')),
                   source=guide['source'],controls=entry(policy),label=entry(bitmap),
                   sampler=entry(name),record=entry(image.with_name('accepted.json')))
    return signature,material


def apply(job,requested,output):
    cv2.setNumThreads(3)
    records=[]
    history=[]
    clips={}
    keys=set()
    for trial,region,i in requested:
        check(i not in clips)
        signature,parts=load(job,local(job,trial),local(job,region),i)
        identity=signature['source']['sha256']
        check(identity not in keys)
        keys.add(identity)
        records.append(dict(index=i,**signature))
        clips[i]=parts
        history.extend((k,identity,obs) for _,k,obs in parts)
    check(len({r['owners'] for r in records})==1)
    targets=bal.consensus(history)
    # Local track ids are meaningful only in one index. Require direct common portrait witnesses too.
    for k in list(targets):
        seen=[{tuple(pair) for pair in obs['witnesses']} for label,_,obs in history if label==k and obs]
        if any(not a&b for i,a in enumerate(seen) for b in seen[i+1:]):
            del targets[k]
    check(targets)
    config=dict(schema=bal.VERSION,code=digest(Path(bal.__file__)),tool=digest(Path(__file__)),
                inputs=records,cv=cv2.__version__,numpy=np.__version__)
    home=local(job,output)
    lock=home/'setup.json'
    if lock.exists():
        check(read(lock)==config)
    else:
        home.mkdir(exist_ok=False)
        write(lock,config)
    version=digest(lock)
    for row in records:
        i=row['index']
        out=home/str(i)
        mark=out/'balance.json'
        if mark.is_file():
            known=read(mark)
            check(known['index']==i and known['setup']==version and known['raw']==row['raw'])
            checked(known['output'],out if known['changes'] else job)
            print('Reuse',i)
            continue
        original=pixels(checked(row['raw'],job),'RGB')
        result=original
        scan=pixels(checked(row['scan'],ROOT/'Logs'),'L')
        labels=pixels(checked(row['label'],job),'L')
        changes=[]
        for key,k,obs in clips[i]:
            if k not in targets or not obs:
                continue
            result,measures=bal.correct(result,labels==key,obs,targets[k])
            if measures['pixels']:
                changes.append(dict(id=key,track=k[1],reference=k[2],goal=targets[k],before=obs,**measures))
        out.mkdir(exist_ok=False)
        record=row['raw']
        if changes:
            with (out/'color.png').open('xb') as f:
                Image.fromarray(result).save(f)
            record=entry(out/'color.png')
        write(mark,dict(index=i,setup=version,raw=row['raw'],output=record,scan=row['scan'],
                        changes=changes,metrics=metrics(scan,result)))
        print(i,[(r['track'],r['pixels'],r['degrees'],r['goal']['pages']) for r in changes])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--group',action='append',nargs='+',required=True,help='render_folder controls_folder i ...')
    opts=cli.parse_args()
    check(all(len(seq)>=3 for seq in opts.group))
    data=[(Path(seq[0]),Path(seq[1]),int(i)) for seq in opts.group for i in seq[2:]]
    apply(local(ROOT/'Logs',opts.job),data,opts.output)
