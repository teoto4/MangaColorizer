"""Train an isolated material head, freeze it, then measure on independent scans."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ['OPENBLAS_NUM_THREADS']='4'
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from mip import wardrobe as w
from mip.runtime import local,digest,fingerprint
from moss_author_set import read,write


def load_data(job,locations):
    labels=job/'annotations.json'
    items=read(labels)['items']
    points,groups=w.flatten(items)
    encoders={}
    data={}
    for name in locations:
        folder=local(job,name)
        e=read(folder/'evidence.json')
        path=folder/'points.npz'
        w.check(e['format']=='moss-cloth-scan-v1' and e['features']==digest(path) and
                e['rows']==digest(labels) and e['script']==digest(ROOT/'tools/moss_cloth_encode.py'))
        with np.load(path,allow_pickle=False) as table:
            for k,v in table.items():
                w.check(k not in data and v.shape==(len(points),768 if k.startswith('d') else 3072))
                data[k]=v.astype('f')
        encoders[str(name)]=dict(file=digest(folder/'evidence.json'),config=e['encoder'])
    return items,points,groups,data,encoders


def measure(items,points,groups,features,head,split):
    sel=groups==split
    idx=points[sel,0]
    labels=points[sel,3]
    scores=w.predict({k:features[k][sel] for k in head},head)
    cases={}
    for i in np.unique(idx):
        subset=idx==i
        part=points[sel][subset]
        pred=scores[subset]
        cases[items[i]['id']]=dict(stats=w.quality(labels[subset],pred),marks=part[:,1:].tolist(),
                                     scores=pred.round(5).tolist())
    return dict(stats=w.quality(labels,scores),cases=cases)


def save_model(job,locations,out):
    inputs=load_data(job,locations)
    items,points,groups,data,encoders=inputs
    head,meta=w.fit(points,groups,data)
    result=measure(*inputs[:4],head,'val')
    w.check(meta['comparisons'][meta['chosen']]['report']==result['stats'])
    out.mkdir(exist_ok=False,parents=True)
    file=out/'head.npz'
    with file.open('xb') as f:
        np.savez(f,**head)
    meta.update(weights=digest(file),encoders=encoders,annotations=digest(job/'annotations.json'),
                algorithm=digest(Path(w.__file__)),fit=digest(Path(__file__)))
    write(out/'profile.json',meta)
    write(out/'validation.json',result)
    for k,row in meta['comparisons'].items():
        r=row['report']
        print(k,r['correct'],r['macro'],r['skin_cloth'],r['swaps'],row['score'])
    print('Winner',meta['chosen'],result['stats'])


def evaluate(job,out):
    path=out/'profile.json'
    spec=read(path)
    items,points,groups,features,encoders=load_data(job,[Path(p) for p in spec['encoders']])
    w.check(spec['weights']==digest(out/'head.npz') and encoders==spec['encoders'] and
            spec['annotations']==digest(job/'annotations.json') and
            spec['algorithm']==digest(Path(w.__file__)) and spec['fit']==digest(Path(__file__)))
    with np.load(out/'head.npz',allow_pickle=False) as f:
        head=dict(f)
    audits=dict(profile=digest(path))
    for group in ('test','transfer'):
        audits[group]=measure(items,points,groups,features,head,group)
        print(group,audits[group]['stats'])
    write(out/'evaluation.json',audits)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--fit',nargs='+',type=Path)
    args=cli.parse_args()
    base=local(ROOT/'Logs',args.job)
    out=local(base,args.output)
    if args.fit:
        save_model(base,args.fit,out)
    else:
        evaluate(base,out)
