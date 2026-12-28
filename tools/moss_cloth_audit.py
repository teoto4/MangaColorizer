"""Evaluate the material memory on fixed points without supplying them to the classifier."""
import argparse
import functools
from pathlib import Path
import sys
import os
import time

os.environ['OPENBLAS_NUM_THREADS']='4'
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
import cv2
from PIL import Image
from mip.runtime import local,digest
from mip import wardrobe as w,cloth_memory as cm
from moss_author_set import read,write


class Scans:
    def __init__(self,directory):
        self.home=directory
        meta=read(directory/'plan.json')
        w.check(meta['schema']=='moss-cloth-fields-1')
        self.rows=meta['inputs']
        self.signature=digest(directory/'plan.json')
        self.ids={row['file']:i for i,row in enumerate(self.rows)}
        w.check(len(self.ids)==len(self.rows))

    def image(self,i):
        row=self.rows[i]
        path=local(ROOT/'input',Path(row['file']))
        w.check(row['sha256']==digest(path))
        with Image.open(path) as im:
            w.check(list(im.size)==row['size'])
            return np.array(im.convert('RGB').convert('L'))

    @functools.lru_cache(maxsize=7)
    def field(self,i):
        src=self.home/f'{i:04d}.npz'
        seal=read(src.with_suffix('.json'))
        w.check(seal['plan']==self.signature and seal['index']==i and seal['map']==digest(src))
        with np.load(src,allow_pickle=False) as file:
            a,b=file['tokens'].astype('f'),file['scores'].astype('f')
        w.check(list(b.shape)==seal['shape'] and a.shape[:2]==b.shape[:2])
        return a,b

    def nearby(self,i):
        row=self.rows[i]
        for j in range(max(0,i-2),min(i+3,len(self.rows))):
            if cm.related(row,self.rows[j]):
                yield self.rows[j],self.field(j)

    def plan(self,i):
        return cm.memory(self.rows[i],self.field(i),self.nearby(i))


def evaluate(case,source):
    i=source.ids[case['source']['file']]
    w.check(source.rows[i]['sha256']==case['source']['sha256'])
    gray=source.image(i)
    base=source.field(i)[1]
    memory,info=source.plan(i)
    x,y=np.int32(case['marks'])[:,:2].T
    values={}
    for name,g in [('single',base),('adjacent',memory)]:
        values[name]=cv2.resize(g,gray.shape[::-1])[y,x]
        values[name+'_lines']=cm.resolve(gray,g)[0][y,x]
    return values,info


def audit(job,folder,target):
    start=time.monotonic()
    cv2.setNumThreads(3)
    source=Scans(folder)
    labels=job/'annotations.json'
    items=read(labels)['items']
    info=dict(scans=source.signature,labels=digest(labels),code=digest(Path(cm.__file__)),tool=digest(Path(__file__)))
    for group in ('val','test','transfer'):
        table={}
        for case in items:
            if case['group']!=group:
                continue
            marks,_=w.flatten([case])
            y=marks[:,3]
            values,log=evaluate(case,source)
            table[case['id']]=dict(info=log,details={k:w.quality(y,a) for k,a in values.items()},
                                   truth=y.tolist(),scores={k:v.round(5).tolist() for k,v in values.items()})
        labels_test=np.concatenate([row['truth'] for row in table.values()])
        group_stats={}
        for name in next(iter(table.values()))['scores']:
            prediction=np.concatenate([row['scores'][name] for row in table.values()])
            report=w.quality(labels_test,prediction)
            sure=(w.confidence(prediction)>.25)&np.isin(prediction.argmax(1),(1,3))
            report.update(kept=int(sure.sum()),correct_kept=int(np.sum(sure&(prediction.argmax(1)==labels_test))))
            group_stats[name]=report
            print(group,name,report['correct'],report['swaps'],report['skin_cloth'],report['correct_kept'],
                  '/',report['kept'],round(time.monotonic()-start,1),flush=True)
        info[group]=dict(stats=group_stats,cases=table)
    write(target,info)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('maps',type=Path)
    cli.add_argument('output',type=Path)
    opts=cli.parse_args()
    base=local(ROOT/'Logs',opts.job)
    audit(base,local(base,opts.maps),local(base,opts.output))
