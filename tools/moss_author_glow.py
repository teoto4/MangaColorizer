"""Condense a verified training split into an optional light-key palette observation."""
from pathlib import Path
import argparse
import os
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
os.environ['OPENBLAS_NUM_THREADS']='4'
import cv2
import numpy as np
from PIL import Image
import semantic
from mip import cloth_highkey as keys,cloth_contracts as rules,context_backends as back,portrait_context as heads
from mip.runtime import digest,local,Registry,fingerprint
from mip.wardrobe import check
from moss_author_set import entry,checked,read,write
from moss_cloth_audit import Scans


def build(job,fields,adapter,out):
    card=rules.portable(adapter)
    train=rules.study_match(dict(study=entry(adapter/'base-study.json'),train=card['train']),
                            adapter,adapter/'base-study.json')
    data=read(adapter/'base-study.json')['split']['train']
    source=Scans(fields)
    check(read(fields/'plan.json')['model']==card['head'] and len(data)==len(train))
    target=back.weights(ROOT,('head',),{},pack='portraits')['head']
    net=heads.detector(target)
    identity=Registry(ROOT).resolve('identification')
    identity.verify()
    stamp=dict(schema=keys.VERSION,adapter=card['adapter'],train=sorted(train),layout=digest(target),
               identity=identity.version(),palette=card['head'],script=digest(Path(__file__)),
               code=[digest(Path(m.__file__)) for m in (heads,keys,semantic,rules)])
    audit=[]
    features=[]
    check(not out.exists())
    cv2.setNumThreads(3)
    for page,row in enumerate(data):
        if (job/'STOP').exists():
            return
        path=checked(row,ROOT/'input')
        index=source.ids[path.relative_to(ROOT/'input').as_posix()]
        check(digest(path)==source.rows[index]['sha256'] and row['sha256'] in train)
        gray=source.image(index)
        with Image.open(path) as im:
            colour=np.asarray(im.convert('RGB'))
        scores=cv2.resize(source.field(index)[1],gray.shape[::-1])
        evidence=[]
        for box,conf in list(heads.detect(net,gray,.62,736))[:4]:
            x,y,r,b=box
            if min(r-x,b-y)<120:
                continue
            h=keys.portrait(box,conf)
            h.update(page=page,sha256=row['sha256'],sample=keys.sample(colour,scores,box))
            evidence.append(h)
        if evidence:
            features.extend(list(heads.describe(gray,evidence)))
            audit.extend(evidence)
        print(page+1,len(evidence),flush=True)
    distances=heads.affinity(features,[])
    if distances is None:
        return
    outcome=keys.measure(audit,distances)
    if not outcome:
        print('No independent evidence for a high-key palette')
        return
    record=dict(contract=stamp,heads=audit,result=outcome)
    write(out,dict(record,signature=fingerprint(record)))
    print('Local style sample',outcome['tone'],outcome['source_count'],flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    for name in ('job','fields','adapter','result'):
        args.add_argument(name,type=Path)
    p=args.parse_args()
    base=local(ROOT/'Logs',p.job)
    build(base,local(base,p.fields),local(ROOT/'models/moss-author',p.adapter),local(base,p.result))
