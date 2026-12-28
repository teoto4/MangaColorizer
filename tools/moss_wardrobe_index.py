"""Index visible figures independently of colourization. Archived scans can supply detection evidence."""
import argparse
import os
from pathlib import Path
import sys
import time

os.environ['OPENBLAS_NUM_THREADS']='4'
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
import cv2
from PIL import Image
from mip import wardrobe as w,fusion_people as people,instance_person,context_backends
from mip.runtime import local,digest
from moss_author_set import read,write,checked
from moss_cloth_audit import Scans

VERSION='moss-wardrobe-index-1'


def verify(cache):
    hc=context_backends.weights(ROOT,('head',),cache,pack='portraits')['head']
    _,person=instance_person.weights(ROOT,cache)
    return dict(people.verify(ROOT,cache,('identity.onnx','distance.onnx')),head=digest(hc),person=person)


def evidence(archive,scans):
    """Only original head descriptors and registered instance masks. Ignore all colour layers."""
    if not archive:
        return {}
    base=read(archive/'assembly.json')
    library=read(checked(base['pages'],archive))
    existing={}
    for rec in library:
        name=rec['source']['file']
        if not name.startswith('input/') or name[6:] not in scans.ids:
            continue
        i=scans.ids[name[6:]]
        if rec['source']['sha256']!=scans.rows[i]['sha256']:
            continue
        key=rec['folder']
        w.check(key.isdecimal())
        ref=archive/'parts'/key/'published.json'
        if not ref.is_file():
            continue
        info=read(ref)
        if info['source']!=rec['source']:
            continue
        if info['kind']=='archive':
            marker=base['reuse'][key]['observation']
        elif info['kind']=='hybrid':
            record=read(checked(info['record'],ROOT/'Logs'))
            proof=record['proof']
            marker=proof['inputs'][proof['index']]
        else:
            continue
        existing[i]=marker
    return existing


def detect(cache,source,i,archived,signatures):
    if i not in archived:
        meta,fields,descriptors=people.detect(ROOT,source.image(i),[],cache)
    else:
        stored=read(checked(archived[i],ROOT/'Logs'))
        pack=read(checked(stored['pack']['layers'],ROOT/'Logs'))
        if 'source' in pack:
            w.check(pack['source']['sha256']==source.rows[i]['sha256'] and
                    pack['source']['file']=='input/'+source.rows[i]['file'])
        with Image.open(checked(pack['scan'],ROOT/'Logs')) as scan:
            w.check(scan.mode=='L' and np.array_equal(np.asarray(scan),source.image(i)))
        meta=stored['meta']
        with np.load(checked(stored['maps'],ROOT/'Logs'),allow_pickle=False) as data:
            fields,descriptors=data['fields'],data['features']
    w.check(meta['version']==people.VERSION and all(meta['weights'][k]==v for k,v in signatures.items()))
    w.check(len(meta['heads'])==len(descriptors) and len(meta['figures'])==len(fields) and
            np.isfinite(fields).all() and np.isfinite(descriptors).all())
    heads=[{k:h[k] for k in ('figure','score','head','frame')} for h in meta['heads']]
    if heads:
        w.check(descriptors.shape==(len(heads),4,768))
    if len(fields):
        scores=fields.astype('f')
        highest=scores.max(axis=0)
        owner=(scores.argmax(axis=0)+1).astype('uint16')
        higher=np.maximum(0,np.partition(scores,-2,axis=0)[-2]) if len(scores)>1 else 0
        owner[(highest<.20)|(highest-higher<.45)]=0
    else:
        owner=np.zeros(instance_person.GRID,np.uint16)
    return heads,meta['figures'],owner,descriptors


def index(job,source,output,books,archive=None):
    start=time.monotonic()
    cv2.setNumThreads(3)
    cache={}
    signatures=verify(cache)
    inputs=[i for i,row in enumerate(source.rows) if row['book'] in books]
    w.check(set(books)=={source.rows[i]['book'] for i in inputs} and bool(inputs))
    pool=evidence(archive,source)
    settings=dict(version=VERSION,weights=signatures,scans=source.signature,inputs=inputs,
                  cache={str(i):pool[i] for i in inputs if i in pool},script=digest(Path(__file__)),
                  models=[digest(Path(m.__file__)) for m in (people,people.pc,instance_person)])
    output.mkdir(exist_ok=True,parents=True)
    spec=output/'setup.json'
    if spec.exists():
        w.check(read(spec)==settings)
    else:
        write(spec,settings)
    key=digest(spec)
    print('Scans',len(inputs),'cached detections',len(settings['cache']),flush=True)
    for n,i in enumerate(inputs):
        if (job/'STOP').exists():
            print('Stopped',flush=True)
            return
        dest=output/f'{i:04d}.npz'
        seal=dest.with_suffix('.json')
        if seal.exists():
            rec=read(seal)
            w.check(rec['index']==i and rec['setup']==key and rec['sha256']==digest(dest))
            continue
        heads,figures,owner,emb=detect(cache,source,i,pool,signatures)
        with dest.open('xb') as f:
            np.savez_compressed(f,owners=owner,faces=emb)
        write(seal,dict(index=i,setup=key,heads=heads,figures=figures,sha256=digest(dest)))
        if not n or (n+1)%10==0 or n+1==len(inputs):
            print(n+1,round(time.monotonic()-start,1),flush=True)


class Owners:
    def __init__(self,src,folder):
        self.home=folder
        self.key=digest(folder/'setup.json')
        info=read(folder/'setup.json')
        w.check(info['version']==VERSION and info['scans']==src.signature and
                info['weights']==verify({}))
        self.inputs=info['inputs']

    def load(self,i):
        f=self.home/f'{i:04d}.npz'
        data=read(f.with_suffix('.json'))
        w.check(data['index']==i and data['setup']==self.key and data['sha256']==digest(f))
        with np.load(f,allow_pickle=False) as cache:
            return dict(index=i,figures=data['figures'],heads=data['heads']),cache['owners'],cache['faces']


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('maps',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--archive',type=Path)
    cli.add_argument('--books',nargs='+',required=True)
    args=cli.parse_args()
    base=local(ROOT/'Logs',args.job)
    scans=Scans(local(base,args.maps))
    archive=local(ROOT/'Logs',args.archive) if args.archive else None
    index(base,scans,local(base,args.output),args.books,archive)
