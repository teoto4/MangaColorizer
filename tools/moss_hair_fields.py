"""Read local hair evidence at native coordinates. Never transfer an anonymous head onto a body."""
import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import sys
import time

os.environ['OPENBLAS_NUM_THREADS']='4'
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
import cv2
import semantic
from mip import partial_hair as hair
from mip.wardrobe import check
from mip.runtime import digest,local,local_gpu_job,Registry
from moss_author_set import read,write
from moss_wardrobe_index import Owners,Scans


def measure(job,source,people,out,ids,gpu):
    start=time.monotonic()
    weight=Registry(ROOT).resolve('materials')
    weight.verify()
    check(len(weight.weights)==1 and weight.weights[0].path==ROOT/'models/skin.onnx')
    check(len(set(ids))==len(ids) and set(ids)<=set(people.inputs))
    cv2.setNumThreads(3)
    proof=dict(schema='moss-portrait-fields-1',masks=weight.version(),code=digest(Path(__file__)),
               parser=digest(Path(hair.__file__)),net=digest(Path(semantic.__file__)),
               provider='DmlExecutionProvider' if gpu else 'CPUExecutionProvider',
               scans=source.signature,owners=people.key)
    out.mkdir(exist_ok=True,parents=True)
    spec=out/'setup.json'
    if spec.is_file():
        check(read(spec)==proof)
    else:
        write(spec,proof)
    net=None
    stop=lambda:(job/'STOP').exists() or (out/'STOP').exists()
    for i in ids:
        if stop():
            return
        state=out/f'{i:04d}.json'
        path=state.with_suffix('.npz')
        if state.is_file():
            known=read(state)
            check(known['index']==i and known['setup']==digest(spec) and known['result']==digest(path))
            continue
        meta,_,_=people.load(i)
        g=source.image(i)
        rows=[]
        data={}
        for j,h in enumerate(meta['heads']):
            l,t,r,b=h['head']
            if min(r-l,b-t)<48 or h['score']<.45:
                continue
            if net is None:
                net=semantic.session('skin',gpu)
                check(net.get_providers()[0]==proof['provider'])
            rect,maps=hair.parse(g,h['head'],net,stop)
            check(maps.shape==(4,rect[3]-rect[1],rect[2]-rect[0]) and maps.max()<=11)
            data[str(j)]=maps
            rows.append(dict(local=j,rect=rect,head=h['head'],figure=h['figure']))
        with path.open('xb') as f:
            np.savez_compressed(f,**data)
        write(state,dict(index=i,setup=digest(spec),rows=rows,result=digest(path)))
        print(i,len(rows),round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('job','maps','people','output'):
        cli.add_argument(name,type=Path)
    cli.add_argument('indices',nargs='+',type=int)
    cli.add_argument('--gpu',action='store_true')
    args=cli.parse_args()
    base=local(ROOT/'Logs',args.job)
    sc=Scans(local(base,args.maps))
    owners=Owners(sc,local(base,args.people))
    with local_gpu_job(ROOT) if args.gpu else nullcontext():
        measure(base,sc,owners,local(base,args.output),args.indices,args.gpu)
