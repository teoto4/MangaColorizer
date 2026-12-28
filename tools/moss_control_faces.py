"""Detect faces on actual monochrome controls without reading their corresponding colour targets."""
from pathlib import Path
import argparse
import sys
import os

os.environ['OPENBLAS_NUM_THREADS']='4'
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
from mip.runtime import local,digest
from mip.wardrobe import check
from moss_author_set import checked,read,write
from moss_wardrobe_index import detect,verify,Owners


class ControlFaces(Owners):
    def __init__(self,src,folder):
        self.home=folder
        self.key=digest(folder/'setup.json')
        info=read(folder/'setup.json')
        check(info['version']=='moss-control-portraits-1' and info['scans']==src.signature and
              info['weights']==verify({}))
        self.inputs=info['inputs']


class Controls:
    def __init__(self,home):
        self.home=home
        self.study=read(home/'set.json')
        self.rows=self.study['pairs']
        self.signature=digest(home/'set.json')

    def image(self,i):
        row=self.rows[i]
        check(row['group'] in ('validation','test') and not row.get('cue'))
        with Image.open(checked(row['scan'],self.home)) as pic:
            check(pic.mode=='L' and list(pic.size)==row['crop'][2:])
            return np.array(pic)


def index(src,folder,indices):
    cache={}
    signs=verify(cache)
    folder.mkdir(exist_ok=True,parents=True)
    spec=folder/'setup.json'
    body=dict(version='moss-control-portraits-1',code=digest(Path(__file__)),scans=src.signature,
              weights=signs,inputs=indices)
    if spec.is_file():
        check(body==read(spec))
    else:
        write(spec,body)
    key=digest(spec)
    for i in indices:
        f=folder/f'{i:04d}.npz'
        seal=f.with_suffix('.json')
        if seal.is_file():
            known=read(seal)
            check(known['index']==i and known['setup']==key and known['sha256']==digest(f))
            continue
        heads,figures,owner,emb=detect(cache,src,i,{},signs)
        with f.open('xb') as out:
            np.savez_compressed(out,owners=owner,faces=emb)
        write(seal,dict(index=i,setup=key,heads=heads,figures=figures,sha256=digest(f)))
        print(i,[(h['figure'],round(h['score'],2)) for h in heads],len(figures),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study',type=Path)
    cli.add_argument('name',type=Path)
    cli.add_argument('indices',nargs='+',type=int)
    args=cli.parse_args()
    base=local(ROOT/'Logs',args.study)
    index(Controls(base),local(base,args.name),args.indices)
