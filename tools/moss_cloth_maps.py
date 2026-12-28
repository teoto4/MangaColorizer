"""Produce material votes and correspondence features from source drawings only."""
import argparse
import os
from pathlib import Path
import re
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from moss_cloth_encode import torch,Image,np,read,save,dino_model,dino_fields,scaled_field,verify_backbone
from mip.runtime import local,digest,fingerprint,local_gpu_job
from mip.moss_author import require
from mip import wardrobe as w

SCHEMA='moss-cloth-fields-1'


def natural(path):
    return [int(s) if s.isdecimal() else s.lower() for s in re.split(r'(\d+)',path.name)]


def plans(books):
    jobs=[]
    seen=set()
    for book in books:
        src=local(ROOT/'input',book)
        require(src.is_dir() and src not in seen and src!=(ROOT/'input').resolve(),'Unknown source')
        seen.add(src)
        pages=sorted([p for p in src.iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg','.webp')],key=natural)
        require(0<len(pages)<=500,'Unexpected volume size')
        for n,path in enumerate(pages):
            path=local(src,path)
            with Image.open(path) as im:
                require(getattr(im,'n_frames',1)==1 and max(im.size)<=8192 and min(im.size)>=240,
                        'Unexpected input page')
                size=list(im.size)
            jobs.append(dict(book=src.relative_to(ROOT/'input').as_posix(),position=n,name=path.stem,
                             file=path.relative_to(ROOT/'input').as_posix(),sha256=digest(path),size=size))
    require(len(jobs)<=1000,'Batch too large')
    return jobs


def load_head(profile):
    info=read(profile/'profile.json')
    require(info['schema']==w.SCHEMA and info['weights']==digest(profile/'head.npz') and
            info['classes']==list(w.LABELS),'Invalid classifier')
    require(verify_backbone('dino') in [m['config'] for m in info['encoders'].values()],
            'Changed visual encoder')
    with np.load(profile/'head.npz',allow_pickle=False) as data:
        weights={k:torch.from_numpy(v).to('cuda') for k,v in data.items()}
    require(bool(weights) and all(re.fullmatch(r'd(42|70)_(5|8|11|12)',k) and v.shape==(768,4)
                and torch.isfinite(v).all() for k,v in weights.items()),'Expected a DINO linear head')
    return weights


def field(model,im,weights):
    result=None
    scales=sorted({int(k[1:3]) for k in weights})
    require(len(scales)==1,'A single visual scale is required')
    features={}
    for key,x in dino_fields(model,im,scales):
        tokens=scaled_field(x)
        if key in weights:
            score=tokens@weights[key]
            result=score if result is None else result+score
        if key.endswith('_11'):
            features['tokens']=tokens.half().cpu().numpy()
    require(result is not None and torch.isfinite(result).all() and 'tokens' in features,'Missing field')
    features['scores']=result.cpu().numpy()
    return features


@torch.inference_mode()
def maps(job,profile,output,books):
    start=time.monotonic()
    torch.set_num_threads(4)
    weights=load_head(profile)
    info=dict(schema=SCHEMA,model=digest(profile/'profile.json'),program=digest(Path(__file__)),
              features=digest(ROOT/'tools/moss_cloth_encode.py'),inputs=plans(books))
    output.mkdir(exist_ok=True,parents=True)
    spec=output/'plan.json'
    if spec.exists():
        require(read(spec)==info,'Cannot mix input or model versions')
    else:
        save(spec,info)
    signed=digest(spec)
    model=dino_model()
    for i,r in enumerate(info['inputs']):
        if (job/'STOP').exists():
            print('Stopped',flush=True)
            return
        dest=output/f'{i:04d}.npz'
        receipt=dest.with_suffix('.json')
        if receipt.exists():
            old=read(receipt)
            require(old['index']==i and old['plan']==signed and old['map']==digest(dest),'Changed field')
            continue
        path=local(ROOT/'input',Path(r['file']))
        require(digest(path)==r['sha256'],'Changed input')
        with Image.open(path) as im:
            image=im.convert('RGB').convert('L')
        fields=field(model,image,weights)
        require(np.isfinite(fields['tokens']).all(),'Invalid visual tokens')
        with dest.open('xb') as f:
            np.savez(f,**fields)
        save(receipt,dict(index=i,map=digest(dest),plan=signed,shape=fields['scores'].shape))
        if i%20==0 or i+1==len(info['inputs']):
            print(i+1,round(time.monotonic()-start,1),torch.cuda.max_memory_allocated()//2**20,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('profile',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('books',nargs='+',type=Path)
    cli.add_argument('--portable',action='store_true',help='Load the classifier from the named author profile')
    opts=cli.parse_args()
    base=local(ROOT/'Logs',opts.job)
    if opts.portable:
        from mip import cloth_contracts
        bundle=local(ROOT/'models/moss-author',opts.profile)
        cloth_contracts.portable(bundle)
        head=bundle/'material'
    else:
        head=local(base,opts.profile)
    with local_gpu_job(ROOT):
        maps(base,head,local(base,opts.output),opts.books)
