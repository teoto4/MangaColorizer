"""Learn the VAE colour response from aligned, verified training latents, on CPU."""
import argparse
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
import torch
from safetensors.torch import save_file,load_file
from mip.runtime import local,digest
from mip import moss_colour_steer as steer,moss_colour_head as ch
from mip.moss_author import require
from moss_author_keep import read
import json


def entry(path):
    return dict(file=path.relative_to(ROOT).as_posix(),sha256=digest(path))


def chroma(x):
    """sRGB D65 to a*,b* without an OpenCV dependency in Studio."""
    z=x.float()/255
    z=torch.where(z<.04045,z/12.92,((z+.055)/1.055).pow(2.4))
    m=z.new_tensor([[.4124564,.3575761,.1804375],[.2126729,.7151522,.0721750],[.0193339,.1191920,.9503041]])
    xyz=(z@m.T)/z.new_tensor([.95047,1.,1.08883])
    v=torch.where(xyz>(6/29)**3,torch.pow(xyz,1/3),xyz*(29/6)**2/3+4/29)
    p,q,r=v.unbind(-1)
    h,w=x.shape[:2]
    return torch.stack((500*(p-q),200*(q-r))).reshape(2,h//16,16,w//16,16).mean((2,4))


def aligned(older,study,cache,group):
    pairs=[]
    targets=[]
    for item in cache['pairs']:
        r=study['pairs'][item['index']]
        if r['group']!=group or r['mode']!='gray':
            continue
        require(r['source'] in study['split'][group] and item['group']==group and not r.get('cue'),
                'Non-grayscale calibration crop')
        f=local(older/'cache',older/item['file'])
        require(item['sha256']==digest(f),'Changed cache')
        rgb_path=local(older,ROOT/r['target']['file'])
        require(digest(rgb_path)==r['target']['sha256'],'Changed RGB calibration sample')
        with Image.open(rgb_path) as pic:
            rgb=torch.from_numpy(np.array(pic.convert('RGB')))
        pairs.append(load_file(str(f),device='cpu')['pair'])
        targets.append(chroma(rgb))
    return torch.stack(pairs),torch.stack(targets)


def build(older,new,head,home):
    torch.set_num_threads(4)
    start=time.monotonic()
    p=read(older/'set.json')
    q=read(new/'set.json')
    cache=read(older/'cache/cache.json')
    require(cache['source']==q['parent']['sha256']==digest(older/'set.json') and
            p['split']==q['split'] and
            cache['vae']==read(new/'cache/cache.json')['vae'],'Changed reference')
    train={row['sha256'] for row in p['split']['train']}
    for group in ('validation','test','evaluation'):
        require(not train.intersection(row['sha256'] for row in p['split'][group]),'Data leakage')
    decoder=ch.restore(head,read(head/'head.json'),digest(new/'cache/cache.json'))
    z,t=aligned(older,p,cache,'train')
    axis=steer.directions(z[:,1]-z[:,0],t)
    val,target=aligned(older,p,cache,'validation')
    before=decoder(val[:,0])*ch.SCALE
    delta=target-before
    after=decoder(val[:,0]+steer.response(delta,axis))*ch.SCALE
    score=lambda v:round(float((v-target).norm(dim=1).mean()),5)
    stats=dict(before=score(before),response=score(after),reconstruction=score(decoder(val[:,1])*ch.SCALE))
    require(stats['response']<.62*stats['before'],'Unreliable colour response')
    home.mkdir(exist_ok=False)
    save_file(dict(axes=axis),str(home/'axes.safetensors'))
    proof=dict(schema=steer.VERSION,code=digest(Path(steer.__file__)),tool=digest(Path(__file__)),
               cache=entry(older/'cache/cache.json'),decoder=entry(head/'head.json'),
               file=digest(home/'axes.safetensors'),training=len(z),validation=len(val),probe=stats)
    with (home/'proof.json').open('x') as out:
        json.dump(proof,out,indent=2,allow_nan=False)
    require(torch.equal(steer.restore(home,proof),axis),'Invalid stored calibration')
    print('Cell colour response, not an image score',stats,'seconds',round(time.monotonic()-start,1))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('earlier',type=Path)
    cli.add_argument('job',type=Path)
    cli.add_argument('head',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    base=local(ROOT/'Logs',args.job)
    build(local(ROOT/'Logs',args.earlier),base,local(base,args.head),local(base,args.output))
