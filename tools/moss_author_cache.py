"""Encode local pairs at pixel scale with the same frozen VAE as MOSS Native."""
from pathlib import Path
import argparse
import json
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import digest,local,local_gpu_job
from PIL import Image
import numpy as np


def pinned_vae():
    manifest=json.loads((ROOT/'artifacts.json').read_bytes())
    spec=next(x for x in manifest if x['kind']=='model' and x['name']=='flux2-vae.safetensors')
    path=ROOT/'models'/spec['name']
    if digest(path)!=spec['sha256']:
        raise ValueError('VAE changed')
    return path,spec['sha256']


def cache(job):
    from studio_anima import torch,comfy
    from safetensors.torch import save_file
    import comfy.latent_formats as formats
    from mip.moss_prompts import key_for,read_cache
    start=time.monotonic()
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise ValueError('CUDA required')
    source=job/'set.json'
    data=json.loads(source.read_bytes())
    vae_path,vae_hash=pinned_vae()
    text_key=key_for(ROOT,torch)
    text=read_cache(ROOT/'Logs/moss-prompts',text_key,torch)
    if text is None:
        raise ValueError('Run the installed MOSS prompt cache first')
    print(torch.__version__,torch.cuda.get_device_name(0),text[0][0][0][0].shape,flush=True)
    mask=job/'cache'
    mask.mkdir(exist_ok=False)
    vae=comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(vae_path),safe_load=True))
    vae.throw_exception_if_invalid()
    fmt=formats.Flux2()
    pairs=[]
    for i,r in enumerate(data['pairs']):
        if r['group']=='test':
            continue
        def get(name):
            p=local(job,ROOT/r[name]['file'])
            if digest(p)!=r[name]['sha256']:
                raise ValueError('Changed pair '+name)
            with Image.open(p) as im:
                return np.asarray(im.convert('RGB'))
        a,b=get('scan'),get('target')
        h,w=b.shape[:2]
        if a.shape!=b.shape or h%16 or w%16:
            raise ValueError('Pixel alignment failed')
        with torch.inference_mode():
            z=fmt.process_in(vae.encode(torch.from_numpy(np.stack([a,b])).float()/255.).float()).cpu().contiguous()
            if z.shape!=(2,128,h//16,w//16) or not torch.isfinite(z).all() or z.std()<.1:
                raise ValueError('Invalid latent')
            # Give chromatic regions more weight. Black strokes and paper still contribute.
            chroma=np.ptp(b,axis=2).astype('f').reshape(h//16,16,w//16,16).mean(axis=(1,3))
            weights=torch.from_numpy(.5+np.clip(chroma/36,0,1.5))[None,None]
            dest=mask/f'{i:03}.safetensors'
            save_file(dict(pair=z,weight=weights/weights.mean()),str(dest))
        pairs.append(dict(index=i,group=r['group'],file=dest.relative_to(job).as_posix(),sha256=digest(dest)))
        if not i or (i+1)%10==0:
            print('cached',i+1,'latent std',round(z.std().item(),3),'seconds',round(time.monotonic()-start,1),flush=True)
    meta=dict(source=digest(source),vae=vae_hash,code=digest(Path(__file__)),text=text[1],torch=str(torch.__version__),
              gpu=torch.cuda.get_device_name(0),pairs=pairs,peak=torch.cuda.max_memory_allocated()//2**20)
    with (mask/'cache.json').open('x') as out:
        json.dump(meta,out,indent=2)
    print('Cached',len(pairs),'pairs, peak MiB',meta['peak'],'elapsed',round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    folder=local(ROOT/'Logs',cli.parse_args().job)
    with local_gpu_job(ROOT):
        cache(folder)
