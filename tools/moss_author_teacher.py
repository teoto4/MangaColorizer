"""Capture actual MOSS solver states on training fragments only. No page output or RGB decoder."""
import argparse
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from studio_anima import torch,comfy
import comfy.samplers
import comfy.latent_formats
import comfy.k_diffusion.sampling as sampling
from safetensors.torch import save as encode
from mip import moss_author as net,moss_prompts
from mip.runtime import local,digest,local_gpu_job,fingerprint
from mip.moss_author import require
import moss_author_train as fit
from moss_author_render import adapter,read,save

VERSION='moss-teacher-trajectory-1'
STEPS=(5,12,17,21,24,27,29)


def schedule(study,bank):
    """One view per printed page. Alternate unassisted and lightly hinted line art."""
    groups={}
    train={row['sha256'] for row in study['split']['train']}
    for part in ('validation','test','evaluation'):
        require(train.isdisjoint(p['sha256'] for p in study['split'][part]),'Source in both sets')
    for index,_ in bank:
        item=study['pairs'][index]
        require(item['group']=='train' and item['source'] in study['split']['train'],'Held-out view')
        groups.setdefault(item['source']['sha256'],[]).append(index)
    require(set(groups)==train and len(groups)>=6,'Missing training pages')
    order=[]
    for n,ids in enumerate(groups.values()):
        rows=[i for i in ids if bool(study['pairs'][i]['cue'])==bool(n%2)]
        if not rows:
            rows=ids
        def quality(i):
            ratios=study['pairs'][i]['fractions']
            return sum(min(.19,v) for j,v in enumerate(ratios) if j>0)
        order.append(max(rows,key=quality))
    return order


def teacher(model,ref,conds,seed):
    """Use the installed sampler and skip exactly the unconditional pass of block 22."""
    fmt=comfy.latent_formats.Flux2()
    latent_in=fmt.process_out(ref.float())
    require(torch.allclose(fmt.process_in(latent_in),ref.float(),atol=2e-6),'Reference conversion')
    tensor=torch.zeros_like(latent_in)
    def anchored(branch):
        return [[a,dict(detail,reference_latents=[latent_in])] for a,detail in branch]
    pos,neg=map(anchored,conds)
    torch.manual_seed(seed)
    noise=comfy.sample.prepare_noise(tensor,seed)
    call=sampling.sample_er_sde
    rows={}
    def capture(*args,**kwargs):
        callback=kwargs.get('callback')
        def keep(state):
            i=int(state['i'])
            if i in STEPS:
                require(i not in rows,'Duplicate solver state')
                x=state['x'].detach().float()
                clean=state['denoised'].detach().float()
                require(x.shape==clean.shape==ref.shape and torch.isfinite(x).all() and
                        torch.isfinite(clean).all(),'Solver state shape')
                rows[i]=(float(state['sigma']),x.cpu().clone(),clean.cpu().clone())
            if callback:
                callback(state)
        kwargs['callback']=keep
        return call(*args,**kwargs)
    with patch.object(sampling,'sample_er_sde',capture),net.moss_resident.shared_reference(
             model.model.diffusion_model,torch,enabled=True):
        result=comfy.sample.sample(model,noise,30,3.,'er_sde','simple',pos,neg,tensor,
                      denoise=1.,seed=seed,disable_pbar=True)
    require(tuple(rows)==STEPS,'Not all solver frames were observed')
    require(torch.allclose(fmt.process_in(result.float().cpu()),rows[29][2],atol=2e-5,rtol=2e-4),
            'Observed endpoint was not the actual denoised sample')
    return dict(x=torch.cat([v[1] for v in rows.values()]).contiguous(),
                clean=torch.cat([v[2] for v in rows.values()]).contiguous(),
                sigma=torch.tensor([v[0] for v in rows.values()],dtype=torch.float32))


@torch.inference_mode()
def capture(job,run,output,limit):
    start=time.monotonic()
    torch.set_num_threads(4)
    banks,known=fit.get_cache(job)
    study=read(job/'set.json')
    indices=schedule(study,banks['train'])
    require(limit is None or 1<=limit<=len(indices),'Invalid limit')
    source=dict(banks['train'])
    proof,tables=adapter(job,run,None)
    key=moss_prompts.key_for(ROOT,torch)
    cached=moss_prompts.read_cache(ROOT/'Logs/moss-prompts',key,torch)
    require(cached and cached[1]==known,'Prompt mismatch')
    meta=dict(schema=VERSION,cache=digest(job/'cache/cache.json'),adapter=proof,
              indices=indices,steps=list(STEPS),sampler='er_sde',iterations=30,seed=7,cfg=3.,
              text=known,torch=str(torch.__version__),hardware=torch.cuda.get_device_name(0),
              code=[digest(Path(m.__file__)) for m in (sampling,comfy.sample,comfy.samplers,net,net.moss_resident)],
              capture=digest(Path(__file__)))
    output.mkdir(exist_ok=True,parents=True)
    setup=output/'setup.json'
    if setup.exists():
        require(read(setup)==meta,'Cannot combine two solver runs')
    else:
        save(setup,meta)
    stamp=digest(setup)
    remaining=[]
    for i in indices[:limit]:
        receipt=output/f'{i}.json'
        if receipt.is_file():
            known=read(receipt)
            require(known['index']==i and known['setup']==stamp and
                    known['state']==digest(output/f'{i}.safetensors'),'Changed teacher sample')
        else:
            remaining.append(i)
    if not remaining:
        print('Cached',len(indices[:limit]))
        return
    pair=net.moss_resident.load(net.manifest(ROOT))
    require(pair is not None,'Insufficient VRAM for author pilot')
    model,_=pair
    net.fold(model.model.diffusion_model,tables,1.)
    def skip(block,extra):
        cond=block['transformer_options'].get('cond_or_uncond',[])
        if cond and all(x==1 for x in cond):
            return {'img':block['img']}
        result=extra['original_block'](block)
        if 1 in cond:
            for tag,x,z in zip(cond,block['img'].chunk(len(cond)),result['img'].chunk(len(cond))):
                if tag==1:
                    z.copy_(x)
        return result
    model.set_model_patch_replace(skip,'dit','single_block',22)
    print('Training only',len(indices),'missing',len(remaining),'adapter',proof['sha256'][:12],flush=True)
    for i in remaining:
        if (job/'STOP').exists() or (output/'STOP').exists():
            print('Stopped',flush=True)
            return
        before=time.monotonic()
        result=teacher(model,source[i]['pair'][:1],cached[0],meta['seed'])
        file=output/f'{i}.safetensors'
        with file.open('xb') as f:
            f.write(encode(result))
        mark=dict(index=i,setup=stamp,source=study['pairs'][i]['source']['sha256'],state=digest(file),
                  seconds=round(time.monotonic()-before,2),peak=int(torch.cuda.max_memory_allocated()//2**20))
        save(output/f'{i}.json',mark)
        if i==indices[0]:
            print('sigmas',result['sigma'].tolist(),flush=True)
        print(i,'elapsed',round(time.monotonic()-start,1),'sec',mark['seconds'],'peak',mark['peak'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('run',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--limit',type=int)
    args=cli.parse_args()
    base=local(ROOT/'Logs',args.job)
    with local_gpu_job(ROOT):
        capture(base,args.run,local(base,args.out),args.limit)
