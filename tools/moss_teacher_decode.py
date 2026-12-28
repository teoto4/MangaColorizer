"""Decode already captured learning endpoints with the original VAE. Never samples MOSS."""
from pathlib import Path
import argparse
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from studio_anima import torch,Image,np,comfy
import comfy.latent_formats
from safetensors.torch import load_file
from mip.runtime import digest,local,local_gpu_job
from mip.moss_author import require
from mip.moss_author_trajectory import select,validate_record
from moss_author_cache import pinned_vae
from moss_author_render import read,save,checked,adapter
from moss_author_train import get_cache


@torch.inference_mode()
def decode(job,run,states,dest):
    start=time.monotonic()
    torch.set_num_threads(4)
    data=read(job/'set.json')
    setup=read(states/'setup.json')
    banks,_=get_cache(job)
    source=dict(banks['train'])
    require(setup['cache']==digest(job/'cache/cache.json') and
            setup['schema']=='moss-teacher-trajectory-1' and
            setup['capture']==digest(ROOT/'tools/moss_author_teacher.py') and
            setup['steps']==[5,12,17,21,24,27,29] and setup['iterations']==30 and
            setup['adapter']==adapter(job,run,None)[0],'Changed parent')
    ids=setup['indices']
    select(data,source,ids,len(ids),0,False)
    vae_path,key=pinned_vae()
    recipe=dict(schema='moss-teacher-decode-1',source=digest(states/'setup.json'),
                method=digest(Path(__file__)),study=digest(job/'set.json'),weights=key,
                decoder=digest(Path(comfy.sd.__file__)),format=digest(Path(comfy.latent_formats.__file__)),
                torch=str(torch.__version__),ids=ids,adapter=setup['adapter'])
    dest.mkdir(exist_ok=True)
    file=dest/'setup.json'
    if file.exists():
        require(read(file)==recipe,'Different decoder')
    else:
        save(file,recipe)
    signature=digest(file)
    vae=None
    fmt=comfy.latent_formats.Flux2()
    for i in ids:
        if (job/'STOP').exists() or (dest/'STOP').exists():
            return
        row=data['pairs'][i]
        checked(row['target'],job)
        checked(row['scan'],job)
        checked(row['source'],ROOT/'input')
        proof=read(states/f'{i}.json')
        state=local(states,Path(f'{i}.safetensors'))
        require(proof['setup']==recipe['source'] and proof['state']==digest(state) and
                proof['index']==i and proof['source']==row['source']['sha256'],'Changed observation')
        out=dest/f'{i}.png'
        record=dest/f'{i}.json'
        meta=dict(index=i,setup=signature,state=proof['state'],source=proof['source'],crop=row['crop'])
        if record.exists():
            require(read(record)==dict(meta,raw=digest(out)),'Changed decoding')
            continue
        if vae is None:
            vae=comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(vae_path),safe_load=True))
            vae.throw_exception_if_invalid()
        values=load_file(str(state),device='cpu')
        validate_record(values,source[i]['pair'].shape[2:])
        result=vae.decode(fmt.process_out(values['clean'][-1:]))
        w,h=row['crop'][2:]
        require(result.shape==(1,h,w,3) and torch.isfinite(result).all() and result.std()>.01,
                'Invalid VAE response')
        rgb=np.uint8(np.clip(result[0].float().cpu().numpy()*255+.5,0,255))
        with out.open('xb') as f:
            Image.fromarray(rgb).save(f,format='PNG')
        save(record,dict(meta,raw=digest(out)))
        print(i,round(time.monotonic()-start,2),torch.cuda.max_memory_allocated()//2**20,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('job','run','states','out'):
        cli.add_argument(key,type=Path)
    args=cli.parse_args()
    base=local(ROOT/'Logs',args.job)
    with local_gpu_job(ROOT):
        decode(base,args.run,local(base,args.states),local(base,args.out))
