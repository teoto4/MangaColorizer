"""Render a local CharRef control or a validated residual trained on this book."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import digest,fingerprint,local,local_gpu_job
from mip import atelier_charref as cr
from mip.atelier_charref import require
from atelier_train_moss import read,write


def requests(recipe):
    jobs = recipe['jobs']
    require(1<=len(jobs)<=5 and len({cr.label(j['id']) for j in jobs})==len(jobs))
    require(recipe['holdout'] and all(isinstance(s,str) and len(s)==64 for s in recipe['holdout']))
    for job in jobs:
        cr.canvas(job['size'])
        require(type(job['seed']) is int and 0<=job['seed']<2**32 and
                isinstance(job['text'],str) and 0<len(job['text'].strip())<=2500 and
                job['ref'] in recipe['references'])
    return jobs


def render(folder,plan,files,pics):
    from studio_anima import torch,comfy,np,Image
    from studio_moss import skip_negative
    from mip import moss_resident
    from comfy.cli_args import args
    args.disable_pinned_memory = args.disable_async_offload = True
    args.reserve_vram = 1.35
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    jobs = plan['recipe']['jobs']
    start = time.monotonic()
    report = dict(plan=fingerprint(plan),frames=[],complete=False)
    with torch.inference_mode():
        clip = comfy.sd.load_clip([str(files['encoder'])],clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
        inputs = {k:cr.tensor(x) for k,x in pics.items()}
        neg = {k:cr.encode(clip,'',x) for k,x in inputs.items()}
        pos = [cr.encode(clip,cr.PREFIX+j['text'],inputs[j['ref']]) for j in jobs]
        del clip
        cr.release()
        print('Encoded',list(inputs),[list(x[0][0].shape) for x in pos],flush=True)
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(files['vae']),safe_load=True))
        vae.throw_exception_if_invalid()
        refs = {k:vae.encode(x).cpu() for k,x in inputs.items()}
        cr.release()
        print('Resident load',torch.cuda.mem_get_info()[0]//2**20,flush=True)
        model = cr.load_parent(files)
        dit = model.model.diffusion_model
        if plan.get('child'):
            from mip.atelier_books import apply
            apply(dit,ROOT,plan['child'])
        print('Ready',torch.cuda.max_memory_allocated()//2**20,flush=True)
        for job,plus in zip(jobs,pos):
            if (folder/'stop.request').exists():
                break
            tick = time.monotonic()
            key = job['ref']
            def branch(stream):
                return [[emb,dict(info,reference_latents=[refs[key]],reference_latents_method=cr.METHOD)]
                        for emb,info in stream]
            counts = [0,0]
            model.set_model_patch_replace(skip_negative(counts),'dit','single_block',22)
            w,h = job['size']
            latent = torch.zeros((1,128,h//16,w//16))
            torch.manual_seed(job['seed'])
            noise = comfy.sample.prepare_noise(latent,job['seed'])
            with moss_resident.shared_reference(dit,torch,enabled=True) as calls:
                sampled = comfy.sample.sample(model,noise,50,3.,'euler','sgm_uniform',
                    branch(plus),branch(neg[key]),latent,seed=job['seed'])
            require(min(counts)>=49 and calls['shapes'],'Reference or SLG inactive')
            rgb = vae.decode(sampled)
            if rgb.ndim==5:
                rgb = rgb[:,0]
            require(torch.isfinite(rgb).all())
            arr = np.uint8(np.clip(rgb[0].cpu().numpy()*255+.5,0,255))
            require(arr.shape==(h,w,3) and np.std(arr)>=4)
            dest = folder/('out-'+job['id']+'.png')
            with dest.open('xb') as f:
                Image.fromarray(arr).save(f,'PNG')
            frame = dict(id=job['id'],file=dest.name,sha256=digest(dest),slg=counts,reference=calls,
                         seconds=round(time.monotonic()-tick,2),peak_torch_mib=torch.cuda.max_memory_allocated()//2**20)
            report['frames'].append(frame)
            print(frame,flush=True)
            report.update(complete=len(report['frames'])==len(jobs),seconds=round(time.monotonic()-start,2))
            write(folder/'result.json',report)
            del sampled,rgb
    require(report['complete'],'Stopped after the last saved frame')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recipe',type=Path)
    parser.add_argument('label')
    args = parser.parse_args()
    recipe = read(local(ROOT/'Logs',args.recipe.resolve()))
    jobs = requests(recipe)
    folder = local(ROOT/'Logs/atelier',Path('book-'+cr.label(args.label)))
    require(not folder.exists(),'Use a new label')
    refs = {j['ref'] for j in jobs}
    from mip.atelier_books import library
    pics = {key:cr.picture(library(ROOT,recipe),recipe['book'],recipe['references'][key],recipe['holdout']) for key in refs}
    plan = dict(recipe=recipe,worker=digest(Path(__file__)),common=digest(Path(cr.__file__)),
                weights=cr.WEIGHTS,steps=50,cfg=3,sampler='euler',scheduler='sgm_uniform',slg=22,
                prompt_prefix=cr.PREFIX,reference_method=cr.METHOD,revision=cr.REVISION)
    if 'child' in recipe:
        from mip.atelier_books import validate_child
        plan['child'] = validate_child(ROOT,recipe)
    with local_gpu_job(ROOT):
        files = cr.paths(ROOT)
        folder.mkdir(exist_ok=False)
        write(folder/'plan.json',plan)
        render(folder,plan,files,pics)


if __name__=='__main__':
    main()
