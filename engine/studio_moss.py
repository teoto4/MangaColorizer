"""One local MOSS-Image batch with optional SnapRef v4 references.

No HTTP, custom-node discovery, remote code or model downloads. The parent
checks the weights and holds the GPU lock, as with the Anima worker.
"""
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time
import types

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT/'engine'
RUNTIME = ENGINE/'studio_runtime'
sys.path[:0] = [str(ENGINE),str(RUNTIME/'comfy')]
from mip.runtime import local

os.environ.update(SNAPREF_MOSS_NO_DOWNLOAD='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                  HF_HUB_DISABLE_TELEMETRY='1',HF_HOME=str(RUNTIME/'cache'))


def adapter_module():
    cfg = json.loads((ROOT/'Config/atelier-moss.json').read_text('utf-8-sig'))
    code = local(RUNTIME,Path('snap/comfyui_nodes/snapref_moss'))
    # Only import the inference code at the checked revision. Skip web nodes.
    actual = {p.relative_to(code).as_posix() for p in code.rglob('*.py')}
    if actual!=set(cfg['sources']):
        raise ValueError('Unexpected SnapRef source files')
    for key,expected in cfg['sources'].items():
        text = local(code,Path(key)).read_text('utf-8')
        if hashlib.sha256(text.encode()).hexdigest()!=expected:
            raise ValueError('Changed SnapRef code: '+key)
    package = types.ModuleType('studio_moss_snapref4')
    package.__path__ = [str(code)]
    sys.modules[package.__name__] = package
    module = importlib.import_module(package.__name__+'.nodes')
    spec = cfg['adapter']
    path = local(RUNTIME/'comfy/models',Path(spec['path']))
    def resolve(name):
        if name!=path.name or path.name!='snapref_moss_v4.safetensors':
            raise ValueError('Unrecognized adapter')
        return str(path)
    module.adapter_path = resolve
    return module


def skip_negative(counter):
    """Layer 22 guidance in the negative branch, including batched CFG."""
    def skip(block,extra):
        cond = block['transformer_options'].get('cond_or_uncond',[])
        if cond and all(side==1 for side in cond):
            counter[1] += 1
            return {'img':block['img']}
        result = extra['original_block'](block)
        counter[0] += 1
        if 1 in cond:
            src = block['img'].chunk(len(cond))
            dest = result['img'].chunk(len(cond))
            for side,x,z in zip(cond,src,dest):
                if side==1:
                    z.copy_(x)
            counter[1] += 1
        return result
    return skip


def references(module, model, vae, job, folder):
    from PIL import Image
    pics = []
    for i,filename in enumerate(job['refs'],1):
        path = local(folder,Path(filename))
        with Image.open(path) as src:
            image = src.convert('RGB')
        image.thumbnail((1536,1536),Image.Resampling.LANCZOS)
        pics.append((i,module.Picture(image,None,1.,'ref'+str(i))))
    mode = dict(cs='Character & Style',char='Character',style='Style',mix='Mix')[job['reference_mode']]
    count = len(pics)-int(mode=='Mix')
    if not 1<=len(pics)<=3 or (mode=='Mix' and count<1) or (job['two_characters'] and count!=2):
        raise ValueError('Invalid reference count')
    roles = ','.join(['char']*count+['style']) if mode=='Mix' else None
    return module._apply(model,vae,'snapref_moss_v4.safetensors',pics,1.,job['fidelity'],'keep',
                         mode=mode,style_share=-1.,mix_roles=roles,multi_character=job['two_characters'],
                         character_strength=job.get('character_strength',1.),style_strength=job.get('style_strength',1.))


def reserve(jobs):
    # A two-person character + style run encodes both images twice. Comfy
    # can't account for the adapter's KV cache in its base-model estimate.
    # Keep the original pixels and offload more of the frozen transformer.
    branches = max(len(j['refs'])*(1+(j['reference_mode']=='cs')) for j in jobs)
    if branches>=4:
        return 6.8
    if branches==3 or any(j['two_characters'] for j in jobs):
        return 5.6
    return 1.35


def run(jobs, folder):
    from comfy.cli_args import args
    args.disable_pinned_memory = True
    args.disable_async_offload = True
    args.reserve_vram = reserve(jobs)
    from studio_anima import torch, comfy, np, Image
    import comfy.model_management as mm
    torch.set_num_threads(4)
    if not 1<=len(jobs)<=5 or any(j['engine']!='moss4' or j['backbone']!='moss' or
            j.get('adapters') or j.get('slg')!=22 for j in jobs):
        raise ValueError('Unexpected MOSS job')
    module = adapter_module() if any(j['refs'] for j in jobs) else None
    spec = json.loads((ROOT/'Config/moss-probe.json').read_text('utf-8-sig'))
    model_file,text_file = [str(local(ROOT/'models/moss-probe',Path(spec[k]['name'])))
                            for k in ('moss','mossclip')]
    def clear():
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()
    with torch.inference_mode():
        clip = comfy.sd.load_clip([text_file],clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
        cache = {}
        def encode(text):
            if text not in cache:
                cache[text] = clip.encode_from_tokens_scheduled(clip.tokenize(text))
            return cache[text]
        embeddings = [(encode(j['text']),encode(j['negative'])) for j in jobs]
        del clip,cache
        clear()
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(ROOT/'models/flux2-vae.safetensors'),safe_load=True))
        vae.throw_exception_if_invalid()
        base = comfy.sd.load_diffusion_model(model_file,model_options={'dtype':torch.bfloat16})
        last = patched = reader = None
        for job,(positive,negative) in zip(jobs,embeddings):
            if (folder/'stop.request').is_file():
                break
            path = local(folder,Path(job['output']))
            if path.exists():
                raise FileExistsError(path)
            tick = time.monotonic()
            art = job.get('art_adapter')
            key = (tuple(job['refs']),job['reference_mode'],job['two_characters'],job['fidelity'],
                   job.get('character_strength'),job.get('style_strength'),art)
            if key!=last:
                reader = patched = None
                source = base
                if art:
                    from mip import atelier_adapter
                    source,layers = atelier_adapter.attach(base,ROOT,art)
                if job['refs']:
                    clear()
                    patched = references(module,source,vae,job,folder)
                    reader = patched.wrappers[module.RT.WRAPPER_TYPE][module.RT.WRAPPER_KEY][0].__self__
                    clear()
                else:
                    patched = source.clone()
                last = key
            before = reader.stats['read'] if reader else 0
            counts = [0,0]
            patched.set_model_patch_replace(skip_negative(counts),'dit','single_block',22)
            seed = job['seed']
            torch.manual_seed(seed)
            focus = None
            options = {}
            if 'focus' in job:
                from mip import atelier_focus
                latent,mask,focus = atelier_focus.prepare(folder,job,vae,torch)
                options['noise_mask'] = mask
            else:
                latent = torch.zeros((1,128,job['height']//16,job['width']//16))
            noise = comfy.sample.prepare_noise(latent,seed)
            sampled = comfy.sample.sample(patched,noise,job['steps'],job['cfg'],'euler','simple',
                                          positive,negative,latent,denoise=job.get('focus',{}).get('denoise',1.),
                                          seed=seed,**options)
            reads = reader.stats['read']-before if reader else 0
            if min(counts)<job['steps']-1 or (job['refs'] and reads<job['steps']-1):
                raise ValueError('Reference or guidance not active')
            rgb = vae.decode(sampled)
            if rgb.ndim==5:
                rgb = rgb[:,0]
            out = np.uint8(np.clip(rgb[0].cpu().numpy()*255+.5,0,255))
            if np.std(out)<4 or out.shape!=(latent.shape[-2]*16,latent.shape[-1]*16,3):
                raise ValueError('Unexpected MOSS image')
            if focus is not None:
                out,report = atelier_focus.finish(focus,out)
            if out.shape!=(job['height'],job['width'],3):
                raise ValueError('Unexpected final illustration size')
            with path.open('xb') as f:
                Image.fromarray(out).save(f,'PNG')
            info = dict(read_count=reads,slg=counts,reserve_gib=args.reserve_vram,
                        peak_torch_mib=torch.cuda.max_memory_allocated()//2**20,
                        seconds=round(time.monotonic()-tick,2),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            if focus is not None:
                info['focus']=dict(report,parent=job['focus']['sha256'])
            if art:
                info['illustration'] = dict(art,layers=layers)
            path.with_suffix('.moss.json').write_text(json.dumps(info),encoding='utf-8')
            print('Saved',path.name,info,flush=True)
            del sampled,rgb
        if module is not None:
            module.RT.STORE.clear()
            module.AD.release_all()
        clear()


if __name__=='__main__':
    source = local(ROOT/'Logs/atelier',Path(sys.argv[1]).resolve())
    run(json.loads(source.read_text('utf-8-sig')),source.parent)
