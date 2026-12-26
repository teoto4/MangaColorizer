"""Independent, local MOSS colour probe. Requires the Studio Python and Comfy installation."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip.runtime import digest,local,local_gpu_job


def parse():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output',type=Path,help='New directory under the project Logs folder')
    cli.add_argument('pages',type=Path,nargs='+')
    opts = cli.parse_args()
    names = {p.stem.casefold() for p in opts.pages}
    if len(names)!=len(opts.pages) or not all(p.is_file() for p in opts.pages):
        cli.error('Choose existing pages with distinct file stems')
    opts.output = local(ROOT/'Logs',opts.output.resolve().relative_to((ROOT/'Logs').resolve()))
    return opts


def files():
    specs = json.loads((ROOT/'Config/moss-probe.json').read_text('utf-8-sig'))
    result = {}
    for key,spec in specs.items():
        path = local(ROOT/'models/moss-probe',Path(spec['name']))
        if path.stat().st_size!=spec['bytes'] or digest(path)!=spec['sha256']:
            raise ValueError(f'Check {path.name} with Restore-Context.ps1 -VerifyOnly -MossProbe')
        result[key] = str(path)
    return result


def generate(opts,weights):
    from studio_anima import torch,comfy,np,Image
    from PIL import ImageOps
    import comfy.model_management as mm
    import comfy.lora
    import comfy.lora_convert

    def clear():
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()

    def encode(text):
        prompt = '<|im_start|>user\n'+text+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nSure,'
        return head.encode_from_tokens_scheduled(head.tokenize(prompt))

    start = time.perf_counter()
    torch.set_num_threads(4)
    head = comfy.sd.load_clip([weights['mossclip']],clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
    positive,negative = encode('comic'),encode('')
    del head
    clear()
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(ROOT/'models/flux2-vae.safetensors'),safe_load=True))
    vae.throw_exception_if_invalid()
    records = []
    for path in opts.pages:
        with Image.open(path) as im:
            pic = ImageOps.exif_transpose(im).convert('L').convert('RGB')
        w = round(1152*pic.width/pic.height/16)*16
        if not 320<=w<=1152:
            raise ValueError('This probe supports ordinary portrait pages only')
        page = pic.resize((w,1152),Image.Resampling.LANCZOS)
        arr = torch.from_numpy(np.array(page,dtype='float32')/255.)[None]
        records.append((path.stem,vae.encode(arr).cpu(),digest(path)))
    clear()
    base = comfy.sd.load_diffusion_model(weights['moss'],model_options={'dtype':torch.bfloat16})
    lora = comfy.utils.load_torch_file(weights['mosslora'],safe_load=True)
    keys = comfy.lora.model_lora_keys_unet(base.model,{})
    patches = comfy.lora.load_lora(comfy.lora_convert.convert_lora(lora),keys)
    model = base.clone()
    applied = model.add_patches(patches,1.)
    if len(applied)!=252 or len(lora)!=756:
        raise ValueError('Incomplete MangaColorist adapter')

    counts = [0,0]
    def skip(block,extra):
        # Conditional branch remains intact. Skip layer 22 in negative batches.
        cond = block['transformer_options'].get('cond_or_uncond',[])
        if cond and all(x==1 for x in cond):
            counts[1] += 1
            return {'img':block['img']}
        result = extra['original_block'](block)
        counts[0] += 1
        if 1 in cond:
            for tag,x,z in zip(cond,block['img'].chunk(len(cond)),result['img'].chunk(len(cond))):
                if tag==1:
                    z.copy_(x)
            counts[1] += 1
        return result

    model.set_model_patch_replace(skip,'dit','single_block',22)
    results = []
    for name,ref,sha in records:
        now = time.perf_counter()
        counts[:] = [0,0]
        def add(branch):
            return [[a,dict(info,reference_latents=[ref])] for a,info in branch]
        latent = torch.zeros_like(ref)
        torch.manual_seed(7)
        noise = comfy.sample.prepare_noise(latent,7)
        out = comfy.sample.sample(model,noise,30,3.,'er_sde','simple',
                                  add(positive),add(negative),latent,denoise=1.,seed=7)
        if counts[1]<28:
            raise RuntimeError('Negative branch skip unsupported by this runtime')
        results.append((name,out.cpu(),sha,round(time.perf_counter()-now,3)))
    del model,base
    clear()
    for name,samples,sha,seconds in results:
        decoded = vae.decode(samples)
        if decoded.ndim==5:
            decoded = decoded[:,0]
        rgb = np.uint8(np.clip(decoded[0].cpu().numpy()*255+.5,0,255))
        if np.std(rgb)<5:
            raise RuntimeError('Blank result')
        output = opts.output/(name+'.png')
        Image.fromarray(rgb).save(output)
        report = dict(sha256=digest(output),source=sha,seed=7,steps=30,cfg=3,sampler='er_sde',
                      manifest=digest(ROOT/'Config/moss-probe.json'),layers=len(applied),
                      peak_torch_mib=torch.cuda.max_memory_allocated()//2**20,sample_seconds=seconds,
                      elapsed=round(time.perf_counter()-start,3))
        (opts.output/(name+'.json')).write_text(json.dumps(report,indent=2),encoding='utf8')
        print(output,report,flush=True)


if __name__=='__main__':
    args = parse()
    with local_gpu_job(ROOT):
        from studio_anima import torch
        resources = files()
        args.output.mkdir(parents=True)
        with torch.inference_mode():
            generate(args,resources)
