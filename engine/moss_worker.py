"""MOSS inference in the Studio environment. The launching process owns the GPU lock."""
import gc
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import moss_resident
from mip.runtime import digest,local


def shape(width, height):
    scale = min(1152/max(width,height), (965000/(width*height))**.5)
    w,h = [round(scale*n/16)*16 for n in (width,height)]
    if min(w,h)<320 or max(w,h)>1152 or abs(width/height-w/h)>.035:
        raise ValueError('MOSS допускает только обычные пропорции страницы')
    return w,h


def generate(opts,weights, *, single=False,resident=False,second=False):
    from studio_anima import torch,comfy,np,Image
    from PIL import ImageOps
    import comfy.model_management as mm
    import comfy.lora
    import comfy.lora_convert

    def clear():
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()

    start = time.perf_counter()
    torch.set_num_threads(4)
    if second:
        from mip import moss_second
        if not resident or not single or len(opts.pages)!=1:
            raise ValueError('Independent second pass requires one page')
        adapter,signature = moss_second.weights(ROOT)
        weights = dict(weights,mosslora=str(adapter))
        (positive,negative),text_info,encoder = moss_second.conditioning(comfy,weights,opts.output,torch)
        steps = moss_second.STEPS
    else:
        from mip.moss_prompts import conditioning
        (positive,negative), text_info = conditioning(ROOT,weights,torch,comfy)
        steps = 30
    print('MOSS text conditioning:',text_info['mode'],flush=True)
    clear()
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(ROOT/'models/flux2-vae.safetensors'),safe_load=True))
    vae.throw_exception_if_invalid()
    records = []
    for path in opts.pages:
        with Image.open(path) as im:
            pic = ImageOps.exif_transpose(im).convert('L').convert('RGB')
        page = pic.resize(shape(pic.width,pic.height),Image.Resampling.LANCZOS)
        arr = torch.from_numpy(np.array(page,dtype='float32')/255.)[None]
        records.append(('raw' if single else path.stem,vae.encode(arr).cpu(),digest(path)))
    clear()
    loaded = None
    if resident and single:
        loaded = moss_resident.load(weights,len(records),second=second)
    if second and loaded is None:
        raise RuntimeError('Insufficient memory for second pass')
    if loaded is None:
        base = comfy.sd.load_diffusion_model(weights['moss'],model_options={'dtype':torch.bfloat16})
        lora = comfy.utils.load_torch_file(weights['mosslora'],safe_load=True)
        keys = comfy.lora.model_lora_keys_unet(base.model,{})
        patches = comfy.lora.load_lora(comfy.lora_convert.convert_lora(lora),keys)
        model = base.clone()
        applied = model.add_patches(patches,1.)
        if len(applied)!=252 or len(lora)!=756:
            raise ValueError('Incomplete MangaColorist adapter')
        run_mode = dict(mode='comfy',layers=len(applied))
        del base
    else:
        model,run_mode = loaded
    del loaded
    print('MOSS weights:',run_mode,flush=True)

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
    reference_shapes = []
    for name,ref,sha in records:
        now = time.perf_counter()
        counts[:] = [0,0]
        def add(branch):
            if second:
                return [[a,dict(info,reference_latents=[ref],reference_latents_method='ref_kv')]
                        for a,info in branch]
            return [[a,dict(info,reference_latents=[ref])] for a,info in branch]
        latent = torch.zeros_like(ref)
        torch.manual_seed(7)
        noise = comfy.sample.prepare_noise(latent,7)
        reuse = run_mode['mode']==moss_resident.VERSION
        with moss_resident.shared_reference(model.model.diffusion_model,torch,enabled=reuse) as tokens:
            out = comfy.sample.sample(model,noise,steps,3.,'er_sde','simple',
                                      add(positive),add(negative),latent,denoise=1.,seed=7)
        reference_shapes.extend(tokens['shapes'])
        if tokens['calls']:
            run_mode.update(reference_calls=tokens['calls'],reference_hits=tokens['hits'],
                            reference_mib=tokens['bytes_saved']//2**20)
        if counts[1]<steps-2:
            raise RuntimeError('Negative branch skip unsupported by this runtime')
        results.append((name,out.cpu(),sha,round(time.perf_counter()-now,3)))
    if second and not reference_shapes:
        raise RuntimeError('Missing reference tokens')
    del model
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
        report = dict(sha256=digest(output),source=sha,seed=7,steps=steps,cfg=3,sampler='er_sde',
                      manifest=digest(ROOT/'Config/moss-probe.json'),layers=run_mode['layers'],text=text_info,
                      memory=run_mode,
                      peak_torch_mib=torch.cuda.max_memory_allocated()//2**20,sample_seconds=seconds,
                      elapsed=round(time.perf_counter()-start,3))
        if second:
            report.update(second=signature,adapter=moss_second.ADAPTER,calls=counts,encoder=encoder,
                          reference_shapes=reference_shapes)
        (opts.output/(name+'.json')).write_text(json.dumps(report,indent=2),encoding='utf8')
        print(output,report,flush=True)


def main():
    """Only accept the prepared input in a new job folder under Logs."""
    from types import SimpleNamespace
    folder = local(ROOT/'Logs',Path(sys.argv[1]).resolve())
    specs = json.loads((ROOT/'Config/moss-probe.json').read_text('utf-8-sig'))
    files = {k:str(local(ROOT/'models/moss-probe', Path(v['name']))) for k,v in specs.items()}
    for key in ('raw.png','raw.json'):
        if (folder/key).exists():
            raise FileExistsError(key)
    from studio_anima import torch
    if sys.argv[2:] not in ([],['--resident'],['--resident','--second']):
        raise ValueError('Unknown MOSS option')
    streaming = '--resident' in sys.argv[2:]
    second = '--second' in sys.argv[2:]
    with torch.inference_mode():
        try:
            generate(SimpleNamespace(output=folder, pages=[local(folder,Path('scan.png'))]),files,
                     single=True,resident=streaming,second=second)
        except torch.cuda.OutOfMemoryError:
            if not streaming:
                raise
            # Only the parent may retry in a fresh process with managed offload.
            raise SystemExit(75)


if __name__=='__main__':
    main()
