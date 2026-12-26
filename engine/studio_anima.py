"""One-shot private Comfy backend for Studio. No HTTP, network models or custom-node discovery."""
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys
import time

RUNTIME = Path(__file__).resolve().parent / 'studio_runtime'
MODELS = RUNTIME / 'comfy/models'
sys.path[:0] = [str(RUNTIME / 'comfy'), str(RUNTIME)]
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                  HF_HOME=str(RUNTIME / 'cache'))
import torch
from PIL import Image
import numpy as np
import comfy.sd
import comfy.sample
import comfy.utils


def pixels(path):
    with Image.open(path) as im:
        return torch.from_numpy(np.array(im.convert('RGB'), dtype='float32') / 255.)[None]


def apply_adapters(model, adapters):
    """Apply one job's vetted Anima style and/or character weights to a fresh clone."""
    records = []
    for spec in adapters:
        path = (MODELS / 'loras' / spec['file']).resolve()
        if not path.is_relative_to((MODELS / 'loras').resolve()) or path.suffix != '.safetensors':
            raise ValueError('Invalid Studio adapter path')
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != spec['sha256']:
            raise ValueError('Studio adapter changed')
        strength = float(spec['strength'])
        if not 0 < strength <= 1.5:
            raise ValueError('Invalid adapter strength')
        state = comfy.utils.load_torch_file(str(path), safe_load=True)
        keys = comfy.lora.model_lora_keys_unet(model.model, {})
        patches = comfy.lora.load_lora(comfy.lora_convert.convert_lora(state), keys)
        clone = model.clone()
        applied = clone.add_patches(patches, strength)
        # Native Comfy exports use dotted module paths. Collapsing them to
        # "diffusion_model" reports one layer even when all 448 are present.
        dotted = [k for k in state if k.startswith('diffusion_model.')]
        if dotted:
            suffixes = ('.alpha','.lora_A.weight','.lora_B.weight')
            groups = {k.removesuffix('.lora_A.weight') for k in dotted if k.endswith('.lora_A.weight')}
            if not groups or set(state) != {key+s for key in groups for s in suffixes}:
                raise ValueError('Incomplete native Studio adapter')
            expected = len(groups)
        else:
            expected = len({key.split('.')[0] for key in state})
        if not applied or len(applied) != expected:
            raise ValueError(f'Adapter mismatch: {len(applied)}/{expected} layers')
        records.append(dict(spec, layers=len(applied), tensors=len(state)))
        model = clone
    return model, records


def condition(model, clip, vae, job):
    references = [pixels(name) for name in job['refs']]
    if job['engine']=='anima':
        return model
    if job['engine']=='ref2':
        from ref import AnimaRefAdapter
        return AnimaRefAdapter().apply(model, vae, references[0], 'anima_ref_adapter_v2_r64.safetensors',
                                       4.5, 'apg', clip=clip)[0]
    from snap.comfyui_nodes.snapref import SnapRef
    adapter={'snap2':'snapref_v2a.safetensors','snap3':'snapref_v3.safetensors'}[job['engine']]
    extra={'image_'+str(i): ref for i,ref in enumerate(references[1:],2)}
    mode = job.get('reference_mode', 'cs')
    duo = job.get('two_characters', False)
    if mode=='mix':
        from snap.comfyui_nodes.snapref import SnapRefMixSockets
        if job['engine']!='snap3' or len(references) not in (2,3) or (duo and len(references)!=3):
            raise ValueError('Mix requires character references followed by a style image')
        return SnapRefMixSockets().apply(
            model,clip,vae,adapter,'Character',job.get('character_strength',1.),
            job.get('style_strength',1.),job.get('fidelity',1.),character=references[0],
            character_2=references[1] if len(references)==3 else None,
            style=references[-1],two_characters=duo)[0]
    if mode not in ('cs', 'char', 'style') or (duo and (len(references) != 2 or mode == 'style')):
        raise ValueError('Invalid reference layout')
    return SnapRef().apply(model, clip, vae, references[0], adapter, mode, False, 1.,
                           weight_2=job.get('weight_2',.55), weight_3=job.get('weight_3',.4),
                           strength=job.get('strength',0.), fidelity=job.get('fidelity', 1.),
                           ref_end=job.get('ref_end', 1.), two_characters=duo, **extra)[0]


def reset_references():
    """Never reuse keys from another frame's base, adapter or pose patches.

    SnapRef caches by diffusion object and reference. Comfy clones can share
    that object while their effective weights differ. Call between jobs,
    never during a diffusion step.
    """
    module = sys.modules.get('snap.comfyui_nodes.snapref')
    if module is not None:
        module._drop_reference_caches()


@torch.inference_mode()
def run(jobs):
    torch.set_num_threads(3)
    bases = {j.get('backbone', 'base') for j in jobs}
    if len(bases) != 1:
        raise ValueError('Use one Anima backbone per worker')
    filename = {'base':'anima-base-v1.0.safetensors', 'aesthetic':'anima-aesthetic-v1.1.safetensors'}[bases.pop()]
    model = comfy.sd.load_diffusion_model(str(MODELS / 'diffusion_models' / filename))
    clip = comfy.sd.load_clip([str(MODELS / 'text_encoders/qwen_3_06b_base.safetensors')])
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(MODELS / 'vae/qwen_image_vae.safetensors')))
    vae.throw_exception_if_invalid()
    def encode(text):
        return clip.encode_from_tokens_scheduled(clip.tokenize(text))
    for job in jobs:
        if job.get('stop_file') and Path(job['stop_file']).is_file():
            print('Stopped between illustrations',flush=True)
            break
        path=Path(job['output'])
        if path.exists():
            raise FileExistsError(path)
        reset_references()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        torch.manual_seed(job['seed'])
        print('Rendering',path,flush=True)
        weighted, records = apply_adapters(model, job.get('adapters', []))
        print('Adapters', records, flush=True)
        if job['engine']=='role31':
            sys.path.insert(0,str(Path(__file__).resolve().parent))
            import studio_role
            patched,role_stats = studio_role.apply(weighted,vae,pixels,job)
        else:
            patched=condition(weighted,clip,vae,job)
        if job.get('body'):
            sys.path.insert(0,str(Path(__file__).resolve().parent))
            import studio_pose
            patched, body_stats = studio_pose.apply(patched,vae,pixels,job)
        pos,neg=encode(job['text']),encode(job['negative'])
        if job.get('init'):
            latent=vae.encode(pixels(job['init']))
        else:
            latent=comfy.sample.fix_empty_latent_channels(
                patched,torch.zeros((1,4,job['height']//8,job['width']//8)))
        noise=comfy.sample.prepare_noise(latent,job['seed'])
        mask=pixels(job['mask'])[...,0] if job.get('mask') else None
        scope = nullcontext()
        if job.get('sides'):
            sys.path.insert(0,str(Path(__file__).resolve().parent))
            from mip import atelier_space
            from snap.comfyui_nodes import snapref
            scope = atelier_space.route(snapref,job)
        with scope as spatial:
            result=comfy.sample.sample(patched,noise,job['steps'],job['cfg'],job['sampler'],'simple',pos,neg,
                                       latent,denoise=job.get('denoise',1.),noise_mask=mask,seed=job['seed'])
        image=vae.decode(result)
        if image.ndim==5:
            image=image[:,0]
        rgb=np.uint8(np.clip(image[0].cpu().numpy()*255+.5,0,255))
        if tuple(rgb.shape)!=(job['height'],job['width'],3) or np.std(rgb)<2:
            raise RuntimeError(f'Bad image: {rgb.shape}')
        Image.fromarray(rgb).save(path)
        if spatial is not None:
            atelier_space.receipt(path,job,spatial)
        if job['engine']=='role31':
            studio_role.receipt(path,job,role_stats)
        if job.get('body'):
            studio_pose.receipt(path,job['steps'],body_stats)
        print(json.dumps({'peak_torch_mib':torch.cuda.max_memory_allocated()//2**20,
                         'sampling_seconds':round(time.perf_counter()-start,2)}),flush=True)
        if records:
            receipt = dict(adapters=records, seed=job["seed"], sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            path.with_suffix('.adapters.json').write_text(json.dumps(receipt, indent=2), encoding='utf8')
        del weighted,patched,result,latent,noise,image


if __name__=='__main__':
    run(json.loads(Path(sys.argv[1]).read_text('utf-8-sig')))
