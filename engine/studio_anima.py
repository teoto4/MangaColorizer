"""One-shot private Comfy backend for Studio. No HTTP, network models or custom-node discovery."""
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
    return SnapRef().apply(model, clip, vae, references[0], adapter, 'cs', False, 1.,
                           weight_2=job.get('weight_2',.55), weight_3=.4,
                           strength=job.get('strength',0.), **extra)[0]


@torch.inference_mode()
def run(jobs):
    torch.set_num_threads(3)
    model = comfy.sd.load_diffusion_model(str(MODELS / 'diffusion_models/anima-base-v1.0.safetensors'))
    clip = comfy.sd.load_clip([str(MODELS / 'text_encoders/qwen_3_06b_base.safetensors')])
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(MODELS / 'vae/qwen_image_vae.safetensors')))
    vae.throw_exception_if_invalid()
    def encode(text):
        return clip.encode_from_tokens_scheduled(clip.tokenize(text))
    for job in jobs:
        path=Path(job['output'])
        if path.exists():
            raise FileExistsError(path)
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        torch.manual_seed(job['seed'])
        print('Rendering',path,flush=True)
        patched=condition(model,clip,vae,job)
        pos,neg=encode(job['text']),encode(job['negative'])
        if job.get('init'):
            latent=vae.encode(pixels(job['init']))
        else:
            latent=comfy.sample.fix_empty_latent_channels(
                patched,torch.zeros((1,4,job['height']//8,job['width']//8)))
        noise=comfy.sample.prepare_noise(latent,job['seed'])
        mask=pixels(job['mask'])[...,0] if job.get('mask') else None
        result=comfy.sample.sample(patched,noise,job['steps'],job['cfg'],job['sampler'],'simple',pos,neg,
                                   latent,denoise=job.get('denoise',1.),noise_mask=mask,seed=job['seed'])
        image=vae.decode(result)
        if image.ndim==5:
            image=image[:,0]
        rgb=np.uint8(np.clip(image[0].cpu().numpy()*255+.5,0,255))
        if tuple(rgb.shape)!=(job['height'],job['width'],3) or np.std(rgb)<2:
            raise RuntimeError(f'Bad image: {rgb.shape}')
        Image.fromarray(rgb).save(path)
        print(json.dumps({'peak_torch_mib':torch.cuda.max_memory_allocated()//2**20,
                         'sampling_seconds':round(time.perf_counter()-start,2)}),flush=True)
        del patched,result,latent,noise,image


if __name__=='__main__':
    run(json.loads(Path(sys.argv[1]).read_text('utf-8-sig')))
