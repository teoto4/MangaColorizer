"""One-shot pose adapter for the private Anima worker. No custom nodes."""
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT/'engine/studio_runtime/comfy/models'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def apply(model, vae, pixels, job):
    import comfy.lora
    import comfy.lora_convert
    import comfy.utils
    info = job['body']
    spec = json.loads((ROOT/'Config/atelier-pose.json').read_text('utf-8-sig'))['adapter']
    target = Path(job['output']).resolve().parent/'body.png'
    weights = (MODELS/spec['path']).resolve()
    if (not target.resolve().is_relative_to((ROOT/'Logs/atelier').resolve())
            or not weights.is_relative_to((MODELS/'loras').resolve())
            or weights.suffix!='.safetensors' or digest(weights)!=spec['sha256']
            or digest(target)!=info['sha256'] or info['model']!=spec['sha256']):
        raise ValueError('Changed pose inputs')
    state = comfy.utils.load_torch_file(str(weights),safe_load=True)
    embed = 'diffusion_model.control_embedder.proj'
    projection = state.pop(embed+'.weight')
    offset = state.pop(embed+'.bias')
    families = {k.removesuffix('.lora_A.weight') for k in state if k.endswith('.lora_A.weight')}
    if (projection.shape!=(2048,64) or offset.shape!=(2048,) or len(state)!=1016 or len(families)!=508
            or not all(state[k+'.lora_A.weight'].shape[0]==16 and state[k+'.lora_B.weight'].shape[1]==16
                       for k in families)):
        raise ValueError('Incompatible pose model')
    known = comfy.lora.model_lora_keys_unet(model.model,{})
    patches = comfy.lora.load_lora(comfy.lora_convert.convert_lora(state),known)
    clone = model.clone()
    strength = float(info['strength'])
    if not .4<=strength<=1.5:
        raise ValueError('Pose weight out of range')
    applied = clone.add_patches(patches,strength)
    if len(applied)!=508:
        raise ValueError('Incomplete pose adapter')
    latent = vae.encode(pixels(target)).cpu().float()
    if latent.ndim==4:
        latent = latent.unsqueeze(2)
    b,c,t,h,w = latent.shape
    if (b,c,t,h*8,w*8)!=(1,16,1,job['height'],job['width']):
        raise ValueError('Pose and image must be aligned')
    cells = latent.reshape(b,c,t,h//2,2,w//2,2).permute(0,2,3,5,1,4,6).reshape(1,t,h//2,w//2,64)
    positions = F.linear(cells,projection.float(),offset.float())*strength
    if not torch.isfinite(positions).all():
        raise ValueError('Non-finite pose vectors')
    stats = dict(layers=len(applied),shape=list(positions.shape),norm=round(positions.norm(dim=-1).mean().item(),4),
                 calls=0,projections=0,adapter=spec['sha256'],pose=info['sha256'])
    dit = clone.get_model_object('diffusion_model')
    def during(executor,*args,**kwargs):
        stats['calls'] += 1
        def add(module,inputs,sequence):
            # A reference may be encoded inside the wrapper. Only change the
            # target tensor. Count all additions to catch shape/ordering drift.
            if sequence.shape[1:]!=positions.shape[1:]:
                return sequence
            stats['projections'] += 1
            return sequence+positions.to(sequence)
        handle = dit.x_embedder.register_forward_hook(add)
        try:
            return executor(*args,**kwargs)
        finally:
            handle.remove()
    clone.add_wrapper_with_key('diffusion_model','studio.pose.preview2',during)
    return clone,stats


def receipt(path,steps,stats):
    if stats['calls']!=stats['projections'] or stats['calls']<steps-1:
        raise ValueError('Pose adapter did not run on the expected sequence')
    with path.with_suffix('.body.json').open('x',encoding='utf-8') as f:
        json.dump(dict(stats,sha256=digest(path)),f,indent=2)
