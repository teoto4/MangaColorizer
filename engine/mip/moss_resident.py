"""One-shot resident loading for the pinned BF16 MOSS / MangaColorist pair.

A dedicated worker owns this instance. Never use an in-place fold on a cached,
shared or offloaded model. No persistent weights are modified.
"""
from contextlib import contextmanager
from pathlib import Path

from .runtime import digest

VERSION = 'moss-resident-1'
BASE = 'cacd158728a1fb9e57c408a922b54752ec71fceb566b3821269927964e62b41f'
ADAPTER = '610cf383d4d35a71200dae848e0a6ebfa554f7405ead59bc72cac8cc41c12082'
MIN_FREE = 14 * 1024**3


@contextmanager
def shared_reference(dit,torch,*,enabled):
    """Reuse the read-only reference K/V for identical branches of one sample.

    This context belongs to a private inference worker. No reference or token
    survives sampling. Never cache calls with extra options or several inputs.
    """
    info = dict(calls=0,hits=0,bytes_saved=0,shapes=[])
    if not enabled:
        yield info
        return
    original = dit.preprocess_refs
    previous = vars(dit).get('preprocess_refs')
    saved = result = None

    def compute(latents,*args,**kwargs):
        nonlocal saved,result
        info['calls'] += 1
        eligible = (not args and not kwargs and torch.is_inference_mode_enabled()
                    and type(latents) in (tuple,list) and len(latents)==1)
        if eligible and saved is not None:
            v = latents[0]
            if (v.device==saved.device and v.dtype==saved.dtype and v.shape==saved.shape
                    and torch.equal(v,saved)):
                info['hits'] += 1
                info['bytes_saved'] += result.numel()*result.element_size()
                info['shapes'].append(list(result.shape))
                return result
        data = original(latents,*args,**kwargs)
        info['shapes'].append(list(data.shape))
        if eligible and saved is None:
            saved = latents[0].detach().clone()
            result = data
        elif not eligible:
            saved = result = None
        return data

    dit.preprocess_refs = compute
    try:
        yield info
    finally:
        if previous is None:
            del dit.preprocess_refs
        else:
            dit.preprocess_refs = previous
        saved = result = None

def eligible(weights, free, samples, *, second=False):
    adapter = 'moss_colorize_v5.safetensors' if second else 'MOSS_MangaColorist_v1.safetensors'
    return (samples==1 and free>=MIN_FREE and
            Path(weights['moss']).name=='moss_image_base_bf16.safetensors' and
            Path(weights['mosslora']).name==adapter)


def targets(applied,patches):
    # Q, K, V may be separate slices in the adapter but a single weight in the model.
    keys = {k if isinstance(k,str) else k[0] for k in applied}
    if (len(applied)!=252 or len(keys)!=168 or keys!=set(patches)
            or sum(len(items) for items in patches.values())!=252):
        raise ValueError('Unexpected MangaColorist patch graph')
    return sorted(keys)


def _load(path,device):
    import comfy.model_detection as detect
    import comfy.model_management as mm
    import comfy.model_patcher as patcher
    import safetensors
    import torch

    dtypes = {'BF16':torch.bfloat16,'F32':torch.float32}
    with safetensors.safe_open(str(path),framework='pt',device='cpu',backend='pread') as src:
        shapes = {}
        for key in src.keys():
            part = src.get_slice(key)
            shapes[key] = torch.empty(tuple(part.get_shape()),dtype=dtypes[part.get_dtype()],device='meta')
        profile = detect.model_config_from_unet(shapes,'',metadata=src.metadata())
        if type(profile).__name__!='MOSSImage' or profile.quant_config is not None:
            raise ValueError('Unsupported MOSS checkpoint')
        manual = mm.unet_manual_cast(torch.bfloat16,device,profile.supported_inference_dtypes)
        profile.set_inference_dtype(torch.bfloat16,manual,device=device)
        body = profile.get_model(shapes,'',device=device)
        handles = body.diffusion_model.state_dict()
        if len(handles)!=378 or set(shapes)!=set(handles)|{'rope.bands'}:
            raise ValueError('Unexpected MOSS layout')
        total = 0
        for key in src.offset_keys():
            if key=='rope.bands':  # omitted by the MOSSImage reference loader
                continue
            dst = handles[key]
            if dst.shape!=shapes[key].shape or dst.dtype!=shapes[key].dtype or dst.device.type!='cuda':
                raise ValueError('Unsupported tensor '+key)
            src_tensor = src.get_tensor(key)
            dst.copy_(src_tensor)
            total += src_tensor.numel()*src_tensor.element_size()
            del src_tensor
    if total!=10164617216:
        raise ValueError('Incomplete BF16 model')
    return patcher.ModelPatcher(body,load_device=device,offload_device=device)


def _fold(model,applied):
    import comfy.model_patcher as patcher
    import comfy.model_management as mm

    keys = targets(applied,model.patches)
    if model.backup or model.is_dynamic() or model.load_device!=model.offload_device:
        raise ValueError('Resident model required')
    for key in keys:
        weight,setter,convert = patcher.get_key_weight(model.model,key)
        if weight.device.type!='cuda' or setter is not None or convert is not None:
            raise ValueError('Unexpected adapter target '+key)
        patched = model.patch_weight_to_device(key,device_to=model.load_device,return_weight=True)
        if weight.shape!=patched.shape or weight.dtype!=patched.dtype:
            raise ValueError('Incompatible adapter target '+key)
        weight.copy_(patched)
        del patched
    if model.backup:
        raise ValueError('Unexpected unpatched copy')
    model.patches.clear()
    mm.soft_empty_cache()
    return len(keys)


def load(weights, samples=1, *, second=False):
    """Return None if the normal ComfyUI memory manager is preferable."""
    import comfy.model_management as mm
    import comfy.lora
    import comfy.lora_convert
    import comfy.utils
    import torch

    device = mm.get_torch_device()
    if device.type!='cuda' or not torch.is_inference_mode_enabled():
        return None
    free = torch.cuda.mem_get_info(device)[0]
    if not eligible(weights,free,samples,second=second):
        return None
    path = Path(weights['moss'])
    signature = ADAPTER
    if second:
        from .moss_second import ADAPTER as signature
    if digest(path)!=BASE or digest(Path(weights['mosslora']))!=signature:
        raise ValueError('The selected MOSS weights changed')
    if not eligible(weights,torch.cuda.mem_get_info(device)[0],samples,second=second):
        return None
    base = _load(path,device)
    lora = comfy.utils.load_torch_file(weights['mosslora'],safe_load=True)
    if len(lora)!=756:
        raise ValueError('Incomplete MangaColorist adapter')
    keys = comfy.lora.model_lora_keys_unet(base.model,{})
    patches = comfy.lora.load_lora(comfy.lora_convert.convert_lora(lora),keys)
    model = base.clone()
    applied = model.add_patches(patches,1.)
    count = _fold(model,applied)
    return model,dict(mode=VERSION,free_mib=free//2**20,weights=count,layers=len(applied),
                      loader=digest(Path(__file__)))


# Text weights are optional here. The ordinary colour pass has fixed, cached
# text. Only a separate, one-page worker may pin the geometry encoder.
ENCODER = '32e3787472f708fa5f83624acbf5ef23f7fc89c439e05065ea57cfe5a97f025a'


def _load_encoder(comfy,path,device):
    import safetensors
    if digest(path)!=ENCODER:
        raise ValueError('MOSS text model changed')
    sd = {}
    markers = 0
    with safetensors.safe_open(str(path),framework='pt',device='cpu',backend='pread') as source:
        for key in source.offset_keys():
            value = source.get_tensor(key)
            if key.endswith('.comfy_quant'):
                markers += 1
                sd[key] = value
            else:
                sd[key] = value.to(device=device)
            del value
        metadata = source.metadata() or {}
    if markers!=317 or len(sd)!=1409 or set(metadata)!={'format'}:
        raise ValueError('Unexpected MOSS text layout')
    sd,_ = comfy.utils.convert_old_quants(sd,model_prefix='',metadata=metadata)
    opts = dict(initial_device=device,load_device=device,offload_device=device)
    return comfy.sd.load_text_encoder_state_dicts([sd],clip_type=comfy.sd.CLIPType.MOSS_IMAGE,
                                                   model_options=opts,disable_dynamic=True)


def second_encoder(comfy,torch,path):
    """The second pass already requires a resident GPU. No spill retries."""
    import os
    device = comfy.model_management.get_torch_device()
    if (device.type!='cuda' or not torch.is_inference_mode_enabled()
            or torch.cuda.mem_get_info(device)[0]<MIN_FREE):
        raise RuntimeError('Insufficient memory for second pass')
    if os.environ.get('MANGA_MOSS_STREAM_TEXT')=='0':
        return comfy.sd.load_clip([str(path)],clip_type=comfy.sd.CLIPType.MOSS_IMAGE),'managed'
    return _load_encoder(comfy,Path(path),device),'moss-encoder-1'
