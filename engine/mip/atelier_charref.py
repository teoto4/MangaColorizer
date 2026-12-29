"""One fixed MOSS character editor. The original weights stay read-only."""
import gc
import re
from pathlib import Path
from .runtime import digest,local
from .atelier_adapter import BASE

PROJECT = '7err4/MOSS-Image-CharRef'
REVISION = '70db7d88c478bff21c86a3709673d17655f6e162'
FILE = 'moss_image_charref_v2.safetensors'
PARENT = '1a77e98228242d7ca79dd01df737d751f211f2ae676f16cce664987dbf0bac05'
ENCODER = '32e3787472f708fa5f83624acbf5ef23f7fc89c439e05065ea57cfe5a97f025a'
VAE = '868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3'
WEIGHTS = {'moss':BASE,'charref':PARENT,'encoder':ENCODER,'vae':VAE}
PREFIX = 'Same character and art style as Picture 1. '
METHOD = 'index_timestep_zero_isolated'


def require(valid,message='Invalid CharRef experiment'):
    if not valid:
        raise ValueError(message)


def paths(root):
    paths = dict(moss='moss-probe/moss_image_base_bf16.safetensors',
                 encoder='moss-probe/qwen3.5_9b_int8_convrot.safetensors',
                 vae='flux2-vae.safetensors',charref='atelier-studies/'+FILE)
    verified = {}
    for key,item in paths.items():
        path = local(root/'models',Path(item))
        require(path.is_file() and digest(path)==WEIGHTS[key],'Changed weight '+key)
        verified[key] = path
    return verified


def label(name):
    require(isinstance(name,str) and re.fullmatch('[a-z][a-z0-9_-]{0,46}',name),'Invalid identifier')
    return name


def canvas(size,*,reference=False):
    w,h = size
    require(type(w) is type(h) is int and min(w,h)>=256 and max(w,h)<=1536 and
            w%16==h%16==0 and w*h<=(640*768 if reference else 1280*1024))
    return w,h


def picture(root,book,spec,controls):
    from PIL import Image
    owner = local(root/'input',Path(book))
    require(owner.is_dir() and owner!=(root/'input').resolve())
    path = local(owner,Path(spec['page']))
    require(path.is_file() and path.suffix.lower() in ('.png','.jpg','.jpeg','.webp') and
            digest(path)==spec['sha256'] and spec['sha256'] not in controls,'Wrong reference or holdout leak')
    l,t,r,b = spec['box']
    w,h = canvas(spec['size'],reference=True)
    with Image.open(path) as src:
        require(all(type(i) is int for i in (l,t,r,b)) and 0<=l<r<=src.width and 0<=t<b<=src.height
                and getattr(src,'n_frames',1)==1 and src.getexif().get(274,1)==1 and
                abs((r-l)*h/((b-t)*w)-1)<.05)
        return src.crop((l,t,r,b)).convert('RGB').resize((w,h),Image.Resampling.LANCZOS)


def release():
    import comfy.model_management as mm
    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache()


def tensor(pic):
    import torch
    import numpy as np
    return torch.from_numpy(np.array(pic,dtype=np.float32)/255.)[None]


def encode(clip,txt,ref):
    # Same image-and-text convention as Comfy's TextEncodeMOSSImageEdit, ai-toolkit mode.
    import math
    import comfy.utils
    height,width = ref.shape[1:3]
    scale = min(1.,math.sqrt(384**2/(width*height)))
    small = comfy.utils.common_upscale(ref.movedim(-1,1),round(width*scale),round(height*scale),
                                       'area','disabled').movedim(1,-1)
    tokens = clip.tokenize('Picture 1: <|vision_start|><|image_pad|><|vision_end|>'+txt,images=[small])
    return clip.encode_from_tokens_scheduled(tokens)


def load_parent(files):
    """Materialize 252 projections on a fresh resident copy only."""
    from . import moss_resident
    import torch
    import comfy.model_management as mm
    import comfy.utils
    import comfy.lora
    import comfy.lora_convert
    device = mm.get_torch_device()
    require(device.type=='cuda' and torch.cuda.mem_get_info()[0]>=moss_resident.MIN_FREE,'Insufficient free GPU memory')
    with torch.no_grad():
        raw = moss_resident._load(str(files['moss']),device)
        state = comfy.utils.load_torch_file(str(files['charref']),safe_load=True)
        require(len(state)==504)
        keys = comfy.lora.model_lora_keys_unet(raw.model,{})
        patches = comfy.lora.load_lora(comfy.lora_convert.convert_lora(state),keys)
        applied = raw.add_patches(patches,1.)
        require(moss_resident._fold(raw,applied)==168)
        raw.model.diffusion_model.eval().requires_grad_(False)
    return raw
