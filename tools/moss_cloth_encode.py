"""Frozen visual features on the uncoloured drawing, isolated Studio interpreter."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from studio_anima import torch,Image,np
from mip import moss_resident,moss_native,surface_learning as sl
from mip.moss_author import manifest,require
from mip.runtime import local,digest,local_gpu_job,fingerprint
from moss_author_cache import pinned_vae

LAYERS=(5,10,16,22,28,34,40)
SCALES=(42,70)
DINO_LAYERS=(5,8,11,12)
SCHEMA='moss-cloth-scan-v1'


def read(path):
    return json.loads(path.read_bytes())


def save(path,data):
    with path.open('x',encoding='utf-8') as stream:
        json.dump(data,stream,ensure_ascii=False,allow_nan=False,indent=2)


def get_image(row):
    src=row['source']
    path=local(ROOT/'input',Path(src['file']))
    require(digest(path)==src['sha256'],'Changed input')
    with Image.open(path) as image:
        require(getattr(image,'n_frames',1)==1 and list(image.size)==row['size'],'Unexpected geometry')
        return image.convert('RGB').convert('L')


def rows(job):
    body=read(job/'annotations.json')
    items=body['items']
    require(body['version']==1 and 4<=len(items)<=512,'Unexpected case count')
    require(len({x['source']['sha256'] for x in items})==len({x['id'] for x in items})==len(items),
            'Duplicate source or ID')
    require(set(x['group'] for x in items)=={'train','val','test','transfer'},'Missing group')
    visited=set()
    for row in items:
        image=get_image(row)
        key=fingerprint([image.size,digest_bytes(image.tobytes())])
        require(key not in visited,'A duplicate monochrome page cannot be used for testing')
        visited.add(key)
        marks=sl.check_marks(row['marks'],image.height,image.width)
        require(len(set(map(tuple,marks[:,:2])))==len(marks),'Duplicate mark')
    return items


def digest_bytes(b):
    import hashlib
    return hashlib.sha256(b).hexdigest()


def release():
    import comfy.model_management as mm
    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache()
    torch.cuda.empty_cache()


def dino_model():
    import transformers
    sl.model_files(ROOT)
    return transformers.Dinov2Model.from_pretrained(ROOT/sl.STORE/'base',local_files_only=True,
                                                     use_safetensors=True).to('cuda').eval()


def dino_fields(model,im,scales=SCALES,layers=DINO_LAYERS):
    """Resize the recognition view only. No generator input or output uses this view."""
    for side in scales:
        w,h=(max(8,round(n*side/max(im.size))) for n in im.size)
        resized=im.convert('RGB').resize((w*14,h*14),Image.Resampling.BICUBIC)
        x=np.asarray(resized,'f')/255.
        arr=(x-np.float32([.485,.456,.406]))/np.float32([.229,.224,.225])
        tensor=torch.from_numpy(arr.transpose(2,0,1)[None].copy()).to('cuda')
        result=model(pixel_values=tensor,output_hidden_states=True)
        for layer in layers:
            field=result.last_hidden_state if layer==12 else result.hidden_states[layer]
            yield f'd{side}_{layer}',field[0,1:].view(h,w,-1)
        del result


def vae_model():
    from studio_anima import comfy
    path,_=pinned_vae()
    vae=comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(path),safe_load=True))
    vae.throw_exception_if_invalid()
    return vae


def latent(vae,im):
    import comfy.latent_formats as formats
    width,height=moss_native.full_geometry(im.width,im.height)
    original=np.pad(np.asarray(im),((0,height-im.height),(0,width-im.width)),mode='edge')
    channels=torch.from_numpy(original.copy()).unsqueeze(-1).expand(-1,-1,3)
    z=formats.Flux2().process_in(vae.encode(channels[None].float()/255.).float())
    require(z.shape==(1,128,height//16,width//16) and torch.isfinite(z).all(),'Invalid drawing')
    return z.bfloat16().cpu()


def moss_model():
    loaded=moss_resident.load(manifest(ROOT))
    require(loaded is not None,'Insufficient memory for the local reference encoder')
    return loaded[0].model.diffusion_model.eval()


def moss_fields(dit,z,layers=LAYERS):
    """The isolated clean reference path, before any text or diffusion sampling."""
    from comfy.ldm.moss_image.model import timestep_embedding
    h,w=z.shape[-2:]
    x=dit.video_embedder(z.to('cuda').flatten(2).transpose(1,2))
    pe=dit.rope(0,0,0,x.device,ref_shapes=[(h,w)])
    vec=dit.time_embedding(timestep_embedding(torch.zeros(1,device=x.device),256).to(x.dtype))
    mod=dit.shared_block_modulation(vec).unflatten(-1,(6,-1)).unsqueeze(2).unbind(1)
    for i,block in enumerate(dit.layers,1):
        x=block(x,mod,pe)
        if i in layers:
            yield f'm{i}',x[0].view(h,w,-1)
        if i>=max(layers):
            break


def scaled_field(x):
    return torch.nn.functional.normalize(x.float(),dim=-1)


def sample_at(x,marks,width,height):
    xy=torch.as_tensor(marks,device=x.device,dtype=torch.float32)[:,:2]
    grid=(xy+.5)*xy.new_tensor([2/width,2/height])-1
    data=torch.nn.functional.grid_sample(scaled_field(x).permute(2,0,1)[None],
        grid.view(1,-1,1,2),mode='bilinear',padding_mode='border',align_corners=False)
    return torch.nn.functional.normalize(data[0,:,:,0].T,dim=-1).half().cpu().numpy()


def verify_backbone(which):
    if which=='dino':
        import transformers
        return dict(encoder=sl.model_files(ROOT),version=transformers.__version__,
                    scales=list(SCALES),layers=list(DINO_LAYERS))
    require(which=='moss','Invalid encoder')
    from comfy.ldm.moss_image import model
    return dict(base=moss_resident.BASE,colourist=moss_resident.ADAPTER,vae=pinned_vae()[1],
                version=digest(Path(model.__file__)),layers=list(LAYERS))


@torch.inference_mode()
def encode(job,output,which):
    start=time.monotonic()
    torch.set_num_threads(4)
    require(torch.cuda.is_available(),'No GPU available')
    def progress(i,step):
        if (job/'STOP').exists():
            raise InterruptedError('Stopped')
        if not i or (i+1)%10==0 or i+1==len(items):
            print(step,i+1,round(time.monotonic()-start,1),flush=True)
    items=rows(job)
    output.mkdir(exist_ok=False,parents=True)
    info=dict(format=SCHEMA,encoder=verify_backbone(which),rows=digest(job/'annotations.json'),
              script=digest(Path(__file__)),torch=str(torch.__version__),device=torch.cuda.get_device_name(0))
    if which=='moss':
        vae=vae_model()
        latents=[]
        for i,row in enumerate(items):
            latents.append(latent(vae,get_image(row)))
            progress(i,'VAE')
        del vae
        release()
        model=moss_model()
    else:
        model=dino_model()
    parts={}
    for i,item in enumerate(items):
        w,h=item['size']
        if which=='moss':
            w,h=moss_native.full_geometry(w,h)
            fields=moss_fields(model,latents[i])
        else:
            fields=dino_fields(model,get_image(item))
        for key,x in fields:
            matrix=sample_at(x,item['marks'],w,h)
            require(np.isfinite(matrix).all(),'Invalid source features')
            parts.setdefault(key,[]).append(matrix)
        progress(i,which)
    records={k:np.concatenate(v) for k,v in parts.items()}
    dst=output/'points.npz'
    with dst.open('xb') as f:
        np.savez(f,**records)
    info.update(elapsed=round(time.monotonic()-start,2),features=digest(dst),
                peak=torch.cuda.max_memory_allocated()//2**20)
    save(output/'evidence.json',info)
    print(which,{k:v.shape for k,v in records.items()},info['peak'],info['elapsed'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('which',choices=('dino','moss'))
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    folder=local(ROOT/'Logs',args.job)
    with local_gpu_job(ROOT):
        encode(folder,local(folder,args.output),args.which)
