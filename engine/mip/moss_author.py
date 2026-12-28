"""A small, local, reversible attention LoRA for the pinned MOSS + MangaColorist."""
import json
from pathlib import Path
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from . import moss_resident
from .runtime import digest,local

FORMAT='moss-author-attention-1'
CHANNELS=3072
N_BLOCKS=42
LORA_TARGETS=('qkv','o')


def require(ok,message):
    if not ok:
        raise ValueError(message)


def verify_config(rank,first):
    require(type(rank)==int and rank in (4,8,16,32) and type(first)==int and 0<=first<=38,
            'Invalid adapter shape')


def manifest(root):
    cfg=root/'Config/moss-probe.json'
    specs=json.loads(cfg.read_bytes())
    files={k:str(local(root/'models/moss-probe',Path(v['name']))) for k,v in specs.items()}
    for key,ref in [('moss',moss_resident.BASE),('mosslora',moss_resident.ADAPTER)]:
        path=Path(files[key])
        require(path.stat().st_size==specs[key]['bytes'] and digest(path)==ref==specs[key]['sha256'],
                'Pinned MOSS weights changed')
    return files


def trainable_base(root):
    """Match the inference loader, with ordinary tensors that can be saved for backward."""
    import comfy.lora
    import comfy.lora_convert
    import comfy.utils
    import comfy.model_management as mm
    weights=manifest(root)
    device=mm.get_torch_device()
    require(device.type=='cuda' and torch.cuda.mem_get_info()[0]>=moss_resident.MIN_FREE,'Need 14 GiB free VRAM')
    with torch.no_grad():
        raw=moss_resident._load(weights['moss'],device)
        state=comfy.utils.load_torch_file(weights['mosslora'],safe_load=True)
        keys=comfy.lora.model_lora_keys_unet(raw.model,{})
        model=raw.clone()
        attached=model.add_patches(comfy.lora.load_lora(comfy.lora_convert.convert_lora(state),keys),1.)
        moss_resident._fold(model,attached)
        dit=model.model.diffusion_model.eval().requires_grad_(False)
        require(len(dit.layers)==N_BLOCKS and all(x.fused_qkv for x in dit.layers),'Expected fused MOSS')
        require(not any(torch.is_inference(p) for p in dit.parameters()),'Inference tensors cannot train')
    return dit


class Delta(nn.Module):
    """Shared low-rank input for fused Q/K/V. Rank scaling alpha/r = 1."""
    def __init__(self,width,height,rank,device):
        super().__init__()
        self.down=nn.Parameter(torch.empty(rank,width,device=device,dtype=torch.float32))
        self.up=nn.Parameter(torch.zeros(height,rank,device=device,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.down,a=math.sqrt(5))

    def forward(self,x):
        return F.linear(F.linear(x,self.down.to(x.dtype)),self.up.to(x.dtype))


def module_id(n,name):
    return f'blocks_{n}_{name}'


def attach(dit,first,rank):
    verify_config(rank,first)
    bank=nn.ModuleDict()
    handles=[]
    for i in range(first,len(dit.layers)):
        for name in LORA_TARGETS:
            layer=dit.layers[i].proj[name]
            h,w=layer.weight.shape
            patch=Delta(w,h,rank,layer.weight.device)
            bank[module_id(i,name)]=patch
            def hook(module,args,out,delta=patch):
                return out+delta(args[0])
            handles.append(layer.register_forward_hook(hook))
    return bank,handles


def layout(first,rank):
    verify_config(rank,first)
    for i in range(first,N_BLOCKS):
        for name in LORA_TARGETS:
            prefix=f'diffusion_model.layers.{i}.proj.{name}'
            yield i,name,prefix,(rank,CHANNELS),(CHANNELS*(3 if name=='qkv' else 1),rank)


def save_lora(path,bank,first,rank,run,step):
    from safetensors.torch import save
    table={}
    for i,name,key,_,_ in layout(first,rank):
        delta=bank[module_id(i,name)]
        table[key+'.lora_A.weight']=delta.down.detach().cpu().contiguous()
        table[key+'.lora_B.weight']=delta.up.detach().cpu().contiguous()
    header=dict(format=FORMAT,base=moss_resident.BASE,colourist=moss_resident.ADAPTER,first=str(first),
                rank=str(rank),alpha=str(rank),run=run,step=str(step))
    blob=save(table,metadata=header)
    with path.open('xb') as f:
        f.write(blob)
    return dict(file=path.name,sha256=digest(path),step=step,run=run)


def load_lora(path,proof):
    from safetensors import safe_open
    require(path.is_file() and path.stat().st_size<384*2**20 and
            path.name==proof['file'] and digest(path)==proof['sha256'],'Unverified adapter')
    tables=[]
    with safe_open(str(path),framework='pt',device='cpu') as src:
        h=src.metadata() or {}
        require(h.get('format')==FORMAT and h.get('base')==moss_resident.BASE and
                h.get('colourist')==moss_resident.ADAPTER and h.get('run')==proof['run']
                and h.get('step')==str(proof['step']) and h['alpha']==h['rank'],'Incompatible adapter')
        rank=int(h['rank'])
        expected=set()
        for i,name,key,shape_a,shape_b in layout(int(h['first']),rank):
            ka,kb=key+'.lora_A.weight',key+'.lora_B.weight'
            expected.update((ka,kb))
            a,b=src.get_tensor(ka),src.get_tensor(kb)
            require(a.shape==shape_a and b.shape==shape_b and a.dtype==b.dtype==torch.float32 and
                    torch.isfinite(a).all() and torch.isfinite(b).all(),'Invalid adapter tensors')
            tables.append((i,name,a,b))
        require(set(src.keys())==expected,'Unexpected adapter parameters')
    return tables


@torch.no_grad()
def fold(dit,tables,strength):
    """Apply only to a fresh, private in-memory model, once."""
    require(.0<strength<=1.5 and math.isfinite(strength) and not hasattr(dit,'_author_folded'),
            'Invalid strength or duplicate adaptation')
    require(len(tables)>0,'Empty adapter')
    for i,name,a,b in tables:
        require(dit.layers[i].proj[name].weight.shape==(b.shape[0],a.shape[1]),'Wrong projection')
    dit._author_folded=True
    for i,name,a,b in tables:
        w=dit.layers[i].proj[name].weight
        updated=torch.addmm(w.float(),b.to(w.device),a.to(w.device),alpha=strength)
        require(torch.isfinite(updated).all(),'Nonfinite merged weights')
        w.copy_(updated)
    return len(tables)


def forward(dit,x,sigma,text,ref,first,skip=None):
    """Reference t=0 sees only reference tokens. Backpropagate both paths per block."""
    from comfy.ldm.moss_image.model import timestep_embedding,modulated_rms_norm
    h,w=x.shape[-2:]
    n=h*w
    length=text.shape[1]
    require(x.shape==ref.shape and x.shape[:2]==(1,128),'Aligned pair required')
    pe=dit.rope(h,w,length,x.device,f_offset=-length)
    pe0=dit.rope(0,0,0,x.device,ref_shapes=[(h,w)])
    def modulation(time):
        emb=dit.time_embedding(timestep_embedding(time,256).to(x.dtype))
        return emb,dit.shared_block_modulation(emb).unflatten(-1,(6,-1)).unsqueeze(2).unbind(1)
    vec,mod=modulation(sigma)
    _,mod0=modulation(torch.zeros_like(sigma))
    shift,scale=dit.video_head_modulation(vec).unflatten(-1,(2,-1)).unsqueeze(2).unbind(1)
    txt=dit.text_embedder(text,pe[:,n:n+length])
    def embed(z):
        return dit.video_embedder(z.flatten(2).transpose(1,2))
    seq=torch.cat([embed(x),txt],dim=1)
    reference=embed(ref)
    for i,block in enumerate(dit.layers):
        def step(tokens,control,module=block,bypass=i==skip):
            kv=control.new_empty((1,2,n,control.shape[-1]))
            control=module(control,mod0,pe0,kv_out=kv)
            if bypass:
                # The negative branch bypasses a block. Isolated reference K/V never do.
                return tokens,control
            return module(tokens,mod,pe,ref_kv=kv),control
        if torch.is_grad_enabled() and i>=first:
            if i==first:
                seq.requires_grad_(True)
                reference.requires_grad_(True)
            seq,reference=checkpoint(step,seq,reference,use_reentrant=True,preserve_rng_state=False)
        else:
            seq,reference=step(seq,reference)
    out=dit.final_linear_video(modulated_rms_norm(seq[:,:n],dit.final_norm_video,scale,shift))
    return out.transpose(1,2).reshape_as(x)
