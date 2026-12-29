"""Learn a small book residual through both reference and target paths, once per recipe."""
import argparse
import math
from pathlib import Path
import random
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import fingerprint,local,local_gpu_job
from mip import atelier_books as books,atelier_charref as cr
from mip.atelier_charref import require
from atelier_train_moss import read,write,snapshot
check = require


def encode(rows,pictures,pairs,files):
    from studio_anima import torch,comfy,np
    from comfy.latent_formats import Flux2
    inputs = {k:cr.tensor(x) for k,x in pictures.items()}
    with torch.inference_mode():
        clip = comfy.sd.load_clip([str(files['encoder'])],clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
        embeddings = []
        for row,_,_ in rows:
            text = cr.encode(clip,cr.PREFIX+row['caption'],inputs[pairs[row['id']]])[0][0]
            require(text.shape[0]==1 and torch.isfinite(text).all())
            embeddings.append(text.to(device='cpu',dtype=torch.bfloat16))
        del clip,text
        cr.release()
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(files['vae']),safe_load=True))
        vae.throw_exception_if_invalid()
        fmt = Flux2()
        def latent(x):
            z = fmt.process_in(vae.encode(x).float()).cpu()
            require(list(z.shape)==[1,128,x.shape[1]//16,x.shape[2]//16] and torch.isfinite(z).all() and z.std()>.1)
            return z
        refs = {k:latent(v) for k,v in inputs.items()}
        caches = []
        for (row,image,mask),emb in zip(rows,embeddings):
            w = torch.from_numpy(np.array(mask)).float()[None,None]
            caches.append((row,latent(cr.tensor(image)),emb,w/w.mean(),refs[pairs[row['id']]]))
        del vae
        cr.release()
    return [(r,z.clone(),e.clone(),w.clone(),ref.clone()) for r,z,e,w,ref in caches]


def forward(dit,x,sigma,text,ref,first):
    """Reference t=0 sees only reference tokens. Backpropagate both paths per block."""
    import torch
    from torch.utils.checkpoint import checkpoint
    from comfy.ldm.moss_image.model import timestep_embedding,modulated_rms_norm
    h,w=x.shape[-2:]
    n=h*w
    length=text.shape[1]
    require(x.shape[:2]==ref.shape[:2]==(1,128))
    rh,rw=ref.shape[-2:]
    pe=dit.rope(h,w,length,x.device,f_offset=-length)
    pe0=dit.rope(0,0,0,x.device,ref_shapes=[(rh,rw)])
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
        def step(tokens,control,module=block):
            kv=control.new_empty((1,2,rh*rw,control.shape[-1]))
            control=module(control,mod0,pe0,kv_out=kv)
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


def train(folder,rows,pics,plan,files):
    from studio_anima import torch
    from mip import moss_author as net
    import comfy.model_management as mm
    start = time.monotonic()
    rng = random.Random(plan['seed'])
    torch.manual_seed(plan['seed'])
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    print('Encoding',len(rows),'samples',flush=True)
    data = encode(rows,pics,plan['dataset']['pairs'],files)
    train_rows = [s for s in data if s[0]['split']=='train']
    controls = [s for s in data if s[0]['split']=='val']
    device = mm.get_torch_device()
    print('Loading frozen editor, free MiB',torch.cuda.mem_get_info()[0]//2**20,flush=True)
    raw = cr.load_parent(files)
    dit = raw.model.diffusion_model
    require(len(dit.layers)==42 and all(x.fused_qkv for x in dit.layers) and
            not any(torch.is_inference(p) or p.requires_grad for p in dit.parameters()))
    mm.in_training = True
    bank,handles = net.attach(dit,plan['first'],plan['rank'])
    optim = torch.optim.AdamW(bank.parameters(),lr=plan['lr'],betas=(.9,.99),weight_decay=.01)
    equivalence = []
    def loss(item,sigma,seed):
        row,z,txt,w,guide = item
        target = z.to(device)
        noise = torch.randn(z.shape,device=device,generator=torch.Generator(device).manual_seed(seed))
        noisy = torch.lerp(target,noise,sigma).bfloat16()
        t = torch.tensor([sigma],device=device,dtype=torch.float32)
        ref = guide.to(device=device,dtype=noisy.dtype)
        prediction = forward(dit,noisy,t,txt.to(device),ref,plan['first'])
        if not equivalence:
            with torch.no_grad():
                native = dit(noisy,t,txt.to(device),ref_latents=[ref],ref_latents_method=cr.METHOD)
                deviation = float((prediction.float()-native.float()).abs().max())
                require(deviation <= .005,'Training and inference paths disagree')
                equivalence.append(deviation)
        diff = prediction.float()-(noise-target)
        return (diff.square().mean(dim=1,keepdim=True)*w.to(device)).mean()
    @torch.no_grad()
    def metrics():
        return {s[0]['id']:[float(loss(s,t,plan['seed']+10000+2*i+j)) for j,t in enumerate((.31,.72))]
                for i,s in enumerate(controls)}
    doc = dict(run=fingerprint(plan),finished=False,snapshots=[],baseline=metrics(),
               max_native_difference=equivalence[0],trainable=sum(p.numel() for p in bank.parameters()),frozen=sum(p.numel() for p in dit.parameters()))
    print('Control',doc,flush=True)
    write(folder/'epochs.json',doc)
    order = []
    with (folder/'steps.tsv').open('x',encoding='utf-8') as log:
        print('step','id','sigma','loss','grad','lr',sep='\t',file=log)
        for step in range(1,plan['steps']+1):
            if (folder/'stop.request').exists():
                break
            if not order:
                order = train_rows.copy()
                rng.shuffle(order)
            row = order.pop()
            sigma = 1/(1+math.exp(-rng.normalvariate(.25,1.12)))
            sigma = min(.965,max(.06,sigma))
            lr = plan['lr']*min(step/5,1.)*(.65+.35*math.cos(math.pi*step/plan['steps']))
            optim.param_groups[0]['lr'] = lr
            optim.zero_grad(set_to_none=True)
            err = loss(row,sigma,plan['seed']+step)
            err.backward()
            grad = float(torch.nn.utils.clip_grad_norm_(bank.parameters(),1.,error_if_nonfinite=True))
            check(grad>0 and torch.isfinite(err))
            optim.step()
            print(step,row[0]['id'],sigma,float(err.detach()),grad,lr,file=log,sep='\t',flush=True)
            if step==1 or step%10==0:
                print(step,round(time.monotonic()-start,1),torch.cuda.max_memory_allocated()//2**20,flush=True)
            if step%plan['every']==0 or step==plan['steps']:
                snap = snapshot(folder,plan,bank,step)
                snap.update(control=metrics(),elapsed=round(time.monotonic()-start,2),
                            peak_torch_mib=torch.cuda.max_memory_allocated()//2**20)
                doc['snapshots'].append(snap)
                doc['finished'] = step==plan['steps']
                write(folder/'epochs.json',doc)
                print(snap,flush=True)
    for handle in handles:
        handle.remove()
    require(doc['finished'],'Training stopped before the final checkpoint')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request',type=Path)
    args = parser.parse_args()
    task = read(local(ROOT/'Logs',args.request.resolve()))
    rows,pics = books.examples(ROOT,task['dataset'])
    from studio_anima import torch
    from comfy.cli_args import args as config
    config.disable_pinned_memory = config.disable_async_offload = True
    plan = books.recipe(ROOT,task['dataset'],task['options'],str(torch.__version__),torch.cuda.get_device_name(0))
    folder = books.cache(ROOT,plan)
    if folder.exists():
        print('Reused',folder,books.completed(folder,plan)[-1]['sha256'])
        return
    with local_gpu_job(ROOT):
        files = cr.paths(ROOT)
        work = local(ROOT/'Logs/atelier',Path('training-'+uuid4().hex))
        work.mkdir(exist_ok=False)
        write(work/'train.json',plan)
        print('Training',work,'for',folder,flush=True)
        train(work,rows,pics,plan,files)
        books.completed(work,plan)
        require(not folder.exists(),'Result already exists')
        work.rename(folder)
        print('Published',folder,flush=True)


if __name__=='__main__':
    main()
