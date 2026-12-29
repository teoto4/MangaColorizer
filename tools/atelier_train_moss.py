"""Small independent T2I experiment for a single work. Run with the private Studio interpreter."""
import argparse
import gc
import json
import math
from uuid import uuid4
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import digest,local,local_gpu_job,fingerprint
from mip import atelier_adapter as art
from mip.atelier_adapter import check


def read(path):
    return json.loads(path.read_bytes())


def write(path,data):
    tmp = path.with_suffix('.'+uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(path)


def encode(rows,files):
    import comfy.sd
    import comfy.utils
    import comfy.model_management as mm
    from comfy.latent_formats import Flux2
    from studio_anima import torch,np
    def release():
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()
    with torch.inference_mode():
        clip = comfy.sd.load_clip([str(files['mossclip'])],clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
        embeddings = []
        for row,_,_ in rows:
            text = clip.encode_from_tokens_scheduled(clip.tokenize(row['caption']))[0][0]
            check(text.shape[0]==1 and torch.isfinite(text).all())
            embeddings.append(text.to(device='cpu',dtype=torch.bfloat16))
        del clip,text
        release()
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(ROOT/'models/flux2-vae.safetensors'),safe_load=True))
        vae.throw_exception_if_invalid()
        fmt = Flux2()
        caches = []
        for (row,image,mask),embedding in zip(rows,embeddings):
            pixels = torch.from_numpy(np.array(image)).float()[None]/255.
            z = fmt.process_in(vae.encode(pixels).float()).cpu()
            check(list(z.shape)==[1,128,image.height//16,image.width//16] and
                  torch.isfinite(z).all() and z.std()>.1)
            w = torch.from_numpy(np.array(mask)).float()[None,None]
            caches.append((row,z,embedding,w/w.mean()))
        del vae
        release()
    return [(row,z.clone(),e.clone(),w.clone()) for row,z,e,w in caches]


def snapshot(folder,plan,bank,step):
    from mip import moss_author as net
    from safetensors.torch import save
    params = {}
    for i,name,key,_,_ in net.layout(plan['first'],plan['rank']):
        mod = bank[net.module_id(i,name)]
        params[key+'.lora_A.weight'] = mod.down.detach().cpu().contiguous()
        params[key+'.lora_B.weight'] = mod.up.detach().cpu().contiguous()
    run = fingerprint(plan)
    metadata = {k:str(plan[k]) for k in ('format','base','first','rank')}
    metadata.update(run=run,step=str(step))
    path = folder/f'step-{step:04d}.safetensors'
    with path.open('xb') as f:
        f.write(save(params,metadata=metadata))
    return dict(file=path.name,sha256=digest(path),step=step)


def train(folder,rows,plan,files):
    import torch
    from torch.utils.checkpoint import checkpoint
    from mip import moss_author as net, moss_resident
    import comfy.model_management as mm
    start = time.monotonic()
    rng = random.Random(plan['seed'])
    torch.manual_seed(plan['seed'])
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    print('Encoding',len(rows),'samples',flush=True)
    data = encode(rows,files)
    train_rows = [s for s in data if s[0]['split']=='train']
    controls = [s for s in data if s[0]['split']=='val']
    device = mm.get_torch_device()
    free = torch.cuda.mem_get_info()[0]
    print('Loading frozen MOSS Base, free MiB', free//2**20,flush=True)
    check(device.type=='cuda' and free>=moss_resident.MIN_FREE)
    with torch.no_grad():
        raw = moss_resident._load(str(files['moss']),device)
        dit = raw.model.diffusion_model.eval().requires_grad_(False)
    check(len(dit.layers)==42 and all(x.fused_qkv for x in dit.layers) and
          not any(torch.is_inference(p) or p.requires_grad for p in dit.parameters()))
    mm.in_training = True
    bank,handles = net.attach(dit,plan['first'],plan['rank'])
    def wrap(forward):
        def memory_saving(x,*args,**kwargs):
            if not torch.is_grad_enabled():
                return forward(x,*args,**kwargs)
            if not x.requires_grad:
                x = x.detach().requires_grad_()
            return checkpoint(lambda z:forward(z,*args,**kwargs),x,
                              use_reentrant=True,preserve_rng_state=False)
        return memory_saving
    for block in dit.layers[plan['first']:]:
        block.forward = wrap(block.forward)
    optim = torch.optim.AdamW(bank.parameters(),lr=plan['lr'],betas=(.9,.99),weight_decay=.01)
    def loss(item,sigma,seed):
        row,z,txt,w = item
        target = z.to(device)
        noise = torch.randn(z.shape,device=device,generator=torch.Generator(device).manual_seed(seed))
        noisy = torch.lerp(target,noise,sigma).bfloat16()
        t = torch.tensor([sigma],device=device,dtype=torch.float32)
        prediction = dit(noisy,t,txt.to(device))
        diff = prediction.float()-(noise-target)
        return (diff.square().mean(dim=1,keepdim=True)*w.to(device)).mean()
    @torch.no_grad()
    def metrics():
        return {s[0]['id']:[float(loss(s,t,plan['seed']+10000+2*i+j)) for j,t in enumerate((.31,.72))]
                for i,s in enumerate(controls)}
    doc = dict(run=fingerprint(plan),finished=False,snapshots=[],baseline=metrics(),
               trainable=sum(p.numel() for p in bank.parameters()),frozen=sum(p.numel() for p in dit.parameters()))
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('name')
    parser.add_argument('--seed',type=int,default=27128)
    parser.add_argument('--steps',type=int,default=96)
    parser.add_argument('--every',type=int,default=32)
    parser.add_argument('--first',type=int,default=16)
    parser.add_argument('--lr',type=float,default=.000065)
    parser.add_argument('--rank',type=int,default=8)
    args = parser.parse_args()
    check(1<=args.steps<=300 and 1<=args.every<=args.steps and
          1e-6<=args.lr<=2e-4 and 0<=args.seed<2**31 and
          8<=args.first<=36 and args.rank in (4,8,16))
    dataset = read(local(ROOT/'Logs',args.manifest.resolve()))
    rows = list(art.samples(ROOT,dataset))
    folder = local(ROOT/'Logs/atelier',Path('lesson-'+args.name))
    check(folder.parent==(ROOT/'Logs/atelier').resolve() and not folder.exists())
    plan = {k:vars(args)[k] for k in ('seed','steps','every','rank','lr','first')}
    cfg = read(ROOT/'Config/moss-probe.json')
    files = {k:local(ROOT/'models/moss-probe',Path(cfg[k]['name'])) for k in ('moss','mossclip')}
    hashes = {}
    for k,path in files.items():
        check(digest(path)==cfg[k]['sha256'])
        hashes[path.name] = cfg[k]['sha256']
    vae = next(x for x in read(ROOT/'artifacts.json') if x['kind']=='model' and x['name']=='flux2-vae.safetensors')
    check(digest(ROOT/'models'/vae['name'])==vae['sha256'])
    hashes[vae['name']] = vae['sha256']
    check(hashes[files['moss'].name]==art.BASE)
    from studio_anima import torch
    from mip import moss_author as net
    plan.update(dataset=dataset,weights=hashes,base=art.BASE,format=art.FORMAT,
                trainer=digest(Path(__file__)),loader=digest(Path(art.__file__)),net=digest(Path(net.__file__)),
                torch_version=str(torch.__version__),gpu=torch.cuda.get_device_name(0))
    with local_gpu_job(ROOT):
        folder.mkdir(exist_ok=False)
        write(folder/'train.json',plan)
        train(folder,rows,plan,files)


if __name__=='__main__':
    main()
