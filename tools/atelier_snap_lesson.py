"""Paired MOSS training with the frozen SnapRef v4 reader active, opt-in and offline."""
import argparse
import math
import random
from pathlib import Path
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import digest,fingerprint,local,local_gpu_job
from mip import atelier_adapter as art, atelier_books as books, atelier_charref as cr
from mip.atelier_charref import require
from atelier_train_moss import read,write,snapshot,encode

PARENT = '0246b96a35a138c0a989f8f4b0cc79a142fad9ba62fe57accea93444f209f33c'
WEIGHTS = dict(moss=art.BASE,mossclip=cr.ENCODER,vae=cr.VAE,snap=PARENT)


def weights(root):
    paths = dict(moss='models/moss-probe/moss_image_base_bf16.safetensors',
                 mossclip='models/moss-probe/qwen3.5_9b_int8_convrot.safetensors',
                 vae='models/flux2-vae.safetensors',
                 snap='engine/studio_runtime/comfy/models/loras/snapref_moss_v4.safetensors')
    files = {k:local(root,Path(v)) for k,v in paths.items()}
    for key,path in files.items():
        require(path.is_file() and digest(path)==WEIGHTS[key],'Changed weight '+key)
    return files


def recipe(root,dataset,options,version,device):
    files = ['engine/mip/'+k+'.py' for k in ('atelier_books','atelier_adapter','atelier_charref',
                                               'moss_resident','moss_author')]
    files += ['engine/studio_moss.py','Config/atelier-moss.json','tools/atelier_snap_lesson.py',
              'tools/atelier_train_moss.py','engine/studio_runtime/comfy/comfy/ldm/moss_image/model.py']
    return dict(base=art.BASE,format=art.FORMAT,parent=PARENT,method='snapref-frozen-read-1',
                dataset=dataset,weights=WEIGHTS,torch_version=version,gpu=device,
                code={k:digest(root/k) for k in files},**books.parameters(**options))


def child(root,request):
    spec = request['child']
    path = local(root/'Logs/atelier',Path(spec['folder']))
    plan = read(path/'train.json')
    require(plan['parent']==PARENT,'Wrong parent model for SnapRef')
    data = plan['dataset']
    conf = {k:plan[k] for k in ('steps','every','first','rank','lr','seed')}
    expected = recipe(root,data,conf,plan['torch_version'],plan['gpu'])
    require(path==books.cache(root,expected) and plan==expected and request['book']==data['book'] and
            books.library(root,request)==books.library(root,data) and
            set(request['holdout'])==set(data['holdout']),'Wrong lesson for this work')
    books.examples(root,data)
    require(type(spec['strength']) in (float,int) and 0<spec['strength']<=1.25)
    matches = [s for s in books.completed(path,plan)
               if s['step']==spec['step'] and s['sha256']==spec['sha256']]
    require(len(matches)==1)
    return dict(file=path.name+'/'+matches[0]['file'],run=fingerprint(plan),sha256=spec['sha256'],
                first=plan['first'],rank=plan['rank'],step=spec['step'],strength=spec['strength'])


def readers(module,model,guides):
    import torch
    rt = module.RT
    # Training needs a differentiable query path. Keep both reference banks detached.
    class Differentiable(rt.TorchOps):
        def residual(self,x,y,mod,i):
            return torch.addcmul(x,y,mod[i])
        def attention(self,*args,**kwargs):
            return super().attention(*args,**kwargs).clone()
    ops = Differentiable()
    ad = module.AD.load(module.adapter_path('snapref_moss_v4.safetensors'))
    require(module._style_file(ad.meta))
    character = module._character_adapter(ad)
    rt.install(model.model.diffusion_model)
    items = {}
    for key,latent in guides.items():
        refs = [rt.Reference(latent)]
        style = rt.Reader(ad,refs,ops=ops,base_model=model.model)
        items[key] = rt.Reader(character,refs,ops=ops,style_reader=style,base_model=model.model)
    return items


def train(folder,rows,pics,plan,files):
    from PIL import Image
    from studio_anima import torch
    from studio_moss import adapter_module
    from torch.utils.checkpoint import checkpoint
    from mip import moss_author as net,moss_resident
    import comfy.model_management as mm
    start = time.monotonic()
    rng = random.Random(plan['seed'])
    torch.manual_seed(plan['seed'])
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    module = adapter_module()
    print('Encoding',len(rows),'samples',flush=True)
    extra = [(dict(caption=''),pic,Image.new('L',pic.size,255)) for pic in pics.values()]
    data = encode(rows+extra,files)
    refs = {k:r[1] for k,r in zip(pics,data[len(rows):])}
    train_rows = [s for s in data[:len(rows)] if s[0]['split']=='train']
    controls = [s for s in data[:len(rows)] if s[0]['split']=='val']
    device = mm.get_torch_device()
    require(device.type=='cuda' and torch.cuda.mem_get_info()[0]>=moss_resident.MIN_FREE)
    with torch.no_grad():
        raw = moss_resident._load(str(files['moss']),device)
        dit = raw.model.diffusion_model.eval().requires_grad_(False)
    require(len(dit.layers)==42 and all(x.fused_qkv for x in dit.layers) and
            not any(torch.is_inference(p) or p.requires_grad for p in dit.parameters()))
    mm.in_training = True
    pool = readers(module,raw,refs)
    bank,handles = net.attach(dit,plan['first'],plan['rank'])
    def guarded(fn):
        def call(x,*args,**kwargs):
            if not torch.is_grad_enabled():
                return fn(x,*args,**kwargs)
            if not x.requires_grad:
                x = x.detach().requires_grad_()
            return checkpoint(lambda z:fn(z,*args,**kwargs),x,
                              use_reentrant=True,preserve_rng_state=False)
        return call
    for block in dit.layers[plan['first']:]:
        block.forward = guarded(block.forward)
    optim = torch.optim.AdamW(bank.parameters(),lr=plan['lr'],betas=(.9,.99),weight_decay=.01)
    def loss(item,sigma,seed):
        row,z,txt,w = item
        target = z.to(device)
        noise = torch.randn(z.shape,device=device,generator=torch.Generator(device).manual_seed(seed))
        noisy = torch.lerp(target,noise,sigma).bfloat16()
        t = torch.tensor([sigma],device=device,dtype=torch.float32)
        reader = pool[plan['dataset']['pairs'][row['id']]]
        # The trainable projections changed. Recompute frozen K/V for this step only.
        module.RT.STORE.clear()
        before = reader.stats['read']
        with torch.no_grad():
            reader.cache_for(dit,noisy)
        prediction = dit(noisy,t,txt.to(device),transformer_options=reader.direct_options())
        require(reader.stats['read']==before+1,'No SnapRef read')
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
            require(grad>0 and torch.isfinite(err))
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
    doc['reads'] = {k:v.stats['read'] for k,v in pool.items()}
    require(sum(doc['reads'].values())==plan['steps']+(len(doc['snapshots'])+1)*len(controls)*2)
    write(folder/'epochs.json',doc)
    for handle in handles:
        handle.remove()

    require(doc['finished'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request',type=Path)
    args = parser.parse_args()
    task = read(local(ROOT/'Logs',args.request.resolve()))
    rows,pics = books.examples(ROOT,task['dataset'])
    from studio_anima import torch
    from comfy.cli_args import args as config
    config.disable_pinned_memory = config.disable_async_offload = True
    plan = recipe(ROOT,task['dataset'],task['options'],str(torch.__version__),torch.cuda.get_device_name(0))
    folder = books.cache(ROOT,plan)
    if folder.exists():
        print('Reused',folder,books.completed(folder,plan)[-1]['sha256'])
        return
    with local_gpu_job(ROOT):
        files = weights(ROOT)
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
