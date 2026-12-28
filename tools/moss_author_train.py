"""Train an isolated local attention LoRA on a frozen manifest, using the Studio interpreter."""
import argparse
from pathlib import Path
import sys
import math
import time
import json
import random

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from studio_anima import torch
import comfy.model_management as mm
from safetensors.torch import load_file
from mip.runtime import digest,local,local_gpu_job,fingerprint
from mip.moss_prompts import key_for,read_cache
from mip import moss_author as net
from mip.moss_author import require


def read(path):
    return json.loads(path.read_bytes())


def save(path,data):
    with path.open('x',encoding='utf8') as f:
        json.dump(data,f,indent=2,allow_nan=False)


def get_cache(folder):
    cache=read(folder/'cache/cache.json')
    study=read(folder/'set.json')
    require(cache['source']==digest(folder/'set.json'),'Changed study')
    banks={'train':[],'validation':[]}
    seen=set()
    for spec in cache['pairs']:
        i=spec['index']
        item=study['pairs'][i]
        group=item['group']
        require(i not in seen and group in banks and group==spec['group'] and
                item['source'] in study['split'][group],'Invalid cache split')
        seen.add(i)
        path=local(folder/'cache',folder/spec['file'])
        require(digest(path)==spec['sha256'],'Changed cache')
        data=load_file(str(path),device='cpu')
        banks[group].append((i,data))
    train={row['sha256'] for row in study['split']['train']}
    for group in ('validation','test','evaluation'):
        require(not train.intersection(row['sha256'] for row in study['split'][group]),'Data leakage')
    require(all(banks.values()),'Missing data')
    return banks,cache['text']


def batch(record,sigma,seed):
    ref,target=record['pair'].to('cuda').split(1)
    weights=record['weight'].to('cuda')
    if 'importance' in record:
        weights=weights*record['importance'].to(weights)
        weights=weights/weights.mean()
    g=torch.Generator('cuda').manual_seed(seed)
    noise=torch.randn(target.shape,dtype=torch.float32,device='cuda',generator=g)
    mixed=(1-sigma)*target+sigma*noise
    time_input=torch.tensor([sigma],device='cuda',dtype=torch.float32)
    return mixed.bfloat16(),ref.bfloat16(),time_input,noise-target,weights


def objective(pred,target,w):
    return ((pred.float()-target).square().mean(dim=1,keepdim=True)*w).mean()


def colour_basis(job,bank):
    """Approximate two chroma directions of this VAE. Use only the training subset."""
    import numpy as np
    from PIL import Image
    dataset=read(job/'set.json')['pairs']
    inputs=[]
    labels=[]
    for i,data in bank:
        row=dataset[i]
        require(row['group']=='train','Only training colours allowed')
        path=local(job,ROOT/row['target']['file'])
        require(digest(path)==row['target']['sha256'],'Changed colour crop')
        with Image.open(path) as im:
            rgb=np.asarray(im).astype('f')
        h,w=rgb.shape[:2]
        red,green,blue=torch.from_numpy(rgb.reshape(h//16,16,w//16,16,3).mean(axis=(1,3))).unbind(2)
        labels.append(torch.stack([red-green,(red+green)*.5-blue],dim=-1).reshape(-1,2))
        z=data['pair']
        inputs.append((z[1]-z[0]).flatten(1).T)
    x,y=torch.cat(inputs).double(),torch.cat(labels).double()
    coef=torch.linalg.solve(x.T@x+torch.eye(x.shape[1])*.003*len(x),x.T@y)
    require(torch.isfinite(coef).all(),'Invalid colour projection')
    return (coef.float()/32.).to('cuda')


def colour_penalty(guided,target,weights,sigma,basis):
    # Error of predicted clean latent in red-green and yellow-blue directions.
    residual=(guided.float()-target).movedim(1,-1)@basis
    residual=residual*sigma.view(-1,1,1,1)
    penalty=torch.sqrt(.09+residual.square())-.3
    return (penalty.mean(dim=-1)*weights[:,0]).mean()


def initialize(job,name,bank,rank,first):
    src=local(job/'training',name)
    doc=read(src/'selection.json')
    parent=read(src/'run.json')
    require(not doc['smoke'] and doc['run']==fingerprint(parent) and
            parent['cache']==digest(job/'cache/cache.json') and
            parent['args']['rank']==rank and parent['args']['first']==first,'Different parent study')
    proof=doc['winner']['proof']
    require(proof['run']==doc['run'],'Incorrect parent')
    tables=net.load_lora(local(src,Path(proof['file'])),proof)
    return apply_initial(bank,tables,proof)


def apply_initial(bank,tables,proof):
    require(len(tables)==len(bank),'Incorrect number of parent layers')
    with torch.no_grad():
        for i,k,a,b in tables:
            delta=bank[net.module_id(i,k)]
            delta.down.copy_(a)
            delta.up.copy_(b)
    return proof


def initialize_profile(job,name,bank,rank,first):
    """A new sampling plan may not change the actual source split or import other authors."""
    from moss_author_keep import verify
    directory=local(ROOT/'models/moss-author',name)
    meta,tables=verify(directory)
    study=read(job/'set.json')
    require(study['pinned']['sha256']==digest(directory/'author.json') and
            study['parent']['sha256']==digest(directory/'set.json') and
            study['split']==read(directory/'set.json')['split'],'Unrelated parent or holdout changed')
    args=read(directory/'run.json')['args']
    require(rank==args['rank'] and first==args['first'],'Different adapter layout')
    return apply_initial(bank,tables,meta['proof'])


def train(job,opts):
    start=time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(opts.seed)
    rng=random.Random(opts.seed)
    net.verify_config(opts.rank,opts.first)
    require(0<opts.steps<=1000 and 1e-6<=opts.lr<=5e-4 and opts.every>=1,'Training limits')
    banks,known=get_cache(job)
    key=key_for(ROOT,torch)
    cached=read_cache(ROOT/'Logs/moss-prompts',key,torch)
    require(cached and cached[1]==known,'Prompt cache mismatch')
    text=cached[0][0][0][0].to('cuda',dtype=torch.bfloat16).clone()
    negative=cached[0][1][0][0].to('cuda',dtype=torch.bfloat16).clone()
    require(0<=opts.tone<=.5,'Chroma loss outside pilot range')
    require(not (opts.init and opts.profile) and
            ((opts.head and 0<opts.palette<=.4 and not opts.tone) or (not opts.head and not opts.palette)),
            'Choose one initial adapter and one colour loss')
    basis=colour_basis(job,banks['train']) if opts.tone else None
    decoder=None
    if opts.head:
        from mip import moss_colour_head as ch
        folder=local(job,opts.head)
        head_record=read(folder/'head.json')
        ch.attach(ROOT,job,read(job/'set.json'),banks)
        decoder=ch.restore(folder,head_record,digest(job/'cache/cache.json')).to('cuda')
        require(head_record['validation']<4.5,'Chroma decoder not accurate enough for training')
    schedule=None
    paired=getattr(opts,'paired',False)
    trajectory=getattr(opts,'trajectory',None)
    if trajectory:
        import comfy.samplers
        import comfy.sample
        import comfy.k_diffusion.sampling as sampling
        from mip import moss_author_trajectory as trace
        require(opts.init and decoder is not None and not paired and not opts.gamut,
                'Solver study needs parent weights, decoder and a single objective')
        code=[digest(Path(m.__file__)) for m in (sampling,comfy.sample,comfy.samplers,net,net.moss_resident)]
        schedule,states,trace_doc=trace.prepare(ROOT,job,local(job,trajectory),banks['train'],opts,known,
                                               digest(job/'cache/cache.json'),code)
    elif paired:
        from mip import moss_author_paired as pair
        require(opts.init and decoder is not None and not opts.gamut,
                'Paired view needs an existing adapter on this study and a calibrated decoder')
        schedule=pair.rounds(read(job/'set.json'),banks['train'],opts.steps,opts.seed)
    elif getattr(opts,'gamut',False):
        from mip import moss_author_gamut as gamut
        require(decoder is not None,'Matched palette requires the calibrated decoder')
        dataset=read(job/'set.json')
        schedule=gamut.rounds(dataset,banks['train'],opts.steps,opts.seed)
        gamut.attach(decoder,banks)
    dest=local(job/'training',opts.name)
    dest.mkdir(exist_ok=False,parents=True)
    spec=dict(cache=digest(job/'cache/cache.json'),script=digest(Path(__file__)),model=digest(Path(net.__file__)),
              base=net.moss_resident.BASE,colourist=net.moss_resident.ADAPTER,backend=str(torch.__version__),
              device=torch.cuda.get_device_name(0),train=len(banks['train']),val=len(banks['validation']),
              args={k:v for k,v in vars(opts).items() if k not in ('job','name','init','profile','head','trajectory')})
    if decoder is not None:
        spec['head']=dict(code=head_record['code'],sha256=head_record['hash'],proof=digest(folder/'head.json'))
    if trajectory:
        spec['trajectory']=trace_doc
    elif paired:
        spec['paired']=dict(code=digest(Path(pair.__file__)),schema=pair.VERSION,
                            weight=pair.STRENGTH,schedule=schedule)
    elif schedule:
        spec['gamut']=dict(code=digest(Path(gamut.__file__)),schema=gamut.VERSION,schedule=schedule)
    print('loading',spec,flush=True)
    dit=net.trainable_base(ROOT)
    mm.in_training=True
    bank,handles=net.attach(dit,opts.first,opts.rank)
    require(not any(p.requires_grad for p in dit.parameters()),'Unexpected trainable base')
    print('trainable',sum(p.numel() for p in bank.parameters()),'frozen',sum(p.numel() for p in dit.parameters()),flush=True)
    optimizer=torch.optim.AdamW(bank.parameters(),lr=opts.lr,betas=(.9,.99),weight_decay=.01)
    def predict(sample):
        x,ref,t,_,_=sample
        return net.forward(dit,x,t,text,ref,opts.first)
    @torch.no_grad()
    def observe(data,choice,step):
        alt=batch(data,choice['observer'],opts.seed+10000+step)
        x,ref,t,_,_=alt
        pos=predict(alt)
        neg=net.forward(dit,x,t,negative,ref,opts.first,skip=22)
        z=x.float()-t.view(-1,1,1,1)*(3*pos.float()-2*neg.float())
        return decoder(z),data['chroma'],choice
    def loss_for(sample,data,observer=None,stats=None):
        x,ref,t,target,w=sample
        pos=predict(sample)
        fit=objective(pos,target,w)
        if basis is None and decoder is None:
            return fit
        neg=net.forward(dit,x,t,negative,ref,opts.first,skip=22)
        guided=3*pos.float()-2*neg.float()
        if trajectory and stats is not None:
            return trace.penalty(decoder,guided,sample,data,opts.palette,stats)
        if schedule and not paired and not trajectory:
            return fit+opts.palette*gamut.penalty(decoder,guided,x,t,data,w)
        if decoder is not None:
            loss=fit+opts.palette*ch.penalty(decoder,guided,x,t,data['chroma'],w)
            if observer is not None:
                pred=decoder(x.float()-t.view(-1,1,1,1)*guided)
                peer,reference,choice=observer
                extra,report=pair.consistency(pred,data['chroma'],peer,reference,w,choice)
                stats.update(other=choice['other'],**report)
                loss=loss+pair.STRENGTH*extra
            return loss
        return fit+opts.tone*colour_penalty(guided,target,w,t,basis)
    with torch.no_grad():
        sample=batch(banks['train'][0][1],.72,opts.seed)
        x,ref,t,_,_=sample
        official=dit(x,t,text,ref_latents=[ref])
        deviation=(predict(sample)-official).float().abs().mean().item()
        print('zero LoRA vs installed reference mean abs',deviation,flush=True)
        require(deviation<.002,'Training path disagrees with MOSS')
        if basis is not None or decoder is not None:
            bypass=lambda args,extra:dict(img=args['img'])
            patches={'patches_replace':{'dit':{('single_block',22):bypass}}}
            actual=dit(x,t,negative,ref_latents=[ref],transformer_options=patches)
            branch=net.forward(dit,x,t,negative,ref,opts.first,skip=22)
            error=float((actual-branch).float().abs().mean())
            print('negative deviation',error,flush=True)
            require(error<.002,'Negative branch mismatch')
        del official,sample,x,ref,t
    if opts.init:
        spec['initial']=initialize(job,opts.init,bank,opts.rank,opts.first)
    if trajectory:
        require(spec['initial']==spec['trajectory']['teacher'],'Solver trace belongs to another parent')
    if opts.profile:
        spec['initial']=initialize_profile(job,opts.profile,bank,opts.rank,opts.first)
    save(dest/'run.json',spec)
    run=fingerprint(spec)
    def validate(step):
        vals=[]
        with torch.no_grad():
            for i,data in banks['validation'][:1 if opts.smoke else None]:
                for t in ((.8,) if opts.smoke else (.6,.92)):
                    sample=batch(data,t,opts.seed+5000+i)
                    vals.append(float(loss_for(sample,data)))
        return dict(step=step,error=sum(vals)/len(vals),errors=vals)
    def log(row):
        row.update(peak_mib=torch.cuda.max_memory_allocated()//2**20,elapsed=round(time.monotonic()-start,2))
        with (dest/'history.jsonl').open('a',encoding='utf8') as file:
            file.write(json.dumps(row,allow_nan=False)+'\n')
        if 'error' in row or row['step']<=2 or row['step']%10==0:
            print({k:v for k,v in row.items() if k!='errors'},flush=True)
    base=validate(0)
    log(base)
    order=[]
    lookup=dict(banks['train']) if schedule else None
    saves=[]
    for step in range(1,opts.steps+1):
        if (job/'STOP').exists():
            print('Stopped',flush=True)
            return
        if schedule:
            choice=schedule[step-1]
            i=choice['index']
            data=lookup[i]
            sigma=choice['sigma']
        else:
            if not order:
                order=list(banks['train'])
                rng.shuffle(order)
            i,data=order.pop()
            sigma=max(.12,min(.985,1/(1+math.exp(-rng.gauss(.84,1.12)))))
        sample=trace.batch(data,states[i],choice['slot']) if trajectory else batch(data,sigma,opts.seed+step)
        optimizer.zero_grad(set_to_none=True)
        lr=opts.lr*min(1.,step/min(10,max(1,opts.steps//10)))*(.7+.3*math.cos(math.pi*step/opts.steps))
        optimizer.param_groups[0]['lr']=lr
        stats={}
        observer=observe(lookup[choice['other']],choice,step) if paired else None
        loss=loss_for(sample,data,observer,stats)
        loss.backward()
        if step==1:
            require(all(p.grad is not None for p in bank.parameters()),'Missing gradients')
            require(all(float(d.up.grad.abs().max())>0 for d in bank.values()),'Disconnected projection')
        norm=float(torch.nn.utils.clip_grad_norm_(bank.parameters(),.5,error_if_nonfinite=True))
        require(norm>0,'No LoRA gradient')
        optimizer.step()
        log(dict(step=step,index=i,loss=float(loss.detach()),sigma=sigma,lr=lr,grad_norm=norm,**stats))
        del sample,loss,observer
        if step%opts.every==0 or step==opts.steps:
            metrics=validate(step)
            log(metrics)
            proof=net.save_lora(dest/f'author-{step:04d}.safetensors',bank,opts.first,opts.rank,run,step)
            net.load_lora(dest/proof['file'],proof)
            entry=dict(proof=proof,metrics=metrics,relative=metrics['error']/base['error'])
            save(dest/f'step-{step}.json',entry)
            saves.append(entry)
    for h in handles:
        h.remove()
    winner=min(saves,key=lambda r:r['relative'])
    save(dest/'selection.json',dict(run=run,base=base,winner=winner,all=saves,smoke=opts.smoke))
    print('winner',winner['proof']['step'],'ratio',winner['relative'],'seconds',round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('name',type=Path)
    cli.add_argument('--steps',type=int,default=136)
    cli.add_argument('--every',type=int,default=34)
    cli.add_argument('--rank',type=int,default=8)
    cli.add_argument('--first',type=int,default=8)
    cli.add_argument('--lr',type=float,default=1.6e-4)
    cli.add_argument('--seed',type=int,default=28971)
    cli.add_argument('--tone',type=float,default=0.)
    cli.add_argument('--init',type=Path)
    cli.add_argument('--profile',type=Path)
    cli.add_argument('--head',type=Path)
    cli.add_argument('--palette',type=float,default=0.)
    cli.add_argument('--gamut',action='store_true',help='Balance original pages and calibrate hue supervision')
    cli.add_argument('--paired',action='store_true',help='Mine colour mistakes across registered training views')
    cli.add_argument('--trajectory',type=Path,help='Distil colour residuals on captured parent solver states')
    cli.add_argument('--smoke',action='store_true')
    args=cli.parse_args()
    with local_gpu_job(ROOT):
        train(local(ROOT/'Logs',args.job),args)
