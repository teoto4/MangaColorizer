"""Train only on recorded denoising states of the parent adapter, never held-out pages."""
import json
from pathlib import Path
import random

import torch
from safetensors.torch import load_file

from .moss_author import require
from .runtime import digest,local

VERSION='moss-author-trajectory-1'
STEPS=(5,12,17,21,24,27,29)


def validate_record(state,shape):
    require(set(state)=={'x','clean','sigma'} and
            state['x'].shape==state['clean'].shape==(len(STEPS),128,*shape) and
            state['sigma'].shape==(len(STEPS),),'Invalid solver state grid')
    require(all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in state.values()),
            'Non-finite or quantized trajectory')
    t=state['sigma']
    require(1>t[0]>.94 and (t[:-1]>t[1:]).all() and .1<t[-1]<.2,'Invalid noise schedule')


def select(study,bank,indices,steps,seed,smoke):
    train={row['sha256'] for row in study['split']['train']}
    for part in ('validation','test','evaluation'):
        require(train.isdisjoint(p['sha256'] for p in study['split'][part]),'Holdout leak')
    sources=set()
    for i in indices:
        require(type(i) is int and i in bank,'Unknown training key')
        item=study['pairs'][i]
        require(item['group']=='train' and item['source'] in study['split']['train'],'Held-out view')
        sources.add(item['source']['sha256'])
    require(sources==train and len(sources)==len(indices) and len(indices)>=6,'Need one view per original')
    n=len(indices)
    require((smoke and 1<=steps<=n) or (not smoke and steps in (n,2*n,3*n)),
            'Incomplete or excessive training epochs')
    rng=random.Random(seed)
    result=[]
    # Interleave the colour decision and its first refinement. Vary order per epoch.
    for epoch in range(3):
        order=list(range(n))
        rng.shuffle(order)
        for k in order:
            result.append(dict(index=indices[k],slot=((k+epoch)%2 if epoch<2 else 2)))
    return result[:steps]


def prepare(root,job,src,bank,opts,known,cache,code):
    def read(name):
        return json.loads(local(src,Path(name)).read_bytes())
    doc=read('setup.json')
    setup=digest(src/'setup.json')
    require(doc['schema']=='moss-teacher-trajectory-1' and doc['text']==known and doc['cache']==cache
            and doc['steps']==list(STEPS) and doc['sampler']=='er_sde' and doc['iterations']==30
            and doc['cfg']==3. and doc['seed']==7 and doc['code']==code
            and doc['torch']==str(torch.__version__)
            and doc['capture']==digest(root/'tools/moss_author_teacher.py'),'Unverified solver setup')
    study=json.loads((job/'set.json').read_bytes())
    lookup=dict(bank)
    schedule=select(study,lookup,doc['indices'],opts.steps,opts.seed,opts.smoke)
    states={}
    files=[]
    for i in doc['indices']:
        receipt=read(f'{i}.json')
        path=local(src,Path(f'{i}.safetensors'))
        require(receipt['index']==i and receipt['setup']==setup and receipt['state']==digest(path)
                and receipt['source']==study['pairs'][i]['source']['sha256'],'Changed solver trace')
        data=load_file(str(path),device='cpu')
        validate_record(data,lookup[i]['pair'].shape[2:])
        if states:
            require(torch.equal(next(iter(states.values()))['sigma'],data['sigma']),'Different sigmas')
        states[i]=data
        files.append(receipt['state'])
    for item in schedule:
        k=item['slot']
        item.update(sigma=float(states[item['index']]['sigma'][k]),iteration=STEPS[k])
    proof=dict(code=digest(Path(__file__)),schema=VERSION,setup=setup,files=files,
               teacher=doc['adapter'],schedule=schedule)
    return schedule,states,proof


def batch(record,state,slot,device='cuda'):
    x=state['x'][slot:slot+1].to(device)
    clean=state['clean'][slot:slot+1].to(device)
    t=state['sigma'][slot:slot+1].to(device)
    w=record['weight'].to(device)*record['importance'].to(device)
    return x.bfloat16(),record['pair'][:1].to(device).bfloat16(),t,clean,w/w.mean()


def residual(pred,parent,target,w):
    """Bound the colour correction. Do not solve uncertain hue by making saturated objects grey."""
    mag=lambda v: torch.linalg.vector_norm(v,dim=1,keepdim=True)
    ct,cp=mag(target),mag(parent)
    valid=((ct-.18)/.5).clamp(0,1)
    # A local hue must agree with the colour print. Never request globally stronger saturation.
    direction=target/ct.clamp_min(.08)
    delta=target-parent
    gap=mag(delta)
    change=delta*(.68/gap.clamp_min(.68))
    goal=parent+change
    diff=pred-goal
    error=(.05+mag(diff).square()).sqrt()-.05**.5
    projection=(diff*direction).sum(1,keepdim=True)
    shortfall=torch.relu(-projection)
    hue=(parent*direction).sum(1,keepdim=True)/cp.clamp_min(.1)
    # Penalize desaturation only up to the weaker of print and teacher on aligned hues.
    floor=torch.minimum(ct,cp)
    fade=torch.relu(floor-mag(pred))*(hue-.25).clamp_min(0)
    weights=w*(.21+valid*.79)
    loss=((error+valid*(.65*shortfall.square()+.8*fade))*weights).sum()/weights.sum().clamp_min(.01)
    return loss


def penalty(decoder,guided,sample,data,gain,stats):
    x,_,t,clean,w=sample
    predicted=x.float()-t.view(-1,1,1,1)*guided
    anchor=((predicted-clean).square().mean(dim=1,keepdim=True)*w).mean()
    target=data['chroma'].to(predicted)
    base=decoder(clean)
    colour=decoder(predicted)
    extra=residual(colour,base,target,w)
    stats.update(anchor=float(anchor.detach()),colour=float(extra.detach()),
                 ab=float((colour.detach()-target).norm(dim=1).mean()*16),
                 parent_ab=float((base-target).norm(dim=1).mean()*16))
    return anchor+gain*extra
