"""Training-only small decoder of VAE cell chroma. No sampling or test set fitting."""
from collections import defaultdict
from pathlib import Path
import math
import random

import torch
from torch import nn
import numpy as np
from safetensors.torch import load_file,save_file
from .moss_author import require
from .runtime import digest,local

VERSION='moss-lab-head-1'
SCALE=16.


def head():
    return nn.Sequential(nn.Conv2d(128,64,3,padding=1),nn.SiLU(),
                         nn.Conv2d(64,32,1),nn.SiLU(),nn.Conv2d(32,2,1))


def attach(root,job,study,bank):
    """Use only the targets and masks of the verified training and validation partition."""
    doc=study['matrix']
    src=local(job,root/doc['file'])
    require(digest(src)==doc['sha256'],'Changed chroma cells')
    indices={i for rows in bank.values() for i,_ in rows}
    train={i for i,_ in bank['train']}
    with np.load(src,allow_pickle=False) as arrays:
        require(set(arrays)=={str(i) for i in indices}|{'w'+str(i) for i in train},
                'Extraneous chroma data')
        for k,rows in bank.items():
            for i,data in rows:
                require(study['pairs'][i]['group']==k and k in ('train','validation'),'Bad head split')
                lab=arrays[str(i)]
                shape=data['pair'].shape[2:]
                require(lab.shape==(3,*shape) and lab.dtype==np.float32 and np.isfinite(lab).all(),
                        'Invalid chroma target')
                data['chroma']=torch.from_numpy(lab[1:])[None]/SCALE
                if k=='train':
                    values=arrays['w'+str(i)]
                    require(tuple(values.shape)==shape and np.isfinite(values).all() and
                            np.min(values)>=.5 and np.max(values)<=2.,'Invalid material weights')
                    data['importance']=torch.from_numpy(values)[None,None]


def fit(bank,seed,epochs):
    require(1<=epochs<=64 and len(bank['train'])>0,'Invalid colour fit')
    rng=random.Random(seed)
    torch.manual_seed(seed)
    model=head().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.012)
    buckets=defaultdict(list)
    for i,rec in bank['train']:
        require(rec['chroma'].shape[-2:]==rec['pair'].shape[-2:],'Incompatible grid')
        buckets[rec['pair'].shape[-2:]].append(rec)
    history=[]
    best=None
    for epoch in range(epochs):
        batches=[]
        for rows in buckets.values():
            rng.shuffle(rows)
            batches.extend(rows[j:j+4] for j in range(0,len(rows),4))
        rng.shuffle(batches)
        model.train()
        train=[]
        opt.param_groups[0]['lr']=.002*(.19+.81*min(1,(epochs-epoch)/(.42*epochs)))
        for group in batches:
            x=torch.stack([r['pair'][1] for r in group]).contiguous(memory_format=torch.channels_last)
            y=torch.cat([r['chroma'] for r in group])
            # Slight input noise keeps gradients usable on a predicted, imperfect z0.
            pred=model(x+torch.randn_like(x)*.065)
            error=(pred-y).square().sum(1)
            loss=(error+.003).sqrt().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            train.append(float(error.detach().sqrt().mean())*SCALE)
        model.eval()
        with torch.no_grad():
            validation=[]
            for i,rec in bank['validation']:
                v=model(rec['pair'][1:2])
                validation.append(float((v-rec['chroma']).norm(dim=1).mean())*SCALE)
        value=float(np.mean(validation))
        require(math.isfinite(value),'Unstable chroma decoder')
        history.append(dict(epoch=epoch+1,training=float(np.mean(train)),validation=value))
        if best is None or value<best[0]:
            best=(value,epoch+1,{k:t.detach().contiguous().clone() for k,t in model.state_dict().items()})
    return best,history


def store(home,bank,seed,epochs,cache):
    home.mkdir(exist_ok=False)
    (value,epoch,weights),history=fit(bank,seed,epochs)
    path=home/'head.safetensors'
    save_file(weights,str(path))
    return dict(schema=VERSION,cache=cache,seed=seed,epochs=epochs,best=epoch,validation=value,
                history=history,code=digest(Path(__file__)),hash=digest(path))


def restore(home,proof,cache):
    path=home/'head.safetensors'
    require(proof['schema']==VERSION and proof['cache']==cache and
            proof['code']==digest(Path(__file__)) and proof['hash']==digest(path),
            'Wrong colour head')
    params=load_file(str(path),device='cpu')
    require(all(torch.isfinite(p).all() for p in params.values()),'Non-finite decoder')
    model=head()
    model.load_state_dict(params,strict=True)
    return model.eval().requires_grad_(False)


def penalty(model,guided,x,t,target,weight):
    """Forecast clean latent with actual guidance. Penalize hue, magnitude and regional drift."""
    z=x.float()-t.view(-1,1,1,1)*guided.float()
    prediction=model(z)
    truth=target.to(z)
    # Pseudo-Huber suppresses the influence of a badly corrupted high-noise cell.
    def robust(v):
        return torch.sqrt(v+.0225)-.15
    delta=prediction-truth
    distance=robust(delta.square().sum(dim=1,keepdim=True))
    chroma=robust((prediction.norm(dim=1,keepdim=True)-truth.norm(dim=1,keepdim=True)).square())
    low=nn.functional.avg_pool2d(delta,4,stride=3,ceil_mode=True)
    coarse=robust(low.square().sum(dim=1)).mean()
    return (.65*distance*weight+.18*chroma*weight).mean()+.17*coarse
