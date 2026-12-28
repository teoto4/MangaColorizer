"""Isolated test of scalar LoRA strength over the MOSS denoising timeline."""
from contextlib import contextmanager
import math
from unittest.mock import patch

import torch
from torch.nn.functional import linear
from .moss_author import require

VERSION='moss-author-phases-1'
N=30


def schedule(name):
    """Keep the original reference features fixed throughout. Only the denoiser moves."""
    if name not in ('early','late','strong-early'):
        raise ValueError('Unknown phase')
    def rate(i):
        if name=='late':
            z=max(0.,min(1.,(i-13)/10))
            return 1.-.52*.5*(1-math.cos(math.pi*z))
        z=max(0.,min(1.,(i-5)/10))
        return 1.+(.24 if name=='strong-early' else -.44)*.5*(1+math.cos(math.pi*z))
    return [round(rate(i),6) for i in range(N)]


class Phase:
    """An additive low-rank residual relative to the installed, already folded bf16 parent."""
    def __init__(self,tables,name):
        self.tables=tables
        self.rates=schedule(name)
        self.step=0
        self.records=[]
        self.calls=[0]*len(tables)
        self.bound=False

    def observe(self,state):
        i=int(state['i'])
        require(i==self.step and i<N and min(self.calls)>0,'Unobserved or repeated denoising step')
        self.records.append(dict(step=i,sigma=float(state['sigma']),rate=self.rates[i],
                                 branches=[min(self.calls),max(self.calls)]))
        self.calls=[0]*len(self.tables)
        self.step+=1

    @contextmanager
    def attach(self,dit):
        require(not self.bound and self.step==0 and getattr(dit,'_author_folded',False) and
                self.tables and len({(i,key) for i,key,_,_ in self.tables})==len(self.tables),
                'A fresh controller and a folded private model are required')
        handles=[]
        self.bound=True
        try:
            for j,(idx,key,a,b) in enumerate(self.tables):
                layer=dit.layers[idx].proj[key]
                require(layer.weight.shape==(b.shape[0],a.shape[1]) and a.shape[0]==b.shape[1],
                        'Unexpected projection')
                def hook(module,args,out,down=a.to(layer.weight),up=b.to(layer.weight),slot=j):
                    require(self.step<N and not torch.is_grad_enabled(),'Hook outside inference')
                    self.calls[slot]+=1
                    delta=self.rates[self.step]-1.
                    if delta:
                        x=args[0]
                        return out.add(linear(linear(x,down),up),alpha=delta)
                    return out
                handles.append(layer.register_forward_hook(hook))
            yield
        finally:
            for hook in handles:
                hook.remove()
            self.bound=False

    @contextmanager
    def run(self,sampler):
        original=sampler.sample_er_sde
        def call(model,x,sigmas,*args,**kwargs):
            require(len(sigmas)==N+1 and not args,'Different sampler path')
            parent=kwargs.get('callback')
            def inspect(state):
                self.observe(state)
                if parent:
                    parent(state)
            kwargs['callback']=inspect
            dit=model.inner_model.model_patcher.model.diffusion_model
            with self.attach(dit):
                return original(model,x,sigmas,**kwargs)
        with patch.object(sampler,'sample_er_sde',call):
            yield
        require(self.step==N and len(self.records)==N,'Incomplete denoising path')
