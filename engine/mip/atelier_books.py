"""Work-scoped, additive identity studies over a frozen CharRef editor."""
import json
import math
from pathlib import Path
from . import atelier_adapter, atelier_charref as cr
from .atelier_charref import require
from .runtime import digest,fingerprint,local

FORMAT = 'atelier-charref-v2-residual-1'


def library(root,spec):
    name = spec.get('library','input')
    require(name in ('input','study'))
    return root if name=='input' else local(root/'Logs/atelier',Path('study-sources'))


def read(path):
    return json.loads(path.read_bytes())


def examples(root,data):
    base = library(root,data)
    rows = list(atelier_adapter.samples(base,data))
    refs = data['references']
    pairs = data['pairs']
    require(1<=len(refs)<=16 and set(pairs)=={r['id'] for r,_,_ in rows} and set(pairs.values())==set(refs))
    require(len(data['holdout'])==len(set(data['holdout'])))
    pictures = {cr.label(k):cr.picture(base,data['book'],v,data['holdout']) for k,v in refs.items()}
    for row,_,_ in rows:
        other = refs[pairs[row['id']]]
        require(other['sha256']!=row['sha256'],'Use a reference from another page')
    return rows,pictures


def parameters(steps,every,first,rank,lr,seed):
    require(all(type(i) is int for i in (steps,every,first,rank,seed)) and
            1<=every<=steps<=300 and 8<=first<=36 and rank in (4,8,16) and
            type(lr) in (float,int) and 1e-6<=lr<=.0002 and 0<=seed<2**31)
    return dict(steps=steps,every=every,first=first,rank=rank,lr=lr,seed=seed)


def code(root):
    paths = ['engine/mip/'+k+'.py' for k in ('atelier_books','atelier_adapter','atelier_charref',
                                             'moss_resident','moss_author')]
    paths += ['tools/atelier_pair_train.py','tools/atelier_train_moss.py',
              'engine/studio_runtime/comfy/comfy/ldm/moss_image/model.py']
    return {p:digest(root/p) for p in paths}


def recipe(root,data,options,version,device):
    return dict(format=FORMAT,base=cr.BASE,parent=cr.PARENT,dataset=data,weights=cr.WEIGHTS,
                torch_version=version,gpu=device,code=code(root),**parameters(**options))


def cache(root,plan):
    # Captions, page hashes, boxes, pairing and all training parameters participate.
    return local(root/'Logs/atelier',Path('adapt-'+fingerprint(plan)))


def completed(folder,plan):
    require(read(folder/'train.json')==plan)
    report = read(folder/'epochs.json')
    require(report['run']==fingerprint(plan) and report['finished'])
    shots = report['snapshots']
    expected = sorted(set(range(plan['every'],plan['steps']+1,plan['every']))|{plan['steps']})
    require([s['step'] for s in shots]==expected)
    for s in shots:
        require(s['file']==f"step-{s['step']:04d}.safetensors" and
                digest(local(folder,Path(s['file'])))==s['sha256'],'Inconsistent training snapshot')
    return shots


def validate_child(root,request):
    spec = request['child']
    strength = spec['strength']
    require(type(strength) in (int,float) and math.isfinite(strength) and 0<strength<=1.25)
    folder = local(root/'Logs/atelier',Path(spec['folder']))
    plan = read(folder/'train.json')
    data = plan['dataset']
    conf = {k:plan[k] for k in ('steps','every','first','rank','lr','seed')}
    expected = recipe(root,data,conf,plan['torch_version'],plan['gpu'])
    require(folder==cache(root,expected) and plan==expected and data['book']==request['book'] and
            library(root,data)==library(root,request) and set(request['holdout'])==set(data['holdout']),
            'Book, software, parent, or holdout changed')
    examples(root,data)
    matches = [s for s in completed(folder,plan) if s['step']==spec['step'] and s['sha256']==spec['sha256']]
    require(len(matches)==1)
    shot = matches[0]
    return dict(run=fingerprint(plan),file=folder.name+'/'+shot['file'],step=shot['step'],
                sha256=shot['sha256'],first=plan['first'],rank=plan['rank'],strength=strength)


def apply(dit,root,spec):
    from . import moss_author as net
    import torch
    from safetensors import safe_open
    src = local(root/'Logs/atelier',Path(spec['file']))
    require(src.suffix=='.safetensors' and src.stat().st_size<200*1024**2 and digest(src)==spec['sha256'])
    parts,keys = [],set()
    with safe_open(str(src),framework='pt',device='cpu') as weights:
        meta = weights.metadata()
        require(meta['format']==FORMAT and meta['base']==cr.BASE and
                all(meta[k]==str(spec[k]) for k in ('first','rank','step','run')))
        for i,name,key,ashape,bshape in net.layout(spec['first'],spec['rank']):
            ka,kb = key+'.lora_A.weight',key+'.lora_B.weight'
            a,b = weights.get_tensor(ka),weights.get_tensor(kb)
            require(a.shape==ashape and b.shape==bshape and a.dtype==b.dtype==torch.float32 and
                    torch.isfinite(a).all() and torch.isfinite(b).all())
            keys.update([ka,kb])
            parts.append((i,name,a,b))
        require(keys==set(weights.keys()))
    require(net.fold(dit,parts,spec['strength'])==len(parts))
