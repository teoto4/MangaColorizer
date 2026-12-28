"""Independent head features for checking weak identity transfers on the original monochrome pages."""
import argparse
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from studio_anima import torch,Image,np
from mip.runtime import local,digest,local_gpu_job
from mip.moss_author import require
from moss_cloth_encode import dino_model,verify_backbone,read,save


@torch.inference_mode()
def measure(batch,model):
    a=np.stack(batch).astype('f')/255.
    a=(a[:,:,:,None]-np.float32([.485,.456,.406]))/np.float32([.229,.224,.225])
    tensor=torch.from_numpy(a.transpose(0,3,1,2).copy()).to('cuda')
    paired=torch.cat((tensor,tensor.flip(3)),0)
    states=model(pixel_values=paired,output_hidden_states=True)
    normal=lambda t:torch.nn.functional.normalize(t.float(),dim=-1)
    both=lambda x:normal(sum(normal(x).chunk(2)))
    layers=[]
    for level in (8,11,12):
        layer=states.hidden_states[level]
        tokens=normal(layer[:,1:]).reshape(len(layer),16,16,-1)
        layers.extend((both(layer[:,0]),both(tokens.mean((1,2))),both(tokens[:,1:9,2:14].mean((1,2)))))
    return torch.stack(layers,1).cpu().numpy().astype(np.float16)


def collect(job,maps,owners,out):
    torch.set_num_threads(4)
    start=time.monotonic()
    fields=read(maps/'plan.json')['inputs']
    inputs=read(owners/'setup.json')
    require(inputs['scans']==digest(maps/'plan.json'),'Different scan list')
    key=digest(owners/'setup.json')
    meta=dict(maps=inputs['scans'],owners=key,tool=digest(Path(__file__)),encoder=verify_backbone('dino'))
    file=out/'heads.npz'
    if (out/'setup.json').exists():
        old=read(out/'setup.json')
        require(old['info']==meta and old['cache']==digest(file),'Unrelated portraits')
        print('Reuse',len(old['ids']))
        return
    model=dino_model()
    crops,keys,features=[],[],[]
    for i in inputs['inputs']:
        if (job/'STOP').exists():
            return
        path=owners/f'{i:04d}.json'
        row=read(path)
        require(row['setup']==key and row['index']==i and row['sha256']==digest(path.with_suffix('.npz')),
                'Invalid ownership data')
        if not row['heads']:
            continue
        src=local(ROOT/'input',Path(fields[i]['file']))
        require(digest(src)==fields[i]['sha256'],'Changed input')
        with Image.open(src) as fp:
            g=fp.convert('RGB').convert('L')
        for index,h in enumerate(row['heads']):
            l,t,r,b=h['head']
            if min(r-l,b-t)<30 or h['score']<.35:
                continue
            pad=max(2,round(.055*max(r-l,b-t)))
            left,top,right,bottom=max(0,l-pad),max(0,t-pad),min(g.width,r+pad),min(g.height,b+pad)
            crop=g.crop((left,top,right,bottom)).resize((224,224),Image.Resampling.BICUBIC)
            crops.append(np.asarray(crop))
            keys.append([i,index,h['figure'],row['sha256']])
            if len(crops)==24:
                features.append(measure(crops,model))
                crops.clear()
    if crops:
        features.append(measure(crops,model))
    out.mkdir(exist_ok=False)
    with file.open('xb') as f:
        np.savez(f,descriptors=np.concatenate(features))
    save(out/'setup.json',dict(info=meta,cache=digest(file),ids=keys,
                              elapsed=round(time.monotonic()-start,1),
                              peak=torch.cuda.max_memory_allocated()//2**20))
    print(len(keys),round(time.monotonic()-start,1))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('job','maps','owners','output'):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    base=local(ROOT/'Logs',args.job)
    with local_gpu_job(ROOT):
        collect(base,local(base,args.maps),local(base,args.owners),local(base,args.output))
