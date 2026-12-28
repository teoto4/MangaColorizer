"""Score immutable DINO-42 fields against a frozen two-view material classifier."""
import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import moss_material_views as views
from moss_material_views import base,ROOT,torch,np,local,digest,local_gpu_job,require
from mip import material_scales as ms,wardrobe as w


def field(model,image,weights):
    """Project after interpolation on each view. Never resize the original for colour transfer."""
    width,height=image.size
    gw,gh=ms.grid_size(image.size)
    x,y=np.meshgrid((.5+np.arange(gw,dtype='f'))*(width/gw),(.5+np.arange(gh,dtype='f'))*(height/gh))
    out={}
    for mode in ms.ARCHIVE_KEYS:
        value=np.zeros((gh,gw,4),dtype='f')
        total=np.zeros((gh,gw),dtype='f')
        for rect,features in views.observations(model,image,mode):
            l,t,r,b=rect
            weight=ms.weight_xy(x,y,image.size,rect)
            keep=weight>0
            xy=np.column_stack(((x[keep]-l)*(2/(r-l))-1,(y[keep]-t)*(2/(b-t))-1))
            grid=torch.from_numpy(xy).to(device='cuda',dtype=torch.float32).view(1,-1,1,2)
            result=0
            for key,head in weights.items():
                samples=torch.nn.functional.grid_sample(
                    base.scaled_field(features[key]).permute(2,0,1)[None],
                    grid,mode='bilinear',padding_mode='border',align_corners=False)
                result=result+torch.nn.functional.normalize(samples[0,:,:,0].T,dim=-1)@head
            value[keep]+=result.cpu().numpy()*weight[keep,None]
            total+=weight
        require(np.max(np.abs(total-1.))<1e-4 and np.isfinite(value).all(),'Incomplete material support')
        out[mode]=value
    return out


def load(profile):
    meta=base.read(profile/'frozen.json')
    require(meta['schema']==ms.SCHEMA and meta['recipe']==ms.POLICY and
            meta['weights']==digest(profile/'head.npz') and
            meta['backbone']==base.verify_backbone('dino') and
            meta['provenance']==digest(profile/'training-only.json'),'Incorrect material profile')
    for name in ('tools/moss_material_fit.py','tools/moss_material_eval.py','tools/moss_material_views.py',
                 'engine/mip/material_scales.py','engine/mip/wardrobe.py'):
        require(digest(ROOT/name)==meta['programs'][name],'Changed material code')
    with np.load(profile/'head.npz',allow_pickle=False)as f:
        require(set(f)==set(ms.LAYER_KEYS) and all(f[v].shape==(768,4) and f[v].dtype==np.float32 and
                np.isfinite(f[v]).all() for v in f),'Unexpected readout')
        weights={v:torch.from_numpy(f[v]).cuda() for v in ms.LAYER_KEYS}
    return meta,weights


@torch.inference_mode()
def evaluate(profile,folders,archive,out):
    start=time.monotonic()
    torch.set_num_threads(4)
    meta,weights=load(profile)
    require(meta['archives']==[digest(p/'evidence.json') for p in folders],'Different sets')
    inputs=base.read(archive/'plan.json')['inputs']
    baseline={row['sha256']:i for i,row in enumerate(inputs)}
    signature=digest(archive/'plan.json')
    test=[]
    training=[]
    for i,job in enumerate(folders):
        require(base.read(job/'evidence.json')['labels']==digest(job.parent/'annotations.json'),
                'Updated annotations')
        for rec in base.rows(job.parent):
            if rec['group']=='train':
                training.append(rec['source']['sha256'])
                continue
            require(rec['source']['sha256'] not in meta['keys'],'Training/test leak')
            test.append((i,rec))
    require(training==meta['keys'],'Changed split')
    out.mkdir(exist_ok=False,parents=True)
    model=base.dino_model()
    parts={}
    per_page={}
    for j,(group,rec) in enumerate(test):
        if (out.parent/'STOP').exists() or (profile.parent/'STOP').exists():
            print('Stopped',flush=True)
            return
        sha=rec['source']['sha256']
        ix=baseline[sha]
        old=archive/f'{ix:04}.npz'
        info=base.read(old.with_suffix('.json'))
        require(info['index']==ix and info['plan']==signature and info['map']==digest(old),
                'Unexpected previous field')
        image=base.get_image(rec)
        values=field(model,image,weights)
        target=out/f'{j:03}.npz'
        with target.open('xb') as f:
            np.savez(f,**values)
        points,_=w.flatten([rec])
        xy=points[:,1:3]
        y=points[:,3]
        with np.load(old,allow_pickle=False) as data:
            prev=ms.sample(data['scores'],xy,image.size)
        curr=ms.sample((values['whole']+values['detail'])*.5,xy,image.size)
        split=str(group)+'-'+rec['group']
        row=dict(split=split,sha256=sha,field=target.name,hash=digest(target),index=ix,
                 marks=len(y),comparison=ms.trials(y,prev,curr))
        per_page[rec['id']]=row
        parts.setdefault(split,[]).append((y,prev,curr))
    summary={}
    for split,runs in parts.items():
        key=ms.trials(*(np.concatenate(column) for column in zip(*runs)))
        summary[split]=key
        print(split,key['baseline']['correct'],key['candidate']['correct'],
              'swaps',key['baseline']['swaps'],key['candidate']['swaps'],flush=True)
    base.save(out/'report.json',dict(schema=ms.SCHEMA,profile=digest(profile/'frozen.json'),
              source=signature,torch=str(torch.__version__),seconds=round(time.monotonic()-start,2),
              peak_mib=torch.cuda.max_memory_allocated()//2**20,summary=summary,per_page=per_page))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('profile',type=Path)
    cli.add_argument('maps',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('observations',type=Path,nargs='+')
    opts=cli.parse_args()
    basepath=local(ROOT/'Logs',opts.job)
    with local_gpu_job(ROOT):
        evaluate(local(basepath,opts.profile),[local(basepath,p) for p in opts.observations],
                 local(basepath,opts.maps),local(basepath,opts.output))
