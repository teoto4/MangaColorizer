"""Additional observations of monochrome scans using the same frozen DINO backbone."""
import argparse
import os
from pathlib import Path
import sys
import time

os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import moss_cloth_encode as base
from moss_cloth_encode import torch,np,Image
from mip.runtime import local,digest,local_gpu_job
from mip.moss_author import require

VERSION='moss-material-views-1'
VIEWS=('whole','mirror','strip','detail')


def rectangles(size,mode):
    """Overlapping half-page views retain context across the centre of the printed page."""
    width,height=size
    if mode in ('whole','mirror'):
        return [(0,0,width,height)]
    require(mode in ('strip','detail'),'Unknown recogniser view')
    extent=max(size)
    if mode=='strip':
        sw,sh=min(width,round(extent*.70)),min(height,round(extent*.70))
        if height>width:
            sw=width
        else:
            sh=height
    else:
        sw,sh=round(width*.63),round(height*.63)
    return [(x,y,x+sw,y+sh) for y in sorted({0,height-sh}) for x in sorted({0,width-sw})]


def ownership(points,rects):
    """One view per point. Choose the most central crop in normalised coordinates."""
    x,y=points[:,:2].T
    distance=[]
    for l,t,r,b in rects:
        centre=np.maximum(abs((x+.5-l)/(r-l)-.5),abs((y+.5-t)/(b-t)-.5))
        distance.append(centre)
    best=np.argmin(distance,axis=0)
    require(np.max(np.min(distance,axis=0))<=.5,'Incomplete point coverage')
    return best


def observations(model,image,mode,layers=base.DINO_LAYERS):
    for rect in rectangles(image.size,mode):
        crop=image.crop(rect)
        if mode=='mirror':
            crop=crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        fields={}
        for key,x in base.dino_fields(model,crop,(42,),layers):
            fields[key]=x.flip(1) if mode=='mirror' else x
        yield rect,fields


def sample_view(model,image,marks,mode):
    data={}
    geo=np.int32(marks)
    which=ownership(geo,rectangles(image.size,mode))
    for k,(rect,fields) in enumerate(observations(model,image,mode)):
        x,y,r,b=rect
        on=np.flatnonzero(which==k)
        if not len(on):
            continue
        coords=geo[on,:2]-np.int32([x,y])
        for key,v in fields.items():
            dest=mode+'_'+key
            if dest not in data:
                data[dest]=np.zeros((len(geo),v.shape[-1]),np.float16)
            data[dest][on]=base.sample_at(v,coords,r-x,b-y)
    require(data and all(np.abs(np.linalg.norm(d.astype('f'),axis=1)-1.).max()<.01 for d in data.values()),
            'Missing or invalid observation')
    return data


@torch.inference_mode()
def encode(job,dest,views):
    require(set(views)<=set(VIEWS) and len(views)==len(set(views))>0,'Choose different views')
    start=time.monotonic()
    torch.set_num_threads(4)
    items=base.rows(job)
    proof=dict(schema=VERSION,views=views,script=digest(Path(__file__)),backbone=base.verify_backbone('dino'),
               encoder=digest(Path(base.__file__)),labels=digest(job/'annotations.json'),
               torch=str(torch.__version__),device=torch.cuda.get_device_name(0))
    model=base.dino_model()
    dest.mkdir(exist_ok=False,parents=True)
    data={}
    for i,rec in enumerate(items):
        if (job/'STOP').exists():
            print('Stopped',flush=True)
            return
        orig=base.get_image(rec)
        for mode in views:
            for k,values in sample_view(model,orig,rec['marks'],mode).items():
                data.setdefault(k,[]).append(values)
        if i%6==0:
            print(i,len(items),round(time.monotonic()-start,1),flush=True)
    out=dest/'points.npz'
    with out.open('xb') as f:
        np.savez(f,**{k:np.concatenate(v) for k,v in data.items()})
    proof.update(features=digest(out),seconds=round(time.monotonic()-start,1),
                 peak_mib=torch.cuda.max_memory_allocated()//2**20)
    base.save(dest/'evidence.json',proof)
    print('views',views,proof['seconds'],proof['peak_mib'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('dest',type=Path)
    cli.add_argument('views',nargs='+',choices=VIEWS)
    args=cli.parse_args()
    folder=local(ROOT/'Logs',args.job)
    with local_gpu_job(ROOT):
        encode(folder,local(folder,args.dest),args.views)
