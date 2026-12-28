"""Freeze a second set of views of previously unseen scans, with no labels or RGB inputs."""
import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import moss_material_eval as worker
from moss_material_eval import ROOT,base,ms,np,digest,local,local_gpu_job,require,torch
from mip.runtime import fingerprint

VERSION='moss-material-observations-1'


@torch.inference_mode()
def observe(job,profile,scans,output,ids):
    start=time.monotonic()
    torch.set_num_threads(4)
    profile_info,weights=worker.load(profile)
    plan=base.read(scans/'plan.json')
    pages=plan['inputs']
    require(0<len(ids)<=500 and len(set(ids))==len(ids) and all(0<=i<len(pages) for i in ids),
            'Invalid page selection')
    require(all(pages[i]['sha256'] not in profile_info['keys'] for i in ids),'Training pages excluded')
    contract=dict(schema=VERSION,profile=digest(profile/'frozen.json'),archive=digest(scans/'plan.json'),
                  code=digest(Path(__file__)),rules=digest(ROOT/'engine/mip/material_review.py'),
                  geometry=digest(ROOT/'engine/mip/cloth_memory.py'),base=digest(ROOT/'engine/mip/cloth_colour.py'),
                  runtime=str(torch.__version__))
    key=fingerprint(contract)
    output.mkdir(exist_ok=True,parents=True)
    spec=output/'setup.json'
    if spec.is_file():
        require(base.read(spec)==contract,'The second-view contract changed')
    else:
        base.save(spec,contract)
    model=None
    for i in ids:
        if (job/'STOP').exists() or (output/'STOP').exists():
            print('Stopped',flush=True)
            return
        row=pages[i]
        start_page=time.monotonic()
        old=scans/f'{i:04}.npz'
        meta=base.read(old.with_suffix('.json'))
        require(meta['index']==i and meta['map']==digest(old) and meta['plan']==contract['archive'],
                'Invalid baseline')
        scan=base.get_image(dict(source=row,size=row['size']))
        target=output/f'{i:04}.npz'
        receipt=target.with_suffix('.json')
        inputs=dict(contract=key,source=row['sha256'],index=i,baseline=meta['map'])
        if receipt.is_file():
            known=base.read(receipt)
            require(inputs==known['inputs'] and known['sha256']==digest(target),'Incompatible previous observation')
            continue
        model=base.dino_model() if model is None else model
        values=worker.field(model,scan,weights)
        with target.open('xb') as f:
            np.savez(f,**values)
        base.save(receipt,dict(inputs=inputs,sha256=digest(target),seconds=round(time.monotonic()-start_page,2)))
    print('observations',len(ids),'seconds',round(time.monotonic()-start,2),
          'MiB',torch.cuda.max_memory_allocated()//2**20,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('profile',type=Path)
    cli.add_argument('maps',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('indices',nargs='+',type=int)
    args=cli.parse_args()
    basepath=local(ROOT/'Logs',args.job)
    with local_gpu_job(ROOT):
        observe(basepath,local(basepath,args.profile),local(basepath,args.maps),local(basepath,args.output),args.indices)
