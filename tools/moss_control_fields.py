"""Frozen source features of exact monochrome control inputs. No RGB target access."""
from pathlib import Path
import argparse
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import digest,local,local_gpu_job
from mip.moss_author import require
from moss_cloth_maps import field,load_head,dino_model,torch,Image,np,read,save


@torch.inference_mode()
def extract(job,profile,output,indices):
    torch.set_num_threads(4)
    ds=read(job/'set.json')
    spec=dict(code=digest(Path(__file__)),tool=digest(ROOT/'tools/moss_cloth_maps.py'),
              profile=digest(profile/'profile.json'),study=digest(job/'set.json'))
    output.mkdir(exist_ok=True,parents=True)
    file=output/'setup.json'
    if file.exists():
        require(read(file)==spec,'Changed setup')
    else:
        save(file,spec)
    weights=load_head(profile)
    net=dino_model()
    for i in indices:
        sample=ds['pairs'][i]
        require(sample['group'] in ('validation','test') and not sample.get('cue'),'Not a control')
        src=local(job,ROOT/sample['scan']['file'])
        require(digest(src)==sample['scan']['sha256'],'Changed input')
        out=output/f'{i}.npz'
        seal=out.with_suffix('.json')
        if seal.is_file():
            marker=read(seal)
            require(marker['setup']==digest(file) and marker['map']==digest(out) and
                    marker['scan']==sample['scan'],'Changed input or map')
            continue
        with Image.open(src) as f:
            require(f.mode=='L' and list(f.size)==sample['crop'][2:],'Wrong scan geometry')
            values=field(net,f,weights)
        with out.open('xb') as stream:
            np.savez_compressed(stream,**values)
        save(seal,dict(index=i,map=digest(out),setup=digest(file),scan=sample['scan']))
        print('Grayscale',i,values['scores'].shape)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('model',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('indices',nargs='+',type=int)
    args=cli.parse_args()
    base=local(ROOT/'Logs',args.job)
    with local_gpu_job(ROOT):
        extract(base,local(ROOT/'Logs',args.model),local(base,args.out),args.indices)
