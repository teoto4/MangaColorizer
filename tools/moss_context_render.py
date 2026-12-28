"""Material conditioning on the exact frozen controls, with explicit raw reuse on abstention."""
from pathlib import Path
import argparse
import sys
import time
import shutil

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from studio_anima import torch,Image
from mip.runtime import local,digest,local_gpu_job
from mip import moss_author as net
from mip.moss_author import require
from moss_sampler_colour import Palette,sampling
from moss_author_render import adapter,pair_render,loader,read,save,checked,pinned_vae
from moss_guided_render import cue


def settings(job,opts):
    guide=local(job,opts.guide)
    proof,tables=adapter(job,opts.run,opts.step)
    dataset=read(job/'set.json')
    spec=read(guide/'setup.json')
    require(spec['study']==digest(job/'set.json') and len(set(opts.indices))==len(opts.indices) and
            all(dataset['pairs'][i]['group']==opts.group for i in opts.indices),'Wrong study controls')
    palette=Palette(job,opts.head,opts.axes,opts.rate) if opts.rate else None
    source=local(job/'render',opts.reuse) if opts.reuse else None
    original=None
    if source:
        setup=read(source/'setup.json')
        require(setup['data']==spec['study'] and setup['group']==opts.group and
                setup['proof']==proof and setup['strength']==1. and 'guide' not in setup,
                'Unrelated source results')
        original=digest(source/'setup.json')
    new=local(job/'render',opts.out)
    config=dict(data=spec['study'],group=opts.group,indices=opts.indices,proof=proof,strength=1.,
                guide=digest(guide/'setup.json'),script=digest(Path(__file__)),code=digest(Path(net.__file__)),
                injection=digest(ROOT/'tools/moss_guided_render.py'),controller=palette.key if palette else None,
                original=original)
    if opts.appearance:
        from mip import moss_colour_regions
        config.update(appearance=digest(Path(moss_colour_regions.__file__)))
    file=new/'setup.json'
    if file.exists():
        require(read(file)==config,'Different study parameters')
    else:
        new.mkdir(exist_ok=False,parents=True)
        save(file,config)
    return dataset,guide,tables,palette,source,new,config


def reuse(raw,output,index,prior,scan):
    mark=read(raw/'accepted.json')
    require(mark['index']==index and mark['setup']==prior and mark['scan']==scan and
            mark['raw']==digest(raw/'raw.png'),'Unverified baseline')
    for f in ('raw.png','raw.json'):
        with (raw/f).open('rb') as src,(output/f).open('xb') as dest:
            shutil.copyfileobj(src,dest)
    require(digest(output/'raw.png')==mark['raw'],'Copy failed')
    return read(output/'raw.json')


def run(job,opts):
    torch.set_num_threads(4)
    study,guide,tables,palette,earlier,base,config=settings(job,opts)
    key=digest(base/'setup.json')
    files=net.manifest(ROOT)
    pinned_vae()
    with torch.inference_mode(),loader(tables,1.,True):
        for i in opts.indices:
            if (job/'STOP').exists() or (base/'STOP').exists():
                print('Stopped',flush=True)
                return
            row=study['pairs'][i]
            src=guide/str(i)
            record=read(src/'guide.json')
            require(record['setup']==config['guide'] and record['index']==i and
                    record['scan']==row['scan'] and row.get('cue') is False,'Unexpected control input')
            scan=checked(row['scan'],job)
            hint=checked(record['hint'],src)
            mask=checked(record['registered'],src)
            checksum=digest(src/'guide.json')
            out=base/str(i)
            mark=out/'accepted.json'
            if mark.exists():
                saved=read(mark)
                require(saved['setup']==key and saved['raw']==digest(out/'raw.png') and
                        saved['guide']==checksum and saved['scan']==digest(scan),'Invalid stored control')
                continue
            out.mkdir(exist_ok=False)
            cloth=[r for r in record['colours'] if r['material']=='cloth']
            regions=[]
            if opts.appearance:
                controller,regions=palette.appearance(scan,mask,record['colours'])
            else:
                controller=palette.index(mask,cloth) if palette and cloth else None
            reused=earlier is not None and not record['colours']
            start=time.monotonic()
            details=[]
            if reused:
                header=reuse(earlier/str(i),out,i,config['original'],row['scan']['sha256'])
            elif not record['colours']:
                header=pair_render(job,row,out,files)
            else:
                with cue(scan,hint) as details,sampling(controller):
                    header=pair_render(job,row,out,files)
            require(header['source']==digest(scan) and header['sha256']==digest(out/'raw.png') and
                    header['memory']['author_layers']==len(tables) and
                    header['memory']['author_scale']==1. and checksum==digest(src/'guide.json'),
                    'Unverified evaluation output')
            with Image.open(out/'raw.png') as pic:
                require(pic.mode=='RGB' and list(pic.size)==row['crop'][2:],'Control shape changed')
            save(mark,dict(index=i,setup=key,raw=header['sha256'],scan=header['source'],guide=checksum,
                           elapsed=round(time.monotonic()-start,2),peak=header['peak_torch_mib'],reused=reused,
                           cues=details,regions=regions,sampler=controller.observations if controller else []))
            print('Verified',i,'reused' if reused else 'new',len(details),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('guide',type=Path)
    cli.add_argument('run',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('group',choices=('validation','test'))
    cli.add_argument('indices',type=int,nargs='+')
    cli.add_argument('--reuse',type=Path)
    cli.add_argument('--head',type=Path)
    cli.add_argument('--axes',type=Path)
    cli.add_argument('--rate',type=float,default=0.)
    cli.add_argument('--step',type=int)
    cli.add_argument('--appearance',action='store_true',help='Use visible skin, hair and tonal zones as well')
    args=cli.parse_args()
    require(bool(args.head)==bool(args.axes)==bool(args.rate),'Need all control inputs')
    require(not args.appearance or args.rate,'Appearance needs measured colour feedback')
    with local_gpu_job(ROOT):
        run(local(ROOT/'Logs',args.job),args)
