"""MOSS-only author study. Never render an unadapted version of an archived page."""
from pathlib import Path
import argparse
from contextlib import contextmanager
import json
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from studio_anima import torch,Image
from mip.runtime import digest,local,local_gpu_job,fingerprint
from mip import moss_author as net,moss_native,moss_resident
from mip.moss_author import require
from moss_author_cache import pinned_vae
import moss_worker


def read(path):
    return json.loads(path.read_bytes())


def save(path,data):
    with path.open('x',encoding='utf8') as file:
        json.dump(data,file,indent=2,allow_nan=False)


def checked(entry,base):
    path=local(base,ROOT/entry['file'])
    require(digest(path)==entry['sha256'],'Study source changed')
    return path


def adapter(job,name,step):
    if name is None:
        return None,None
    run=local(job/'training',name)
    doc=read(run/'selection.json')
    spec=read(run/'run.json')
    require(not doc['smoke'] and doc['run']==fingerprint(spec) and
            spec['cache']==digest(job/'cache/cache.json') and
            read(job/'cache/cache.json')['source']==digest(job/'set.json'),'Wrong study')
    chosen=next(it for it in doc['all'] if it['proof']['step']==step) if step else doc['winner']
    proof=chosen['proof']
    require(proof['run']==doc['run'],'Wrong LoRA run')
    return proof,net.load_lora(local(run,Path(proof['file'])),proof)


@contextmanager
def loader(tables,strength,keep):
    saved=[]
    original=moss_resident.load
    def load(weights,samples=1,*,second=False):
        require(not second and samples==1,'One colourist pass per example')
        if not saved:
            loaded=original(weights,samples)
            require(loaded is not None,'Insufficient VRAM for pinned MOSS')
            model,info=loaded
            if tables:
                count=net.fold(model.model.diffusion_model,tables,strength)
                info=dict(info,author_layers=count,author_scale=strength)
            if not keep:
                return model,info
            saved.append((model,info))
        return saved[0][0],dict(saved[0][1])
    try:
        with patch.object(moss_resident,'load',load):
            yield
    finally:
        saved.clear()


def pair_render(job,item,out,files):
    src=checked(item['scan'],job)
    with Image.open(src) as scan:
        require(scan.mode=='L' and all(v%16==0 for v in scan.size),'Expected aligned greyscale')
    with patch.object(moss_worker,'shape',lambda x,y:(x,y)):
        moss_worker.generate(SimpleNamespace(output=out,pages=[src]),files,single=True,resident=True)
    return read(out/'raw.json')


def check_native(prior):
    """Two audited drivers have identical v1 execution at full=False (5510387, cc84210)."""
    driver=digest(Path(moss_native.__file__))
    v1='13d2413e2ded0a64812fd6d93d4cfd00696fa4134164fe1db71298de8fe61f26'
    extended='7c4566f732c3e5cc3ccc2cb5194373b367b78ae6a54e462811255a2ce8099927'
    expanded=prior['version']==moss_native.FULL_VERSION
    require(expanded or prior['version']==moss_native.VERSION,'Unsupported native receipt')
    require(prior['code']==driver or (not expanded and (prior['code'],driver)==(v1,extended)),
            'Unreviewed MOSS driver change')
    geometry=moss_native.full_geometry if expanded else moss_native.geometry
    require(list(geometry(*prior['size']))==prior['padded'],'Grid change')
    require(prior['weights']['worker']==digest(Path(moss_worker.__file__)) and
            prior['receipt']['memory']['loader']==digest(Path(moss_resident.__file__)) and
            prior['weights']['model']==digest(ROOT/'Config/moss-probe.json'),'Changed MOSS configuration')
    return expanded


def compare_native(item,out,scan,prior):
    expanded=check_native(prior)
    moss_native.render(ROOT,scan,out,prior['cache']['hot'],full=expanded)
    data=read(out/'native.json')
    require(data['code']==digest(Path(moss_native.__file__)),'Wrong native driver receipt')
    for key in ('version','source','size','padded','weights','model','padding','cache'):
        require(data[key]==prior[key],'Changed comparison geometry/implementation '+key)
    for key in ('seed','steps','cfg','sampler','manifest','layers'):
        require(data['receipt'][key]==prior['receipt'][key],'Changed sampler '+key)
    require(all(data['receipt']['text'][k]==prior['receipt']['text'][k] for k in ('key','sha256')),
            'Different text conditioning')
    require(data['receipt']['memory']['loader']==prior['receipt']['memory']['loader'],'Changed loader')
    return data


def render(job,opts):
    torch.set_num_threads(4)
    proof,tables=adapter(job,opts.run,opts.step)
    data=read(job/'set.json')
    full=opts.group in ('pages','archive')
    require(not full or tables,'No base regeneration of actual pages')
    if not tables:
        require(opts.strength==1. and not opts.step,'Base comparison needs no options')
    if full:
        catalogue=data['candidates' if opts.group=='archive' else 'selection']
        items=list(enumerate(catalogue))
        if opts.group=='archive':
            require(bool(opts.indices),'Choose archive scans explicitly')
        if opts.indices:
            require(set(opts.indices).issubset({i for i,_ in items}),'No such selection index')
        for i,item in items:
            if not opts.indices or i in opts.indices:
                check_native(read(checked(item['proof'],ROOT/'Logs')))
        files=None
    else:
        items=[(i,r) for i,r in enumerate(data['pairs']) if r['group']==opts.group]
        if opts.indices:
            require(set(opts.indices).issubset({i for i,_ in items}),'Wrong control group')
            items=[(i,r) for i,r in items if i in opts.indices]
        files=net.manifest(ROOT)
        pinned_vae()
    require(bool(items),'No inputs')
    directory=local(job/'render',opts.output)
    directory.mkdir(parents=True,exist_ok=True)
    setup=dict(group=opts.group,indices=[i for i,_ in items],data=digest(job/'set.json'),
               proof=proof,strength=opts.strength if tables else 0.,script=digest(Path(__file__)),
               code=digest(Path(net.__file__)))
    stamp=directory/'setup.json'
    if stamp.exists():
        require(read(stamp)==setup,'Different run in directory')
    else:
        save(stamp,setup)
    if full and opts.indices:
        # A pilot can expand within this locked selection without re-rendering old pages.
        items=[(i,r) for i,r in items if i in opts.indices]
    print('Locked render',setup,flush=True)
    with torch.inference_mode(),loader(tables,opts.strength,not full):
        for i,item in items:
            if (job/'STOP').exists():
                print('Stopped',flush=True)
                return
            out=directory/str(i)
            mark=out/'accepted.json'
            if mark.exists():
                old=read(mark)
                require(old['setup']==digest(stamp) and old['raw']==digest(out/'raw.png') and
                        old['index']==i and old['scan']==item['scan']['sha256'],'Invalid prior record')
                print('Reuse',i,flush=True)
                continue
            start=time.monotonic()
            if full:
                src=checked(item['scan'],ROOT/'Logs')
                checked(item['source'],ROOT/'input')
                checked(item['raw'],ROOT/'Logs')
                prior=read(checked(item['proof'],ROOT/'Logs'))
                require(prior['sha256']==item['raw']['sha256'] and prior['source']==item['scan']['sha256'],
                        'Unmatched archived RAW')
            else:
                src=checked(item['scan'],job)
            out.mkdir(exist_ok=False)
            print('Start',time.strftime('%H:%M:%S'),i,flush=True)
            record=compare_native(item,out,src,prior) if full else pair_render(job,item,out,files)
            header=record['receipt'] if full else record
            with Image.open(src) as scan,Image.open(out/'raw.png') as image:
                image.load()
                require(image.size==scan.size and image.mode=='RGB','Native grid mismatch')
            require(record['sha256']==digest(out/'raw.png') and record['source']==item['scan']['sha256'] and
                    header['memory'].get('author_layers',0)==len(tables or []) and
                    (not tables or header['memory'].get('author_scale')==opts.strength),'Render check failed')
            result=dict(setup=digest(stamp),raw=record['sha256'],index=i,scan=record['source'],
                        elapsed=round(time.monotonic()-start,2),peak=header['peak_torch_mib'])
            save(mark,result)
            print('Verified',time.strftime('%H:%M:%S'),i,result,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('group',choices=('validation','test','pages','archive'))
    cli.add_argument('--indices',nargs='+',type=int)
    cli.add_argument('--run',type=Path)
    cli.add_argument('--step',type=int)
    cli.add_argument('--strength',type=float,default=1.)
    args=cli.parse_args()
    with local_gpu_job(ROOT):
        render(local(ROOT/'Logs',args.job),args)
