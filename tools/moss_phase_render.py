"""Compare a time-varying residual on previously sampled controls. No book entry point."""
from contextlib import nullcontext
from pathlib import Path
import argparse
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from studio_anima import torch,Image
import comfy.k_diffusion.sampling as sampling
from mip.runtime import local,digest,local_gpu_job
from mip import moss_author as net,moss_author_phases as phases,moss_colour_regions
from mip.moss_author import require
from moss_sampler_colour import Palette,sampling as regulate
from moss_author_render import adapter,pair_render,loader,read,save,checked,pinned_vae
from moss_guided_render import cue


def controls(spec,palette):
    """Two archived controls predate portable prompts and optional loose-object hints.

    Only the audited versions can use this migration. All actual guide files, regions,
    and sampler parameters must still match each control image individually.
    """
    current=dict(injection=digest(ROOT/'tools/moss_guided_render.py'),
                 appearance=digest(Path(moss_colour_regions.__file__)),controller=palette.key)
    if all(spec[key]==value for key,value in current.items()):
        return current
    require(spec['injection'] in ('b4764c03923d156e9e159964858c01766e0c55d2ef222adce6ccf8c97408bf34',
                                  '14b2445b12a13a5f4d614cacad3f41e15deda28b8cb1032eb59e606e9b1845a8')
            and spec['appearance']=='30bafff4815ec16ff1c83e8a9d1bd415ea20e9786c51f07ff016370109ce0d31'
            and spec['controller']==dict(palette.key,driver='40c4602d06f031c3193c58846ff37d58dcc67fe6d0ad99709b6e909a1015e7c8')
            and current['injection']=='0d27347a941a06d8c70527338dcdccbb48ee0e11e895b2a8e51d32e159b1cabf'
            and current['appearance']=='c4cadb095d911a01643419b609f3bffd18c378632e783faf7e0bc35d7cf03356'
            and palette.key['driver']=='d7a1c445c938976520895b16f23925a953f7d03b239e59118cbcc986050645ac',
            'Unreviewed change to colour guidance')
    return current


def run(job,opts):
    torch.set_num_threads(4)
    guide=local(job,opts.guide)
    reference=local(job/'render',opts.reference)
    proof,weights=adapter(job,opts.run,None)
    study=read(job/'set.json')
    spec=read(reference/'setup.json')
    require(spec['group'] in ('validation','test') and spec['data']==digest(job/'set.json')
            and spec['proof']==proof and spec['strength']==1. and 'phase' not in spec
            and spec['guide']==digest(guide/'setup.json') and
            spec['code']==digest(Path(net.__file__)),'Different or invalid baseline')
    palette=Palette(job,opts.head,opts.axes,spec['controller']['rate'])
    current=controls(spec,palette)
    base=local(job/'render',opts.out)
    config=dict(spec,**current,script=digest(Path(__file__)),original=digest(reference/'setup.json'),
                phase=dict(name=opts.phase,timeline=phases.schedule(opts.phase),
                logic=digest(Path(phases.__file__)),sampler=digest(Path(sampling.__file__)),
                implementation=phases.VERSION,reference_scale=1.))
    if (base/'setup.json').exists():
        require(read(base/'setup.json')==config,'Different phase conditions')
    else:
        base.mkdir(exist_ok=False)
        save(base/'setup.json',config)
    if opts.limit is not None:
        require(0<opts.limit<=len(spec['indices']),'Invalid review count')
    jobs=[]
    for i in spec['indices'][:opts.limit]:
        folder=reference/str(i)
        prior=read(folder/'accepted.json')
        row=study['pairs'][i]
        src=guide/str(i)
        info=read(src/'guide.json')
        require(row['group']==spec['group'] and row['cue'] is False
                and prior['setup']==config['original'] and prior['raw']==digest(folder/'raw.png')
                and prior['guide']==digest(src/'guide.json') and prior['scan']==row['scan']['sha256']
                and info['index']==prior['index']==i and info['setup']==spec['guide']
                and info['scan']==row['scan'],'Changed baseline')
        key=digest(base/'setup.json')
        out=base/str(i)
        if (out/'accepted.json').exists():
            doc=read(out/'accepted.json')
            require(doc['index']==i and doc['setup']==key and doc['raw']==digest(out/'raw.png') and
                    doc['scan']==prior['scan'] and doc['guide']==prior['guide'] and
                    [v['rate'] for v in doc['timeline']]==config['phase']['timeline'],'Damaged stored sample')
            continue
        jobs.append((i,src,prior,row,info,key,out))
    if not jobs:
        print('Cached',flush=True)
        return
    files=net.manifest(ROOT)
    pinned_vae()
    with torch.inference_mode(),loader(weights,1.,True):
        for i,src,prior,row,info,key,out in jobs:
            if (job/'STOP').exists() or (base/'STOP').exists():
                print('Stopped',flush=True)
                return
            start=time.monotonic()
            scan=checked(row['scan'],job)
            hint=checked(info['hint'],src)
            mask=checked(info['registered'],src)
            controller,regions=palette.appearance(scan,mask,info['colours'])
            require(regions==prior['regions'] and not any(r.get('loose') for r in info['colours']),
                    'Region instructions changed')
            phase=phases.Phase(weights,opts.phase)
            out.mkdir(exist_ok=False)
            with phase.run(sampling), (cue(scan,hint) if info['colours'] else nullcontext([])) as events:
                with regulate(controller if info['colours'] else None):
                    header=pair_render(job,row,out,files)
            old=read(reference/str(i)/'raw.json')
            require(events==prior['cues'] and
                    all(old[k]==header[k] for k in ('seed','steps','cfg','sampler','manifest','layers','text'))
                    and header['memory']['author_layers']==len(weights)
                    and header['memory']['reference_hits']==old['memory']['reference_hits']
                    and header['source']==prior['scan']==digest(scan)
                    and header['sha256']==digest(out/'raw.png')
                    and digest(src/'guide.json')==prior['guide'],'Different conditions')
            with Image.open(out/'raw.png') as pic:
                require(pic.mode=='RGB' and list(pic.size)==row['crop'][2:],'Control shape changed')
            save(out/'accepted.json',dict(index=i,setup=key,raw=header['sha256'],scan=header['source'],
                 guide=prior['guide'],elapsed=round(time.monotonic()-start,2),peak=header['peak_torch_mib'],
                 reused=False,cues=events,regions=regions,timeline=phase.records,
                 sampler=controller.observations if controller else []))
            print('Verified',i,opts.phase,len(phase.records),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('job','guide','run','head','axes','reference','out'):
        cli.add_argument(key,type=Path)
    cli.add_argument('phase',choices=('early','late','strong-early'))
    cli.add_argument('--limit',type=int)
    args=cli.parse_args()
    with local_gpu_job(ROOT):
        run(local(ROOT/'Logs',args.job),args)
