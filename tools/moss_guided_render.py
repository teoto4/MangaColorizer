"""Isolated native MOSS route with signed author hints. No post-edit or extra generator."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import sys
import time
from uuid import uuid4
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from studio_anima import torch,comfy,np,Image
from mip.runtime import local,digest,local_gpu_job
from mip import moss_native,moss_author as net
from mip import cloth_contracts as contract,moss_prompts
from mip.moss_author import require
import moss_author_render as original
from moss_author_render import loader,read,save,checked
from moss_author_keep import verify

VERSION='moss-guided-native-1'


@contextmanager
def prompt_source(author,portable):
    """Keep the bundled fixed prompt read-only. Never substitute a prompt from a different setup."""
    if not portable:
        yield
        return
    expected=read(author/'cache/cache.json')['text']
    key=moss_prompts.key_for(ROOT,torch)
    require(expected['key']==key,'Incompatible embedded MOSS text environment')
    original=moss_prompts.read_cache
    def lookup(folder,target,framework):
        if folder.resolve()!=(ROOT/'Logs/moss-prompts').resolve() or target!=key:
            return original(folder,target,framework)
        hit=original(author/'text',target,framework)
        require(hit and hit[1]['sha256']==expected['sha256'],'Changed frozen MOSS prompt')
        return hit
    with patch.object(moss_prompts,'read_cache',lookup):
        yield


@contextmanager
def capture_latent(home,enabled):
    """Keep the original final latent locally for controller tests without resampling MOSS."""
    data={}
    if not enabled:
        yield data
        return
    from safetensors.torch import save_file
    decoder=comfy.sd.VAE.decode
    target=home/'final.safetensors'
    def collect(self,x,*args,**kwargs):
        require(not data and not target.exists() and x.ndim==4 and x.shape[:2]==(1,128)
                and torch.isfinite(x).all(),'Invalid final MOSS latent')
        save_file({'decoded_input':x.detach().cpu().contiguous()},str(target))
        data.update(file=target.name,sha256=digest(target),shape=list(x.shape))
        return decoder(self,x,*args,**kwargs)
    with patch.object(comfy.sd.VAE,'decode',collect):
        yield data
    require(data and data['sha256']==digest(target),'Missing final MOSS latent')


@contextmanager
def cue(scan,hint):
    """Only intercept VAE input in this isolated worker. Verify alignment before encoding."""
    with Image.open(scan) as src,Image.open(hint) as ref:
        require(src.mode=='L' and ref.mode=='RGB' and src.size==ref.size,'Wrong guidance grid')
        gray=np.array(src)
        rgb=np.array(ref)
    h,w=gray.shape
    forward=comfy.sd.VAE.encode
    calls=[]
    def inject(self,x,*args,**kwargs):
        require(not calls and x.ndim==4 and x.shape[0]==1 and x.shape[-1]==3,'Unexpected reference count')
        dh,dw=x.shape[1]-h,x.shape[2]-w
        require(0<=dh<16 and 0<=dw<16,'Unexpected reference padding')
        pixels=np.pad(gray,((0,dh),(0,dw)),mode='edge')
        expected=torch.from_numpy(pixels.astype('f')/255.)[None,:,:,None].expand_as(x)
        require(torch.equal(x.detach().cpu(),expected),'The VAE input no longer matches the original drawing')
        padded=np.pad(rgb,((0,dh),(0,dw),(0,0)),mode='edge')
        guided=torch.from_numpy(padded.astype('f')/255.)[None].to(x)
        calls.append(dict(size=[w,h],padded=[w+dw,h+dh],changed=int(np.any(gray[...,None]!=rgb,-1).sum())))
        return forward(self,guided,*args,**kwargs)
    with patch.object(comfy.sd.VAE,'encode',inject):
        yield calls
    require(len(calls)==1,'Missing guidance')


def one(guide,i,out):
    card=read(guide/'guide.json')
    require(card['index']==i and card['setup']==digest(guide.parent/'setup.json'),'Changed guide record')
    checked(card['source'],ROOT/'input')
    scan=checked(card['scan'],guide)
    hint=checked(card['hint'],guide)
    prior=None
    archived=card.get('archive')
    if archived:
        require(card['source']==archived['source'],'Old scan mismatch')
        compare=checked(archived['scan'],ROOT/'Logs')
        checked(archived['raw'],ROOT/'Logs')
        with Image.open(scan) as cur,Image.open(compare) as old:
            require(np.array_equal(np.array(old),np.array(cur)),'Source drift')
        prior=read(checked(archived['proof'],ROOT/'Logs'))
        require(prior['source']==archived['scan']['sha256'] and
                prior['sha256']==archived['raw']['sha256'],'Unverified RAW')
        original.check_native(prior)
        scan=compare
    with cue(scan,hint) as info:
        if prior is not None:
            native=original.compare_native(archived,out,scan,prior)
        else:
            moss_native.render(ROOT,scan,out,hot=4,full=True)
            native=read(out/'native.json')
    require(native['padded']==info[0]['padded'] and native['source']==digest(scan) and
            native['size']==info[0]['size'] and native['sha256']==digest(out/'raw.png') and
            card['hint']['sha256']==digest(hint),'Wrong native receipt')
    return native,info[0]


def preflight(root,src,i,guide_key,blocked,prompt,old=False):
    """Reject stale sources before reuse. An archived native comparison requires compatible text."""
    spec=read(src/'guide.json')
    require(spec['index']==i and spec['setup']==guide_key and spec['source']['sha256'] not in blocked,
            'Invalid application set')
    checked(spec['source'],root/'input')
    for k in ('scan','hint','mask'):
        checked(spec[k],src)
    if spec.get('archive'):
        pair=spec['archive']
        require(pair['source']==spec['source'],'Changed archive link')
        for k in ('scan','raw','proof'):
            checked(pair[k],root/'Logs')
        sealed=read(root/pair['proof']['file'])
        require(sealed['source']==pair['scan']['sha256'] and sealed['sha256']==pair['raw']['sha256'],
                'Changed archive receipt')
        if not old:
            original.check_native(sealed)
            require(prompt and all(sealed['receipt']['text'][k]==prompt[k] for k in ('key','sha256')),
                    'Restore matching MOSS prompt cache before a paired comparison')
    return spec


def render(job,opts):
    author=local(ROOT/'models/moss-author',opts.adapter) if not opts.train else None
    portable=author and read(author/'author.json').get('portable')
    if portable:
        contract.portable(author)
        require('palette' in read(local(job,opts.guide)/'setup.json')['profile'],
                'Expected a portable author palette')
    with prompt_source(author,portable):
        _render(job,opts)


def _render(job,opts):
    torch.set_num_threads(4)
    guide=local(job,opts.guide)
    base=local(job,opts.output)
    palette=None
    if opts.train:
        author_home=local(ROOT/'Logs',opts.train)
        proof,tables=original.adapter(author_home,opts.adapter,opts.step)
        training=read(local(author_home/'training',opts.adapter)/'run.json')
    else:
        require(opts.step is None,'Step is only used for measured training runs')
        author_home=local(ROOT/'models/moss-author',opts.adapter)
        meta,tables=verify(author_home)
        training=read(author_home/'run.json')
        proof=meta['proof']
    require(len(set(opts.indices))==len(opts.indices) and min(opts.indices)>=0,'Invalid page indices')
    blocked=contract.application(ROOT,read(guide/'setup.json'),author_home,training)
    require(0<opts.strength<=1.5 and bool(tables),'Invalid author strength')
    setup=dict(schema=VERSION,guide=digest(guide/'setup.json'),proof=proof,strength=opts.strength,
               script=digest(Path(__file__)),driver=digest(Path(original.__file__)),
               engine=digest(Path(moss_native.__file__)),code=digest(Path(net.__file__)),
               contracts=digest(Path(contract.__file__)))
    if opts.controls:
        from moss_sampler_colour import Palette,sampling
        controls=local(job,opts.controls)
        require(read(controls/'setup.json')['guide']==setup['guide'],'Mismatched palette fields')
        home=local(ROOT/'Logs',opts.colour_study) if opts.colour_study else author_home
        contract.colour_match(home,author_home,opts.head,opts.axes,training)
        palette=Palette(home,opts.head,opts.axes,opts.rate)
        setup.update(palette=palette.key,regions=digest(controls/'setup.json'))
    if opts.capture:
        setup.update(capture=True)
    cached=moss_prompts.read_cache(ROOT/'Logs/moss-prompts',moss_prompts.key_for(ROOT,torch),torch)
    embedded=cached[1] if cached else None
    stamp=base/'setup.json'
    if stamp.exists():
        require(read(stamp)==setup,'Different run in directory')
    else:
        base.mkdir(parents=True,exist_ok=False)
        save(stamp,setup)
    print('Locked',setup,flush=True)
    with torch.inference_mode(),loader(tables,opts.strength,True):
        for i in opts.indices:
            if (job/'STOP').exists() or (base/'STOP').exists():
                print('Stopped',flush=True)
                return
            src=guide/str(i)
            final=base/str(i)
            mark=final/'accepted.json'
            record=preflight(ROOT,src,i,setup['guide'],blocked,embedded,mark.is_file())
            checksum=digest(src/'guide.json')
            adjust,policy=(palette.garment(controls,i,checksum) if palette else (None,None))
            if mark.is_file():
                rec=read(mark)
                require(rec['index']==i and rec['setup']==digest(stamp) and rec['guide']==checksum and
                        rec.get('constraint')==policy and
                        rec['source']==record['source']['sha256'] and rec['hint']==record['hint']['sha256'] and
                        (not opts.capture or rec['latent']['sha256']==digest(final/'final.safetensors')) and
                        rec['raw']==digest(final/'raw.png') and rec['native']==digest(final/'native.json'),
                        'Previous result changed')
                print('Reuse',i,flush=True)
                continue
            start=time.monotonic()
            require(not final.exists(),'Incomplete legacy attempt found. Preserve it and choose a new output folder.')
            dest=base/('.partial-'+str(i)+'-'+uuid4().hex)
            dest.mkdir(exist_ok=False)
            print('Begin',time.strftime('%H:%M:%S'),i,flush=True)
            with capture_latent(dest,opts.capture) as latent:
                if adjust:
                    with sampling(adjust):
                        native,info=one(src,i,dest)
                else:
                    native,info=one(src,i,dest)
            header=native['receipt']
            require(header['memory']['author_layers']==len(tables) and
                    header['memory']['author_scale']==opts.strength and checksum==digest(src/'guide.json'),
                    'Unverified adapter')
            result=dict(index=i,setup=digest(stamp),guide=checksum,source=record['source']['sha256'],
                        scan=native['source'],raw=native['sha256'],native=digest(dest/'native.json'),
                        hint=record['hint']['sha256'],cue=info,elapsed=round(time.monotonic()-start,3),
                        peak=header['peak_torch_mib'])
            if adjust:
                result.update(constraint=policy,sampler=adjust.observations)
            if latent:
                result.update(latent=latent)
            save(dest/'accepted.json',result)
            require(not final.exists(),'Another run produced this output')
            dest.rename(final)
            print('Verified',time.strftime('%H:%M:%S'),i,result,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('guide',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('adapter',type=Path)
    cli.add_argument('indices',nargs='+',type=int)
    cli.add_argument('--train',type=Path)
    cli.add_argument('--step',type=int)
    cli.add_argument('--strength',type=float,default=1.)
    cli.add_argument('--capture',action='store_true',help='Keep private sampler output for VAE experiments')
    cli.add_argument('--colour-study',type=Path)
    cli.add_argument('--controls',type=Path)
    cli.add_argument('--head',type=Path)
    cli.add_argument('--axes',type=Path)
    cli.add_argument('--rate',type=float,default=0.)
    args=cli.parse_args()
    require(bool(args.head)==bool(args.controls)==bool(args.axes)==bool(args.rate)
            and (not args.colour_study or args.controls),
            'Need a complete colour response profile')
    with local_gpu_job(ROOT):
        render(local(ROOT/'Logs',args.job),args)
