"""Compare colour donors from a previous Direct gallery. All generated files stay local."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import local, local_gpu_job, digest
from colour_assets import asset, SOURCE


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with path.open('x',encoding='utf8') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)


def check(valid, note='Invalid comparison input'):
    if not valid:
        raise ValueError(note)


def extract(path, size, rect, target):
    """Use exactly the rounded boundaries used by the earlier Direct experiment."""
    with Image.open(path) as im:
        w,h = im.size
        x,y,r,b = rect
        l,t = size
        check(0<=x<r<=l and 0<=y<b<=t)
        if (x,y,r,b)==(0,0,l,t):
            return path
        box=(round(w*x/l),round(h*y/t),round(w*r/l),round(h*b/t))
        with target.open('xb') as f:
            im.crop(box).save(f,format='PNG')
    return target


def entry(file, **data):
    return dict(file=file.relative_to(ROOT).as_posix(),sha256=digest(file),**data)


def checked(item):
    path = local(ROOT,Path(item['file']))
    check(digest(path)==item['sha256'],f'Changed asset {path.name}')
    return path


def prepare(folder, report):
    gallery = local(ROOT/'Result',report)
    cfg = read(gallery)
    check(len(cfg['sources'])==len(cfg['cases'])>0)
    folder.mkdir(exist_ok=True,parents=True)
    records = []
    for n,(origin, known) in enumerate(zip(cfg['sources'],cfg['cases']),1):
        out = folder/str(n)
        out.mkdir()
        record = local(ROOT/'Logs',Path(origin['record']))
        m = record/'color-engine/moss'
        c = record/'color-engine/context'
        job = read(record/'run.json')
        source = local(ROOT/'input', Path(job['source']))
        report = job['color_pass']['moss']
        check(job['personal_guidance'] is False and digest(source)==known['source']==job['source_hash'])
        check(report['report_sha256']==digest(m/'report.json') and
              report['draft']==known['raw']==read(m/'raw.json') and
              digest(m/'scan.png')==report['draft']['source'] and
              report['layout']['sha256']==digest(m/'layout.json'))
        with Image.open(m/'scan.png') as im:
            size = im.size
        rect = known['rect']
        check(origin.get('rect',[0,0,*size])==rect)
        scan = extract(m/'scan.png', size, rect, out/'scan.png')
        methods = {}
        def archived(key,file,sha,seconds=None):
            check(digest(file)==sha)
            target = extract(file,size,rect,out/(key+'.png'))
            methods[key] = entry(target,source='archive',seconds=seconds,full_hash=sha)
        archived('moss', m/'raw.png',known['raw']['sha256'],known['raw']['elapsed'])
        if 'direct' in origin:
            direct_record = local(ROOT/'Logs',Path(origin['direct']))
            ej = read(direct_record/'run.json')
            check(ej['source_hash']==known['source'] and ej['output_hash']==known['direct'])
            direct = local(ROOT/'Result',Path(ej['output']))
        else:
            direct = gallery.parent/f'{n:02d}'/'result.png'
        check(digest(direct)==known['direct'])
        methods['direct']=entry(direct,source='archive',seconds=known['processing'])
        check(job['color_generator']=='flux')
        archived('flux',record/'color.png',job['color_pass']['raw_sha256'])
        for key in ('panelpainter','sana'):
            info = read(c/'models.json').get(key,{})
            if 'sha256' in info:
                archived(key,c/(key+'.png'),info['sha256'],info['seconds'])
        second = m/'plus/second'
        v5 = job['color_pass']['moss_plus'].get('second',{})
        if 'secondary' in v5:
            check(digest(second/'raw.json')==v5['secondary'])
            header=read(second/'raw.json')
            check(header['source']==report['draft']['source'] and header['adapter']==v5['adapter'])
            archived('v5',second/'raw.png',header['sha256'],header['elapsed'])
        records.append(dict(name=source.stem,folder=str(n),rect=rect,scan=entry(scan),
                            layout=entry(m/'layout.json'),whole=known['whole'],methods=methods))
    save(folder/'index.json',records)


def text_geometry(row):
    x,y,r,b=row['rect']
    texts=[]
    for box in read(checked(row['layout']))['texts']:
        a,c,d,e=box['rect']
        if x<=a<d<=r and y<=c<e<=b:
            texts.append(dict(box,rect=[a-x,c-y,d-x,e-y]))
    return dict(texts=texts)


def v5(folder,rows):
    import moss_worker
    from mip import moss_color, moss_second
    with local_gpu_job(ROOT):
        _,adapter=moss_second.weights(ROOT)
        proof=moss_color.verified(ROOT,{})
        for row in rows:
            if 'v5' in row['methods']:
                continue
            work=folder/row['folder']/'v5'
            if (work/'run.json').exists():
                checked(read(work/'run.json'))
                continue
            work.mkdir()
            scan=checked(row['scan'])
            with Image.open(scan) as im:
                size=moss_worker.shape(*im.size)
                coords=moss_second.lettering(im.size[::-1],size,text_geometry(row))
                im.save(work/'scan.png')
            geo=work/'geometry.json'
            geo.write_text(moss_second.text(coords),encoding='utf8')
            print('Colorize v5',row['name'],size,flush=True)
            moss_color.run(ROOT,work,lambda:False,resident=True,second=True)
            _,header=moss_second.load_result(work,adapter,proof['model'],digest(work/'scan.png'),digest(geo),size)
            save(work/'run.json',entry(work/'raw.png',source='new',seconds=header['elapsed'],
                                      scan=row['scan']['sha256'],params=header))


def infer(folder,rows,key,process,setup):
    """No recomputation of completed colour donors. Validate the existing test input."""
    for row in rows:
        work = folder/row['folder']/key
        if key in row['methods']:
            checked(row['methods'][key])
            continue
        if (work/'run.json').exists():
            data=read(work/'run.json')
            check(data['params']==setup and data['scan']==row['scan']['sha256'])
            checked(data)
            continue
        with Image.open(checked(row['scan'])) as im:
            gray=np.array(im.convert('L'))
        start=time.perf_counter()
        rgb=process(gray)
        seconds=round(time.perf_counter()-start,3)
        check(rgb.ndim==3 and rgb.shape[2]==3 and rgb.dtype==np.uint8 and np.std(rgb)>4)
        work.mkdir()
        target=work/'raw.png'
        Image.fromarray(rgb).save(target)
        save(work/'run.json',entry(target,source='new',scan=row['scan']['sha256'],seconds=seconds,params=setup))
        print(key, row['name'], rgb.shape[1::-1], seconds,flush=True)


def cpu(folder,rows):
    import cv2
    import onnxruntime as rt
    import paint
    from mip import context_backends as back
    cv2.setNumThreads(3)
    def session(file):
        opts=rt.SessionOptions()
        opts.intra_op_num_threads=4
        opts.inter_op_num_threads=1
        opts.log_severity_level=3
        return rt.InferenceSession(str(file),opts,providers=['CPUExecutionProvider'])

    colour=ROOT/'models/color.onnx'
    proof=next(i for i in read(ROOT/'artifacts.json') if i['name']=='color.onnx')
    check(digest(colour)==proof['sha256'])
    net=session(colour)
    setup=dict(runtime=rt.__version__,provider='CPUExecutionProvider')
    infer(folder,rows,'unet',lambda g:paint.quick(g,net),dict(setup,side=768,model=proof['sha256']))
    del net

    lightweight=asset('manga-colorization/manga-colorizer-int8.onnx')
    v2=session(lightweight)
    def compact(g):
        h,w=(round(n*576/max(g.shape)) for n in g.shape)
        paper=cv2.resize(g,(w,h),interpolation=cv2.INTER_AREA)
        x=np.zeros((1,5,h+(-h)%32,w+(-w)%32),'f')
        x[:,0]=1
        x[0,0,:h,:w]=paper/255
        data=v2.run(None,{v2.get_inputs()[0].name:x})[0]
        check(np.isfinite(data).all())
        return np.uint8(np.rint(((data[0,:,:h,:w].transpose(1,2,0)+1.)*127.5).clip(0,255)))
    infer(folder,rows,'compact',compact,dict(setup,side=576,model=digest(lightweight)))
    del v2

    files=[asset('manga-light-colorizer/models/'+k+'.onnx') for k in ('v6_sam_encoder','v6_generator')]
    sam,gen=map(session,files)
    def light(g):
        source=cv2.resize(g,(512,512),interpolation=cv2.INTER_AREA).astype('f')/127.5-1
        image=cv2.resize((source+1)/2,(1024,1024),interpolation=cv2.INTER_LINEAR)
        coarse,fine=sam.run(None,{'rgb_input':np.repeat(image[None,None],3,1)})[:2]
        data=gen.run(None,dict(L_bw=source[None,None],sam_level0=coarse,sam_level1=fine,
                               wd14_embedding=np.zeros((1,1024),'f')))[0]
        check(np.isfinite(data).all())
        pixels=((data[0].transpose(1,2,0)+1)*127.5).clip(0,255).astype('uint8')
        return cv2.resize(pixels,g.shape[::-1],interpolation=cv2.INTER_LANCZOS4)
    infer(folder,rows,'light',light,dict(setup,side=512,models=list(map(digest,files))))
    del sam,gen

    cache={}
    infer(folder,rows,'sana',lambda g:back.sana(ROOT,g,42,cache,lambda:False),
          dict(setup,side=512,seed=42,steps=20,registry=digest(ROOT/'Config/context-weights.json')))


def painted(folder,rows):
    """Pinned upstream Sana Painted. No remote model lookup or partial state loads."""
    import os
    from importlib.util import module_from_spec,spec_from_file_location
    from unittest.mock import patch
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
    sys.path.insert(0,str(ROOT/'engine/studio_runtime/sana-pack'))
    import torch
    from torchvision.transforms.v2 import functional as vf
    import diffusers
    repo='sana-manga-coloring-v2/'
    script=asset(repo+'model.py')
    check(digest(script)=='d4149b69cabf4a5c44efa420809f3b0c70a6202613c64d5f09899c34d7a3b2bb')
    state=asset(repo+'ema_bf16.pt')
    base='Sana_600M_1024px_diffusers/'
    config=asset(base+'transformer/config.json')
    vae=asset(base+'vae/diffusion_pytorch_model.safetensors')
    asset(base+'vae/config.json')
    spec=spec_from_file_location('painted_offline',script)
    code=module_from_spec(spec)
    spec.loader.exec_module(code)
    torch.set_num_threads(4)
    torch.manual_seed(0)

    with local_gpu_job(ROOT),torch.inference_mode():
        # All weights are present in the published EMA. Construct only the base architecture.
        cls=code.SanaTransformer2DModel
        with patch.object(cls,'from_pretrained',side_effect=lambda *a,**kw: cls.from_config(read(config))):
            net=code.Colorizer()
        net.load_state_dict(torch.load(state,weights_only=True,map_location='cpu'),strict=True)
        net=net.to('cuda').eval()
        net.forward=torch.autocast('cuda',torch.bfloat16)(net.forward)
        decoder=code.AutoencoderDC.from_pretrained(str(vae.parent),torch_dtype=torch.bfloat16,
                     use_safetensors=True,local_files_only=True,low_cpu_mem_usage=False).to('cuda').eval()
        def render(g):
            dims=[max(32,round(d*16/min(g.shape))*32) for d in g.shape]
            bw=vf.pil_to_tensor(Image.fromarray(g).convert('RGB'))
            bw=vf.to_dtype(vf.resize(bw,dims,antialias=True),torch.float32,scale=True)
            data=code.sample(net,decoder,((bw-.5)*2)[None].cuda(),torch.ones(1,dtype=torch.long,device='cuda'),
                             steps=20,cfg=2.,shift=3.,sigma=3.,ink=1.,seed=0)
            check(bool(torch.isfinite(data).all()))
            return (data[0].clamp(0,1)*255).byte().permute(1,2,0).cpu().numpy()
        infer(folder,rows,'painted',render,dict(steps=20,seed=0,cfg=2.,shift=3.,sigma=3.,ink=1.,
            look='normal',short_side=512,registry=digest(SOURCE),diffusers=diffusers.__version__,torch=str(torch.__version__)))
        print('peak_torch_mib',torch.cuda.max_memory_allocated()//2**20,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('action',choices=['prepare','v5','cpu','painted'])
    cli.add_argument('--gallery',type=Path)
    args = cli.parse_args()
    folder = local(ROOT/'Logs',args.folder)
    if args.action=='prepare':
        if not args.gallery:
            cli.error('Specify --gallery relative to Result')
        return prepare(folder,args.gallery)
    rows=read(folder/'index.json')
    for row in rows:
        check(row['folder'].isdecimal())
        checked(row['scan'])
    if args.action=='v5':
        return v5(folder,rows)
    if args.action=='cpu':
        return cpu(folder,rows)
    if args.action=='painted':
        return painted(folder,rows)


if __name__=='__main__':
    main()
