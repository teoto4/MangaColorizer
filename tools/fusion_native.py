"""Generate new colour donors on the source pixel grid. Never scale the scan."""
from pathlib import Path
import json
import subprocess
import sys
import time

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from colour_trial import read,save,checked,check,entry
from mip.runtime import digest,local_gpu_job,local
from mip import moss_native
import acquire_fusion as acquire
import paint

FLUX_GRID='flux-native-dgl-2'


def pad_size(size,quantum):
    check(quantum in (16,32) and min(size)>=320)
    return tuple((n+quantum-1)//quantum*quantum for n in size)


def pad(scan,size):
    w,h=size
    check(scan.ndim==2 and scan.dtype==np.uint8 and h>=scan.shape[0] and w>=scan.shape[1])
    return np.pad(scan,((0,h-scan.shape[0]),(0,w-scan.shape[1])),mode='edge')


def flux_setup():
    signature=acquire.flux_signature()
    del signature['side']
    # Preserve the exact prompt used for the archived FLUX layer.
    signature.update(grid=FLUX_GRID,driver=digest(Path(__file__)))
    return signature


def graph(model,source,output,w,h,prompt,seed):
    """Feed the padded RGB image directly to the VAE without the CLI reference downscale."""
    variables=dict(model_path=str(model/'flux-2-klein-4b-Q8_0.gguf'),encoder_path=str(model/'Qwen3-4B-Q8_0.gguf'),
                   vae_path=str(model/'flux2-vae.safetensors'),page=str(source),destination=str(output),
                   description=prompt,width=int(w),height=int(h),seed=int(seed))
    params='\n'.join('    '+name+' = '+json.dumps(value,ensure_ascii=False) for name,value in variables.items())
    return '# version: 0.0.0\nvar {\n'+params+'''
}

fn main() {
    net = load_dit(model_path, family = "flux2_klein")
    encoder = load_text_encoder(encoder_path, family = "flux2_klein")
    vae = load_vae(vae_path, family = "flux2_klein")
    pixels = image::to_f32(image::load(page, channels = 3), channels = 3)
    source_shape = tensor::shape(pixels)
    encoding_rng = make_rng("cuda", seed = seed)
    reference = vae_to_dit_latents(vae, vae_encode(vae, pixels, rng = encoding_rng))
    prior = tensor::zeros(latent_shape(vae, width = width, height = height))
    ref_shape = tensor::shape(reference)
    target_shape = tensor::shape(prior)
    text = encode_prompt(encoder, description, width = width, height = height, clip_skip = -1)
    positive = predictor(net, text, guidance = 3.5, ref_latents = [reference], ref_index_mode = "increase")
    negative = predictor(net, text, guidance = 3.5, ref_latents = [reference], ref_index_mode = "increase")
    denoiser = cfg(positive, negative, scale = 1.0)
    sigmas = make_sigmas(denoiser, latent = prior, steps = 4, scheduler = "flux2")
    rng = make_rng("cuda", seed = seed)
    initial = add_noise(denoiser, prior, tensor::randn_like(prior, rng = rng), sigma = sigmas[0])
    latent = sample(initial, sigmas, predict = denoiser, method = "euler", rng = rng, eta = 0.0)
    output = vae_decode(vae, dit_to_vae_latents(vae, latent))
    saved = image::save(destination, output)
    return {source_shape = source_shape, ref_shape = ref_shape, target_shape = target_shape, saved = saved}
}
'''


def flux(dest,scan,signature):
    sha=scan['sha256']
    with Image.open(checked(scan)) as im:
        check(im.mode=='L')
        gray=np.array(im)
    size=gray.shape[::-1]
    w,h=pad_size(size,32)
    check(w*h<=2640*1040 and max(w,h)<=2400,'Native FLUX needs a tiled input')
    start=time.perf_counter()
    with local_gpu_job(ROOT):
        dest.mkdir(exist_ok=False)
        src=dest/'source.png'
        dst=dest/'padded.png'
        Image.fromarray(pad(gray,(w,h))).convert('RGB').save(src)
        model=ROOT/'models'
        prompt=('Colorize this exact monochrome manga page in full color. Professional Japanese digital manga coloring, beautiful rich harmonious anime colors, warm natural skin, distinct hair and eye colors, soft cel shading and atmospheric backgrounds. Keep identical colors for recurring characters and clothing across all panels. Preserve all original black ink strokes, panel layout, faces, poses, objects, text and white speech bubbles exactly. Only add color.')
        program=dest/'native.dgl'
        with program.open('x',encoding='utf8') as f:
            f.write(graph(model,src,dst,w,h,prompt,signature['seed']))
        cmd=[str(ROOT/'engine/flux/sd-cli.exe'),'-M','dgl','--script',str(program),'--autodl','off','--log-level','debug']
        names=('source_shape','ref_shape','target_shape')
        for name in names:
            cmd.extend(['--tensor',name,str(dest/(name+'.npy'))])
        with (dest/'inference.log').open('xb') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900,cwd=ROOT)
    shapes={name:np.load(dest/(name+'.npy'),allow_pickle=False).reshape(-1).astype(int).tolist() for name in names}
    check(shapes['ref_shape']==shapes['target_shape'],'Reference was resampled internally')
    check(shapes['source_shape']==[w,h,3,1],'Unexpected VAE input')
    check(shapes['ref_shape']==[w//16,h//16,128,1],'Unexpected FLUX.2 reference dimensions')
    with Image.open(dst) as im:
        check(im.size==(w,h) and im.mode=='RGB','FLUX output did not match the padded grid')
        raw=im.crop((0,0,*size))
        check(np.asarray(raw).std()>4)
        with (dest/'paint.png').open('xb') as f:
            raw.save(f,format='PNG')
    check(digest(checked(scan))==sha)
    save(dest/'flux.json',entry(dest/'paint.png',scan=sha,params=signature,size=list(size),padded=[w,h],
                                 source=entry(src),uncropped=entry(dst),prompt=prompt,graph=entry(program),shapes=shapes,
                                 elapsed=round(time.perf_counter()-start,3)))


def stage(dest,row):
    import fusion_donors as feed
    src=feed.validate(row)
    data=row['layers']
    check(not row['colour'])
    for k in ('scan','flux','raw'):
        if k in data:
            checked(data[k])
    work=dest/'1'
    work.mkdir(parents=True,exist_ok=True)
    page=Image.fromarray(paint.read(src))
    check(list(page.size)==row['size'] and page.mode=='L')
    item=dict(folder='1',source=row['source'],name=row['name'],size=row['size'],scan=feed.scan_copy(work/'scan.png',page))
    manifest=dest/'selection.json'
    if manifest.exists():
        check(read(manifest)==[item])
    else:
        save(manifest,[item])
    return item


def run_moss(path,scan):
    """Use the original Native probe for pages within its previous tested envelope."""
    with Image.open(checked(scan)) as im:
        size=im.size
    try:
        moss_native.geometry(*size)
        expanded=False
    except ValueError:
        moss_native.full_geometry(*size)
        expanded=True
    if not (path/'native.json').exists():
        check(not path.exists(),'Incomplete MOSS donor. Check the original job before proceeding.')
        if expanded:
            args=[ROOT/'engine/studio_runtime/py/python.exe','-B','-u','-X','utf8',
                  ROOT/'tools/probe_moss_native.py',checked(scan).relative_to(ROOT/'Logs'),
                  path.relative_to(ROOT/'Logs'),'--full','--hot','6']
            with (path.parent/'native.log').open('ab') as log:
                subprocess.run(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1400)
        else:
            acquire.acquire_native(path,scan)
    data=read(path/'native.json')
    check(data['version']==(moss_native.FULL_VERSION if expanded else moss_native.VERSION))
    check(data['padded']==list(moss_native.full_geometry(*size)) and data['size']==list(size))
    check(data['sha256']==digest(path/'raw.png') and data['source']==checked_digest(scan))
    with Image.open(path/'raw.png') as im:
        check(im.mode=='RGB' and im.size==size)
    return data


def checked_digest(scan):
    checked(scan)
    return scan['sha256']


def blend_piece(accum,weights,rect,pixels):
    l,t,r,b=rect
    h,w=weights.shape
    check(pixels.shape==(b-t,r-l,3))
    row=np.ones(r-l,'f')
    col=np.ones(b-t,'f')
    ramp=.5-.5*np.cos((np.arange(64,dtype='f')+.5)*(np.pi/64))
    if l>0:
        row[:64]=ramp
    if r<w:
        row[-64:]=ramp[::-1]
    if t>0:
        col[:64]=ramp
    if b<h:
        col[-64:]=ramp[::-1]
    coef=col[:,None]*row[None,:]
    weights[t:b,l:r]+=coef
    accum[t:b,l:r]+=coef[:,:,None]*pixels


def tiled(path,scan,size,rects):
    start=time.perf_counter()
    width,height=size
    total=np.zeros((height,width,3),'f')
    weights=np.zeros((height,width),'f')
    path.mkdir(exist_ok=True)
    records=[]
    common=None
    with Image.open(checked(scan)) as src:
        for index,box in enumerate(rects):
            group=path/str(index)
            group.mkdir(exist_ok=True)
            from fusion_donors import scan_copy
            tile=scan_copy(group/'scan.png',src.crop(box))
            sub=group/'native'
            proof=run_moss(sub,tile)
            if common is None:
                common=proof['weights']
            check(proof['weights']==common)
            records.append(dict(rect=list(box),scan=tile,receipt=entry(sub/'native.json')))
            with Image.open(sub/'raw.png') as im:
                blend_piece(total,weights,box,np.asarray(im))
    check(float(weights.min())>.99)
    pixels=np.rint(total/weights[...,None]).clip(0,255).astype('uint8')
    raw=path/'raw.png'
    if raw.exists():
        with Image.open(raw) as im:
            check(np.array_equal(pixels,np.asarray(im)))
    else:
        with raw.open('xb') as f:
            Image.fromarray(pixels).save(f,format='PNG')
    result=dict(version=moss_native.TILE_VERSION,source=checked_digest(scan),size=list(size),sha256=digest(raw),
                tiles=records,weights=common,elapsed=round(time.perf_counter()-start,3),driver=digest(Path(__file__)))
    save(path/'native.json',result)
    return result


def moss(dest,scan):
    with Image.open(checked(scan)) as im:
        size=im.size
    rects=moss_native.tiles(*size)
    if len(rects)==1:
        proof=run_moss(dest,scan)
    else:
        if not (dest/'native.json').exists():
            tiled(dest,scan,size,rects)
        proof=read(dest/'native.json')
        check(proof['version']==moss_native.TILE_VERSION and proof['size']==list(size))
        check(proof['source']==checked_digest(scan) and digest(dest/'raw.png')==proof['sha256'])
        check([z['rect'] for z in proof['tiles']]==[list(box) for box in rects])
        for z in proof['tiles']:
            checked(z['scan'])
            piece=checked(z['receipt'])
            check(digest(piece.parent/'raw.png')==read(piece)['sha256'])
    return entry(dest/'raw.png',elapsed=proof['elapsed'],scan=proof['source'],proof=digest(dest/'native.json'))


def verify_flux(work,item):
    layer=acquire.receipt(item,work,'flux')
    if layer['params'].get('grid')==FLUX_GRID:
        size=tuple(item['size'])
        check(layer['size']==list(size) and layer['padded']==list(pad_size(size,32)))
        w,h=layer['padded']
        check(checked(layer['graph'])==work/'native.dgl')
        check(layer['shapes']['source_shape']==[w,h,3,1])
        check(layer['shapes']['ref_shape']==layer['shapes']['target_shape']==[w//16,h//16,128,1])
        for key in ('ref_shape','target_shape','source_shape'):
            check(np.load(work/(key+'.npy'),allow_pickle=False).reshape(-1).tolist()==layer['shapes'][key])
        with Image.open(checked(item['scan'])) as scan, Image.open(checked(layer['source'])) as src:
            check(src.size==tuple(layer['padded']) and src.crop((0,0,*size)).tobytes()==scan.convert('RGB').tobytes())
        with Image.open(checked(layer['uncropped'])) as padded,Image.open(checked(layer)) as raw:
            check(raw.size==size and raw.tobytes()==padded.crop((0,0,*size)).tobytes())
    return layer
