from pathlib import Path
import sys, os, time, subprocess, tempfile, traceback, re
import numpy as np
from PIL import Image, ImageOps
import cv2, onnxruntime as rt
ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/'models'
session=None

def size(g,n):
    return tuple(max(32,round(d*n/max(g.shape)/32)*32) for d in g.shape[::-1])

def quick(g):
    global session
    if session is None:
        opt=rt.SessionOptions()
        opt.log_severity_level=3
        opt.enable_mem_pattern=False
        session=rt.InferenceSession(str(MODEL/'color.onnx'),opt,providers=['DmlExecutionProvider','CPUExecutionProvider'])
        print(session.get_providers()[0],flush=True)
    sm=cv2.resize(g,size(g,768),interpolation=cv2.INTER_AREA)
    h,w=g.shape
    scale=min(1,1800/max(h,w))
    gray=cv2.resize(g,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    def tensor(x): return x[None,None].astype('f')/255
    a=session.run(None,dict(gray=tensor(gray),small=tensor(sm)))[0]
    if not np.isfinite(a).all(): raise ValueError('ONNX returned invalid values')
    return np.round(a[0].transpose(1,2,0)*255).clip(0,255).astype('uint8')

def flux(g,tmp):
    w,h=size(g,1152)
    src=tmp/'source.png'
    dst=tmp/'paint.png'
    Image.fromarray(g).resize((w,h),Image.Resampling.LANCZOS).convert('RGB').save(src)
    prompt=('Colorize this exact monochrome manga page in full color. Professional Japanese digital manga coloring, beautiful rich harmonious anime colors, warm natural skin, distinct hair and eye colors, soft cel shading and atmospheric backgrounds. Keep identical colors for recurring characters and clothing across all panels. Preserve all original black ink strokes, panel layout, faces, poses, objects, text and white speech bubbles exactly. Only add color.')
    cmd=[str(ROOT/'engine/flux/sd-cli.exe'),'--diffusion-model',str(MODEL/'flux-2-klein-4b-Q8_0.gguf'),'--llm',str(MODEL/'Qwen3-4B-Q8_0.gguf'),'--vae',str(MODEL/'flux2-vae.safetensors'),'-r',str(src),'-W',str(w),'-H',str(h),'-p',prompt,'--cfg-scale','1','--steps','4','--sampling-method','euler','-s','42','-o',str(dst)]
    with (ROOT/'engine/flux.log').open('ab') as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=420)
    with Image.open(dst) as im: return np.array(im.convert('RGB'))

def merge(g,rgb,fast):
    h,w=g.shape
    rgb=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_CUBIC)
    out=np.empty_like(rgb)
    for start in range(0,h,512):
        sl=slice(start,start+512)
        src=g[sl]
        lum=cv2.cvtColor(cv2.cvtColor(src,cv2.COLOR_GRAY2RGB),cv2.COLOR_RGB2LAB)[:,:,0].astype('f')
        lab=cv2.cvtColor(rgb[sl],cv2.COLOR_RGB2LAB).astype('f')
        if fast:
            lab[:,:,1:]=128+(lab[:,:,1:]-128)*1.17
        else:
            c=np.linalg.norm(lab[:,:,1:]-128,axis=2)
            blend=np.clip(c/15,0,1)*np.clip((lum-35)/160,0,1)*0.28
            lum+=blend*np.clip(lab[:,:,0]-lum,-85,20)
        # Reduce transfer near ink and wherever the rendered image introduced dark shapes.
            delta=lab[:,:,1:]-128
            strength=0.98-0.60*np.clip((lum-lab[:,:,0]-88)/75,0,1)
            lab[:,:,1:]=128+delta*strength[:,:,None]
        lab[:,:,0]=lum
        block=cv2.cvtColor(lab.round().clip(0,255).astype('uint8'),cv2.COLOR_LAB2RGB)
        mask=src<=32
        block[mask]=src[mask,None]
        out[sl]=block
    return out

def read(path):
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im)
        if 'A' in im.getbands() or 'transparency' in im.info:
            rgba=im.convert('RGBA')
            im=Image.new('RGB',rgba.size,'white')
            im.paste(rgba,mask=rgba.getchannel('A'))
        return np.array(im.convert('L'))

def run(folder,result,fast=False,jpg=False):
    pages=sorted((p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png')),key=lambda p:re.sub(r'\d+',lambda m:m[0].zfill(12),str(p).lower()))
    if not pages:
        print('Добавьте PNG или JPG в папку input и запустите Start.')
        return 0
    failed=0
    for i,p in enumerate(pages,1):
        try:
            print(f'[{i}/{len(pages)}] {p.name}',flush=True)
            t=time.perf_counter()
            g=read(p)
            with tempfile.TemporaryDirectory(dir=ROOT/'engine') as temp:
                tmp=Path(temp)
                rgb=quick(g) if fast else flux(g,tmp)
                image=Image.fromarray(merge(g,rgb,fast))
                ext='.jpg' if jpg else '.png'
                file=tmp/('finished'+ext)
                image.save(file,quality=97,subsampling=0)
                dest=result/p.relative_to(folder).parent
                dest.mkdir(parents=True,exist_ok=True)
                for n in range(1,100000):
                    name=p.stem+('' if n==1 else f' ({n})')+ext
                    try:
                        file.rename(dest/name)
                        break
                    except FileExistsError: continue
                else: raise FileExistsError(p.name)
            print(f'Готово за {time.perf_counter()-t:.1f} с — {name}',flush=True)
        except Exception:
            failed+=1
            traceback.print_exc()
    print(f'Сохранено в Result — {len(pages)-failed} из {len(pages)}')
    return int(bool(failed))

if __name__=='__main__':
    sys.exit(run(ROOT/'input',ROOT/'Result','--fast' in sys.argv,'--jpg' in sys.argv))

