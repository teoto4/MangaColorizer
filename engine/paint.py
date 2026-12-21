from pathlib import Path
import sys, os, time, subprocess, tempfile, traceback, re
import json, hashlib, shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
from layout import layout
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

def flux(g,tmp,palette="",side=1152,seed=42):
    w,h=size(g,side)
    src=tmp/'source.png'
    dst=tmp/'paint.png'
    Image.fromarray(g).resize((w,h),Image.Resampling.LANCZOS).convert('RGB').save(src)
    prompt=('Colorize this exact monochrome manga page in full color. Professional Japanese digital manga coloring, beautiful rich harmonious anime colors, warm natural skin, distinct hair and eye colors, soft cel shading and atmospheric backgrounds. Keep identical colors for recurring characters and clothing across all panels. Preserve all original black ink strokes, panel layout, faces, poses, objects, text and white speech bubbles exactly. Only add color.')
    if palette: prompt+=" Palette: "+palette
    cmd=[str(ROOT/'engine/flux/sd-cli.exe'),'--diffusion-model',str(MODEL/'flux-2-klein-4b-Q8_0.gguf'),'--llm',str(MODEL/'Qwen3-4B-Q8_0.gguf'),'--vae',str(MODEL/'flux2-vae.safetensors'),'-r',str(src),'-W',str(w),'-H',str(h),'-p',prompt,'--cfg-scale','1','--steps','4','--sampling-method','euler','-s',str(seed),'-o',str(dst)]
    with (ROOT/'Logs/flux.log').open('ab') as log:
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

def plan(g,tmp):
    image=tmp/'vision.png'
    im=Image.fromarray(g)
    im.thumbnail((1400,1400))
    im.save(image)
    cmd=[str(ROOT/'engine/vision/llama-mtmd-cli.exe'),'--offline','-m',str(MODEL/'Qwen3-VL-4B-Instruct-Q5_K_M.gguf'),
         '--mmproj',str(MODEL/'mmproj-F16.gguf'),'--image',str(image),'-p',"You are the art director designing a vibrant full-color anime adaptation. Invent a distinctive colorful palette, never describe the grayscale source. Describe each recurring person by visible features and assign specific saturated colors to hair, eyes, clothing and accessories, warm peach skin. Distinguish animal fur from skin. Include setting colors and lighting. No gray or monochrome palettes. Return only English color assignments, up to 85 words.",
         '-n','180','-c','4096','-ngl','99','--temp','0']
    with (tmp/'vision.log').open('wb') as log:
        val=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=log,check=True,timeout=240).stdout.decode('utf8').strip()
    return ' '.join(val.split())[:750]

def protect(g,boxes):
    panels,text=boxes
    mask=g<=32
    # Keep bright paper connected to the outside of the page, excluding large open scenes.
    n,lab,stats,_=cv2.connectedComponentsWithStats((g>=246).astype('uint8'),8)
    if len(panels)>=2:
        ids=np.unique(np.r_[lab[0],lab[-1],lab[:,0],lab[:,-1]])
        ids=ids[(ids>0)&(stats[ids,4]<g.size*.38)]
        mask|=np.isin(lab,ids)
    for l,t,r,b in text:
        if (b-t)*(r-l)>.12*g.size: continue
        mask[t:b,l:r]=True
        values,counts=np.unique(lab[t:b,l:r],return_counts=True)
        for k,count in zip(values,counts):
            if k and count>.2*(r-l)*(b-t) and stats[k,4]<min(g.size*.12,9*(r-l)*(b-t)):
                x,y,w,h,_=stats[k]
                mask[y:y+h,x:x+w]|=lab[y:y+h,x:x+w]==k
    return mask

def finish(g,rgb,boxes,fast=False):
    a=merge(g,rgb,fast)
    mask=protect(g,boxes)
    a[mask]=g[mask,None]
    if a.shape!=(*g.shape,3) or np.any(a[mask]!=g[mask,None]):
        raise ValueError('Protected pixels changed')
    y=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    err=cv2.absdiff(y,g)
    return a,mask,dict(protected=int(mask.sum()),mean_luma_error=float(err.mean()),
        changed_over_24=int((err>24).sum()),ink_errors=int(np.any(a[g<=32]!=g[g<=32,None],axis=1).sum()))

def run(folder,result,fast=False,jpg=False):
    cfg=json.loads((ROOT/'Config/settings.json').read_text(encoding='utf-8-sig'))
    fast=fast or cfg['mode']=='fast'
    jpg=jpg or cfg['format'].lower() in ('jpg','jpeg')
    side=int(cfg['long_side'])
    if side not in (1024,1152,1280,1536): raise ValueError('long_side: 1024,1152,1280,1536')
    if cfg['mode'] not in ('quality','fast','palette','panels','semantic','balanced','classic','chapter'): raise ValueError('Unknown mode')
    stories={}
    previous={}
    recent=[]
    reviews={}
    log=ROOT/'Logs'/(time.strftime('%Y%m%d-%H%M%S')+'-'+str(os.getpid()))
    log.mkdir(parents=True,exist_ok=True)
    pages=sorted((p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png')),key=lambda p:re.sub(r'\d+',lambda m:m[0].zfill(12),str(p).lower()))
    if not pages:
        print('Добавьте PNG или JPG в папку input и запустите Start.')
        return 0
    failed=0
    for i,p in enumerate(pages,1):
        record=log/str(i)
        record.mkdir()
        try:
            print(f'[{i}/{len(pages)}] {p.name}',flush=True)
            t=time.perf_counter()
            g=read(p)
            with tempfile.TemporaryDirectory(dir=ROOT/'engine') as temp:
                tmp=Path(temp)
                boxes=layout(g)
                seed=int(cfg['seed'])
                info=dict(source=str(p),source_hash=hashlib.sha256(p.read_bytes()).hexdigest(),
                    config=cfg,fast=fast,jpg=jpg,boxes=boxes,version='1.7',
                    artifacts=hashlib.sha256((ROOT/'artifacts.json').read_bytes()).hexdigest())
                palette=''
                if not fast and cfg['mode']=='palette':
                    palette=plan(g,tmp)
                story=not fast and cfg['mode']=='chapter'
                pinned=None
                context={}
                cache=None
                if story:
                    import chapter
                    import continuity
                    bank=list(stories.get(p.parent,[]))
                    print('Сопоставляю героев с предыдущими страницами...',flush=True)
                    try:
                        guard=cfg.get('detail_guard',True)
                        state=chapter.prepare(g,boxes,bank,guard)
                        info['chapter']=state
                        palette=state['prompt']
                        pin=ROOT/'Logs'/'anchors'/(info['source_hash']+'.png')
                        if pin.exists():
                            with Image.open(pin) as im:
                                if im.size==g.shape[::-1]:pinned=np.array(im.convert('RGB'))
                        state['approved']=pinned is not None
                    except Exception as exc:
                        info['chapter_error']=str(exc)
                        story=False
                info['palette']=palette
                classic=not fast and cfg['mode']=='classic'
                balanced=not fast and cfg['mode'] in ('balanced','chapter')
                rgb=pinned if pinned is not None else (quick(g) if fast else flux(g,tmp,palette,1152 if classic else side,seed))
                if classic:info['used_side']=1152
                if balanced and pinned is None:
                    from registration import align
                    rgb,check=align(g,rgb)
                    info['alignment']=check
                    info['used_side']=side
                    if check['selected']<.58:
                        alt=tmp/'retry'
                        alt.mkdir()
                        alt_side=1024 if side==1152 else 1152
                        try:
                            retry,score=align(g,flux(g,alt,palette,alt_side,seed))
                            info['retry']=score
                            if score['selected']>check['selected']+.02:
                                rgb=retry
                                info['used_side']=alt_side
                                check=score
                        except (OSError,ValueError,subprocess.SubprocessError,cv2.error) as error:
                            info['retry_error']=str(error)
                    info['selected_score']=check['selected']
                    info['review_suggested']=check['selected']<.58
                    if info['review_suggested']:
                        print('Возможное смещение цвета. Проверьте результат в Fix.cmd.',flush=True)
                if not fast and cfg['mode']=='panels':
                    rgb=cv2.resize(rgb,g.shape[::-1],interpolation=cv2.INTER_CUBIC)
                    for j,(l,t,r,b) in enumerate(boxes[0]):
                        if min(r-l,b-t)<64: continue
                        sub=tmp/str(j)
                        sub.mkdir()
                        crop=flux(g[t:b,l:r],sub,palette,1152,seed)
                        rgb[t:b,l:r]=cv2.resize(crop,(r-l,b-t))
                if balanced or classic:
                    from registration import protect_text
                    mask=protect_text(g,boxes) if balanced else g<=32
                    a=merge(g,rgb,False) if pinned is None else pinned.copy()
                    a[mask]=g[mask,None]
                    if story:
                        try:
                            if cfg['save_intermediates']:Image.fromarray(a).save(tmp/'page.png')
                            chapter.learn(g,a,state,bank,tmp,pinned is not None)
                            if pinned is None:
                                if cfg.get('panel_context',True):
                                    try:
                                        print('Проверяю место и освещение по кадрам...',flush=True)
                                        context=continuity.analyze(g,boxes[0],state,tmp,previous.get(p.parent,{}))
                                    except Exception as exc:
                                        state['context_error']=str(exc)
                                print('Уточняю небольшие кадры...',flush=True)
                                limit=max(0,min(12,int(cfg.get('detail_panels',3))))
                                a=chapter.details(g,a,boxes,mask,state,tmp,flux,merge,seed,limit,guard)
                                if cfg['save_intermediates']:Image.fromarray(a).save(tmp/'details.png')
                            if cfg.get('repeat_art',True):
                                try:
                                    features=continuity.fingerprint(g)
                                    history=[entry for parent,entry in recent if parent==p.parent]
                                    found=continuity.match(features,history) if pinned is None else None
                                    if found:
                                        a,state['repeat']=continuity.transfer(g,a,mask,found)
                                except Exception as exc:
                                    state['match_error']=str(exc)
                            if pinned is None and cfg.get('spot_check',True):
                                try:
                                    print('Проверяю локальные цветовые пятна...',flush=True)
                                    if cfg['save_intermediates']:Image.fromarray(a).save(tmp/'before_check.png')
                                    a=continuity.inspect(g,a,mask,boxes[0],state,tmp,flux,merge,seed)
                                except Exception as exc:
                                    state['inspection_error']=str(exc)
                            a[mask]=g[mask,None]
                            if cfg.get('repeat_art',True) and 'match_error' not in state:
                                try:
                                    cache=continuity.remember(g,a,features,info['source_hash'],pinned is not None)
                                except Exception as exc:
                                    state['memory_error']=str(exc)
                        except Exception as exc:
                            info['chapter_error']=str(exc)
                            story=False
                    if a.shape!=(*g.shape,3) or np.any(a[mask]!=g[mask,None]):
                        raise ValueError('Protected pixels changed')
                    err=cv2.absdiff(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY),g)
                    metrics=dict(protected=int(mask.sum()),mean_luma_error=float(err.mean()),
                                 changed_over_24=int((err>24).sum()),ink_errors=int(np.any(a[g<=32]!=g[g<=32,None],axis=1).sum()))
                else:
                    a,mask,metrics=finish(g,rgb,boxes,fast)
                if not fast and cfg['mode']=='semantic':
                    from semantic import process
                    a,info['semantic']=process(g,a,boxes,mask,tmp,flux,side,seed,cfg.get('scene_check',True))
                    err=cv2.absdiff(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY),g)
                    metrics.update(mean_luma_error=float(err.mean()),changed_over_24=int((err>24).sum()),
                                   ink_errors=int(np.any(a[g<=32]!=g[g<=32,None],axis=1).sum()))
                info.update(metrics)
                image=Image.fromarray(a)
                if cfg['save_intermediates']:
                    shutil.copytree(tmp,record/'stages')
                    Image.fromarray(rgb).save(record/'color.png')
                    Image.fromarray(mask).save(record/'protected.png')
                ext='.jpg' if jpg else '.png'
                file=tmp/('finished'+ext)
                image.save(file,quality=97,subsampling=0)
                dest=result/p.relative_to(folder).parent
                final=story and not jpg and cfg.get('chapter_review',False)
                if final:
                    publish_to=dest
                    dest=record/'draft'
                dest.mkdir(parents=True,exist_ok=True)
                for n in range(1,100000):
                    name=p.stem+('' if n==1 else f' ({n})')+ext
                    try:
                        file.rename(dest/name)
                        break
                    except FileExistsError: continue
                else: raise FileExistsError(p.name)
            info.update(output=str((dest/name).resolve()),seconds=time.perf_counter()-t,
                        output_hash=hashlib.sha256((dest/name).read_bytes()).hexdigest())
            if final:
                info.update(draft=info.pop('output'),draft_hash=info.pop('output_hash'))
                (record/'draft.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
                reviews.setdefault(p.parent,[]).append((record,info,publish_to))
            else:
                (record/'run.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
            if story:
                stories[p.parent]=bank
                previous[p.parent]=context
                if cache is not None:
                    recent.append((p.parent,cache))
                    del recent[:-24]
                    while recent and sum(v['gray'].nbytes+v['color'].nbytes for _,v in recent)>256*1024**2:
                        recent.pop(0)
            print(f'Готово за {time.perf_counter()-t:.1f} с — {name}',flush=True)
        except Exception:
            previous.pop(p.parent,None)
            (record/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
            failed+=1
            traceback.print_exc()
    if reviews:
        import review
        print('Сверяю цвета по всей главе. Сохраняю проверенные PNG...',flush=True)
        for entries in reviews.values():
            failed+=review.publish(entries,ROOT,read)
    print(f'Сохранено в Result — {len(pages)-failed} из {len(pages)}')
    return int(bool(failed))

if __name__=='__main__':
    sys.exit(run(ROOT/'input',ROOT/'Result','--fast' in sys.argv,'--jpg' in sys.argv))
