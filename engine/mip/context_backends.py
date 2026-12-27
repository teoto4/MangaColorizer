"""Local-only candidate generation. Paths and digests are pinned at installation."""
from pathlib import Path
import json
import subprocess
import time

import cv2
import numpy as np
from PIL import Image

import registration
from .runtime import digest, local

MATTE = ('Convert the exact drawing to a flat semantic color segmentation mask. '
         'Fill ALL visible human skin including faces, arms, hands, legs, fingers and torsos in solid vivid GREEN. '
         'Hair is pure magenta. All fabric and clothing including shirts are vivid BLUE. '
         'Solid objects, environment and letters stay gray. No gradients. '
         'Preserve the exact layout, boundaries and ink lines of the reference. Only add these flat colors.')


def weights(root, keys, cache, *, pack='context'):
    file, folder = {
        'context': ('context-weights.json', 'context'),
        'portraits': ('portrait-weights.json', 'context'),
        'moss': ('moss-probe.json', 'moss-probe')
    }[pack]
    path = root/'Config'/file
    registry = json.loads(path.read_text('utf-8-sig'))
    resolved = {}
    for key in keys:
        spec = registry[key]
        loc = local(root/'models'/folder, Path(spec['name']))
        stat = loc.stat()
        stamp = (str(loc), stat.st_size, stat.st_mtime_ns, spec['sha256'], spec['bytes'])
        if stamp not in cache:
            if spec['bytes'] != stat.st_size or digest(loc) != spec['sha256']:
                raise ValueError(f'Bad context weight: {loc.name}')
            cache[stamp] = True
        resolved[key] = loc
    return resolved


def run_sd(root, gray, directory, seed, side, kind, cache):
    import paint
    w, h = paint.size(gray, side)
    source = directory/'source.png'
    dst = directory/(kind+'.png')
    Image.fromarray(gray).resize((w,h), Image.Resampling.LANCZOS).convert('RGB').save(source)
    model = root/'models'
    if kind == 'matte':
        cmd = ['--diffusion-model', model/'flux-2-klein-4b-Q8_0.gguf', '--llm', model/'Qwen3-4B-Q8_0.gguf',
               '--vae', model/'flux2-vae.safetensors', '--max-vram', '5', '--mmap']
        prompt = MATTE
    elif kind == 'panelpainter':
        files = weights(root, ('q4','mm','te','4s','pp','vae'), cache)
        cmd = ['--diffusion-model', files['q4'], '--llm', files['te'], '--llm_vision', files['mm'],
               '--vae', files['vae'], '--model-args', 'qwen_image_zero_cond_t=true',
               '--lora-model-dir', files['pp'].parent, '--flow-shift', '3', '--scheduler', 'simple',
               '--lora-apply-mode', 'forward', '--flash-attn', 'on', '--max-vram','10.5','--mmap']
        prompt = 'Color this panelpainter ' + ' '.join(f'<lora:{files[k].stem}:1.0>' for k in ('pp','4s'))
    else:
        raise ValueError('Unknown context model')
    cmd = [root/'engine/flux/sd-cli.exe', *cmd, '-r', source, '-W', w, '-H', h, '-p', prompt,
           '--cfg-scale','1','--steps','4','--sampling-method','euler','-s',seed,'-o',dst,'-t','5']
    with (directory/(kind+'.log')).open('wb') as log:
        subprocess.run(list(map(str,cmd)), stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
    with Image.open(dst) as image:
        if image.size != (w,h):
            raise ValueError('Bad candidate dimensions')
        return np.array(image.convert('RGB'))


def sana(root, gray, seed, cache, stop):
    """Sana manga int8, empty tag vector, no skip cache. Dispose before scheduling other models."""
    import onnxruntime as rt
    if max(gray.shape) > 2.8*min(gray.shape):
        raise ValueError('Page aspect ratio outside Sana memory budget')
    files = weights(root, ('sa'+str(i) for i in range(7)), cache)
    options = rt.SessionOptions()
    options.intra_op_num_threads = 4
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.log_severity_level = 3

    def load(i):
        return rt.InferenceSession(str(files['sa'+str(i)]), options, providers=['CPUExecutionProvider'])

    w,h = [max(32,32*round(x*16/min(gray.shape))) for x in gray.shape[::-1]]
    scan = Image.fromarray(gray).resize((w,h),Image.Resampling.BILINEAR)
    x = np.tile((np.asarray(scan,np.float32)/127.5-1)[None,None], (1,3,1,1))
    z = np.random.default_rng(seed).standard_normal((1,32,h//32,w//32), dtype=np.float32)
    code, feat = load(0).run(None, dict(bw=x))
    head, blocks, out = load(4), load(5), load(6)
    batch = 2 if head.get_inputs()[0].shape[0] == 2 else 1
    code = np.repeat(code,batch,axis=0)
    feat = np.repeat(feat,batch,axis=0)
    tags = np.zeros((batch,5),np.int64)

    def shift(t):
        return 3*t/(1+2*t)

    levels = np.r_[shift(np.linspace(1,shift(.001),20)),0].astype('f')
    for t, next_t in zip(levels, levels[1:]):
        if stop():
            raise InterruptedError('Context pass stopped')
        h0,_,enc,temb,emb = head.run(None,dict(z_t=np.repeat(z,batch,axis=0),z_bw=code,
                                      feat=feat,t=np.full(batch,t*1000,np.float32),tag_ids=tags))
        hidden, = blocks.run(None,dict(h0=h0,feat=feat,enc=enc,temb=temb))
        speed, = out.run(None,dict(hn=hidden,emb_t=emb,feat=feat))
        z += (next_t-t)*speed[:1]
    del head,blocks,out
    rgb, = load(1).run(None,dict(z=z,bw=x,ink=np.ones((1,),np.float32)))
    if not np.isfinite(rgb).all():
        raise ValueError('Sana returned non-finite colour')
    return np.rint(255*rgb[0].transpose(1,2,0)).clip(0,255).astype('uint8')


def align(gray, candidate):
    """Move the optional donor, never the source. Keep per-pixel confidence for local decisions."""
    aligned, stats = registration.align(gray, candidate)
    if stats['selected'] < .55:
        raise ValueError('Candidate lost page geometry')
    h,w = aligned.shape[:2]
    base = cv2.resize(gray,(w,h),interpolation=cv2.INTER_AREA)
    a = registration.gradients(base)
    b = registration.gradients(cv2.cvtColor(aligned, cv2.COLOR_RGB2GRAY))
    def mean(x):
        return cv2.boxFilter(np.sum(x*x,axis=2),-1,(39,39))
    error = mean(a-b)/(mean(a)+mean(b)+.03)
    confidence = np.clip((.83-error)*2.8,0,1)
    return (cv2.resize(aligned,gray.shape[::-1],interpolation=cv2.INTER_CUBIC),
            cv2.resize(confidence,gray.shape[::-1]), stats)


def proposals(root, gray, job, directory, cache, stop, *, include_sana):
    output, audit = {}, {}
    seed = int(job['config']['seed'])
    side = min(1152, int(job['config']['long_side']))
    for kind in (['matte','panelpainter','sana'] if include_sana else ['matte','panelpainter']):
        if stop():
            raise InterruptedError('Context pass stopped')
        # context_color.refine requires both matte and panelpainter. SANA
        # cannot replace either mandatory input.
        if (kind!='matte' and 'matte' not in output) or (kind=='sana' and 'panelpainter' not in output):
            audit[kind] = dict(skipped='missing-required-input', seconds=0.)
            continue
        start = time.perf_counter()
        try:
            print('Проверяю материалы ·',kind,flush=True)
            if kind == 'sana':
                candidate = sana(root,gray,seed,cache,stop)
                Image.fromarray(candidate).save(directory/'sana.png')
            else:
                candidate = run_sd(root,gray,directory,seed,side,kind,cache)
            rgb, confidence, meta = align(gray,candidate)
            audit[kind] = dict(alignment=meta, sha256=digest(directory/(kind+'.png')))
            output[kind] = rgb, confidence
        except InterruptedError:
            raise
        except Exception as exc:
            audit[kind] = dict(error=str(exc))
            print('Второй вариант недоступен',kind,exc,flush=True)
        audit[kind]['seconds'] = round(time.perf_counter()-start,3)
    return output,audit
