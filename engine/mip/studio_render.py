"""Local multi-reference rendering and measurable candidate signals."""
from pathlib import Path
import shutil
import subprocess
import threading

import cv2
import numpy as np
from PIL import Image, ImageDraw

import direction
import pose
import semantic as s

from .runtime import digest


MODEL = ('flux-2-klein-4b-Q8_0.gguf','Qwen3-4B-Q8_0.gguf','flux2-vae.safetensors')
VIEWS = {'front':'front view','side':'strict side profile facing left',
         'back':'rear view facing away, no visible face','angle':'three-quarter view facing left',
         'face':'head and shoulders portrait'}
POSES = {'stand':'relaxed standing','step':'taking a step, one knee forward',
         'reach':'reaching out with one arm while shifting weight to one leg',
         'seat':'seated with both feet visible'}
EXPRESSIONS = {'neutral':'neutral','smile':'subtle smile','concern':'concerned',
               'angry':'angry','surprise':'surprised','tears':'crying with tears','ahegao':'mature adult ahegao'}


def geometry(view, stance, size):
    """A generic pose diagram used as a separate image reference."""
    w,h=size
    head=(.50,.15); shoulders=[(.39,.27),(.61,.27)]; hips=[(.44,.55),(.56,.55)]
    elbows=[(.34,.42),(.66,.42)]; hands=[(.34,.58),(.66,.58)]
    knees=[(.43,.73),(.57,.73)]; feet=[(.42,.91),(.58,.91)]
    face=view=='face'
    if stance=='step':
        knees=[(.36,.72),(.61,.76)];feet=[(.32,.89),(.67,.92)]
        elbows=[(.36,.44),(.65,.39)];hands=[(.41,.57),(.72,.49)]
    elif stance=='reach':
        head=(.46,.16);elbows=[(.36,.43),(.76,.33)];hands=[(.36,.57),(.88,.27)]
        knees=[(.42,.72),(.60,.76)];feet=[(.37,.91),(.64,.89)]
    elif stance=='seat':
        head=(.50,.19);hips=[(.44,.58),(.56,.58)]
        knees=[(.35,.68),(.62,.68)];feet=[(.34,.87),(.64,.87)]
        elbows=[(.37,.45),(.64,.45)];hands=[(.38,.65),(.62,.65)]
    def transform(p):
        x,y=p
        if view=='side':x=.5+(x-.5)*.49+(y-.5)*.055
        elif view=='angle':x=.5+(x-.5)*.78+(y-.5)*.045
        if face:x,y=.5+(x-.5)*2,.35+(y-.15)*2.1
        return int(x*w),int(y*h)
    image=Image.new('RGB',size,(242,242,242))
    draw=ImageDraw.Draw(image)
    def line(points):
        draw.line([transform(p) for p in points],fill=(116,135,150),width=max(3,w//108))
    x,y=transform(head)
    rx=int(.055*w*(2 if face else 1)); ry=int(.059*h*(2 if face else 1))
    draw.ellipse((x-rx,y-ry,x+rx,y+ry),outline=(116,135,150),width=max(3,w//108))
    line([(head[0],head[1]+.06),(.50,.26)])
    line(shoulders)
    for k in range(2):
        line([shoulders[k],elbows[k],hands[k]])
        line([shoulders[k],hips[k],knees[k],feet[k]])
    line(hips)
    return image


def prompt(card, outfit, view, stance, expression, use_geometry=True, use_reference=True):
    from .studio_cards import effective_palette
    colors={**card['palettes']['assumed'],**effective_palette(card,outfit)}
    values=[]
    for key in ('hair','eyes','skin'):
        if colors.get(key):
            name,code=direction.swatch(colors[key])
            values.append(f'{key}: {name}'+(f' (#{code})' if code else ''))
    if outfit and outfit.get('description'):
        values.append('Clothing: '+direction.describe_clothes(outfit['description']))
    elif card.get('guide_clothes'):
        values.append('Clothing: '+direction.describe_clothes(card['guide_clothes']))
    role={'woman':'adult woman','man':'male character'}.get(card['person'],'person')
    framing='A single complete head-to-toe figure with both shoes visible' if view!='face' else 'One clean head and shoulders portrait'
    detail=card.get('features','')
    return ' '.join(filter(None,[
        f'{framing}, {VIEWS[view]}, {POSES[stance]}, {EXPRESSIONS[expression]} expression.',
        f'Depict the same {role} as in the original manga references.' if use_reference else f'Depict a {role}.',
        'Use the pose diagram only for joint positions and framing. Do not copy its lines, symbols or colors.' if use_geometry else '',
        'Match the reference facial structure, hairstyle, body proportions and hand ink linework.',
        'Match the original hand-drawn manga line weight and hatching. Subtle flat colors and cel shading.',
        'Use a plain light gray background. One figure, no borders, text, props or extra people.',
        'Keep all visible clothing details. Keep the character fully dressed. Infer unseen details conservatively.',
        detail,
        '. '.join(values)+'.' if values else '',
    ]))


def vram_monitor(stop, peaks):
    smi=shutil.which('nvidia-smi')
    if not smi:
        return
    while not stop.is_set():
        try:
            sample=subprocess.run([smi,'--query-gpu=memory.used','--format=csv,noheader,nounits'],
                                  check=True,capture_output=True,text=True,timeout=4)
            peaks.extend(int(v) for v in sample.stdout.splitlines() if v.strip().isdigit())
        except (OSError,ValueError,subprocess.SubprocessError):
            return
        stop.wait(.65)


def model_versions(root):
    import json
    sources=json.loads((root/'artifacts.json').read_text('utf-8-sig'))
    if isinstance(sources,dict):
        sources=sources.get('artifacts',[])
    result={}
    for row in sources:
        path=row.get('path') or row.get('name','')
        name=Path(path).name
        if name in MODEL and row.get('sha256'):
            result[name]=row['sha256']
    return {f:result.get(f) or digest(root/'models'/f) for f in MODEL}


def render(root, folder, references, text, view, stance, seed, *, guide_image=True, resolution=None, ref_size=(560,600)):
    folder.mkdir(parents=True,exist_ok=False)
    size=resolution or ((640,896) if view!='face' else (640,640))
    target=folder/'candidate.png'
    exe=root/'engine/flux/sd-cli.exe'
    cmd=[str(exe),'--diffusion-model',str(root/'models'/MODEL[0]),
         '--llm',str(root/'models'/MODEL[1]),'--vae',str(root/'models'/MODEL[2]),
         '-W',str(size[0]),'-H',str(size[1]),'-p',text,'--cfg-scale','1','--steps','4',
         '--sampling-method','euler','-s',str(seed),'-o',str(target)]
    inputs=[]
    for i,ref in enumerate(references):
        name=folder/f'reference-{i+1}.png'
        image=ref.convert('RGB')
        image.thumbnail(ref_size)
        image.save(name)
        cmd.extend(('-r',str(name)))
        inputs.append(dict(file=name.name,sha256=digest(name)))
    if guide_image:
        name=folder/'pose.png'
        geometry(view,stance,size).save(name)
        cmd.extend(('-r',str(name)))
        inputs.append(dict(file=name.name,sha256=digest(name)))
    stop=threading.Event()
    peaks=[]
    observer=threading.Thread(target=vram_monitor,args=(stop,peaks),daemon=True)
    observer.start()
    try:
        with (folder/'flux.log').open('wb') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=420)
    finally:
        stop.set()
        observer.join(5)
    with Image.open(target) as im:
        if im.size!=size:
            raise ValueError('Размер кандидата не совпадает с заданием.')
        im.verify()
    return dict(image_sha256=digest(target),references=inputs,seed=seed,steps=4,
                width=size[0],height=size[1],cfg=1,sampler='euler',models=model_versions(root),
                binary_sha256=digest(exe),peak_total_vram_mib=max(peaks) if peaks else None)


def evaluate(target, match, view, others=()):
    with Image.open(target) as im:
        rgb=np.asarray(im.convert('RGB'))
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    bodies,faces=s.detect(gray)
    if not bodies and view!='face':
        # The manga panel detector can miss an isolated full figure on flat grey.
        perimeter=np.concatenate((gray[:,0],gray[:,-1],gray[0]))
        if np.percentile(perimeter,80)-np.percentile(perimeter,20)<14:
            ink=(np.abs(gray.astype('f')-np.median(perimeter))>33).astype('uint8')
            count,_,stats,_=cv2.connectedComponentsWithStats(ink,8)
            if count>1:
                x,y,w,h,n=map(int,stats[1+np.argmax(stats[1:,4])])
                if h>.55*gray.shape[0] and n>.045*gray.size:
                    bodies=[[x,y,x+w,y+h]]
                    method='neutral-background silhouette'
                else:method='none'
            else:method='none'
        else:method='none'
    else:method='manga detector' if bodies else 'none'
    result=dict(bodies=len(bodies),faces=len(faces),face_distance=None,other_distance=None,
                full_body_joints=False,observations=[],body_method=method,face_method=None)
    if len(bodies)==1 and view!='face':
        joints=pose.skeleton(gray,bodies[0])
        result['full_body_joints']=bool(min(joints[k,2] for k in (5,6,11,12,15,16))>=.34)
        if not faces and view not in ('back','side') and joints[0,2]>=.40:
            x,y,r,b=bodies[0]
            head=max(12,round((b-y)*.074))
            u,v=map(int,joints[0,:2])
            if x<=u<r and y<=v<y+.30*(b-y):
                faces=[[max(0,u-head),max(0,v-head),min(gray.shape[1],u+head),min(gray.shape[0],v+head)]]
                result.update(faces=1,face_method='RTMPose nose crop')
    if len(faces)==1 and view!='back':
        result['face_method']=result['face_method'] or 'manga detector'
        inputs=[Image.fromarray(s.crop(gray,faces[0])),match,*others]
        # Compare consistently with achromatic face crops. CCIP remains an advisory signal.
        score=s.distance([np.asarray(im.convert('L').resize((384,384))) for im in inputs])
        result['face_distance']=round(float(score[0,1]),5)
        if others:
            result['other_distance']=round(float(np.min(score[0,2:])),5)
    if not result['full_body_joints'] and view!='face':
        result['observations'].append('Поза и полный рост требуют визуальной проверки.')
    if result['face_distance'] is None:
        result['observations'].append('Лицо не удалось сравнить автоматически.')
    return result
