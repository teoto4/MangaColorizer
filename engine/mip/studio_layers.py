"""Source-bounded portraits, separate anatomy and outfit layers for local Character Studio."""
import json
from pathlib import Path
import subprocess
import threading

import cv2
import numpy as np
from PIL import Image, ImageFilter

import direction
import registration
import pose
from . import studio_render as render
from .studio_cards import effective_palette
from .runtime import digest

ENGINES = {'ink', 'snap3', 'snap2', 'ref2'}
LAYERS = {'portrait', 'drawing', 'base', 'wardrobe'}
CAMERAS = {
    'level': '',
    'high': 'from above, high angle, foreshortening, looking up at viewer',
    'low': 'from below, low angle, foreshortening, looking down at viewer',
    'tilt': 'dutch angle, tilted camera, dynamic diagonal framing',
    'pelvis': 'anatomical detail, lower abdomen and pelvis, front view, thighs apart, pubic region',
    'rear': 'anatomical detail, rear view, pelvis, buttocks, thighs apart, bending forward slightly',
    'pose': 'seated facing viewer, knees apart, resting hands on thighs, foreshortening',
}
DETAILS = {'pelvis','rear'}
ADAPTERS = {'snap3':'snapref_v3.safetensors', 'snap2':'snapref_v2a.safetensors',
            'ref2':'anima_ref_adapter_v2_r64.safetensors'}


def isolate(repo, ref, others):
    """Constrain the crop by the selected head and the nearest known foreign faces."""
    l,t,r,b=ref['body']
    x,y,u,v=ref['face']
    mid=(x+u)/2
    if not (l<=mid<r and t<=(y+v)/2<b):
        return repo.image(ref,'portrait'),ref['portrait']
    # Preserve the torso, cutting away a neighbouring speaker where possible.
    for other in others:
        if other['page_sha']!=ref['page_sha'] or other['id']==ref['id']:
            continue
        a,c,d,e=other['face']
        if c>=b or e<=t or a>=r or d<=l:
            continue
        if a>u:
            r=min(r,a-2 if a>u+2 else a)
        elif d<x:
            l=max(l,d+2 if d<x-2 else d)
        elif c>v:
            b=min(b,c)
        elif e<y:
            t=max(t,e)
        else:
            return repo.image(ref,'portrait'),ref['portrait']
    if (r-l)>3.6*(u-x):
        l=max(l,round(mid-1.7*(u-x)))
        r=min(r,round(mid+1.7*(u-x)))
    rect=[l,t,r,b]
    return repo.image(dict(ref,body=rect),'body'),rect


def palette(card, outfit):
    colors={**card['palettes']['assumed'],**effective_palette(card,outfit)}
    tokens=[direction.swatch(colors[key])[0]+' '+key for key in ('hair','eyes','skin') if colors.get(key)]
    if outfit:
        tokens.append(direction.describe_clothes(outfit.get('description') or outfit.get('name','')))
        if colors.get('clothes'):
            tokens.append('garment color '+direction.swatch(colors['clothes'])[0])
    return ', '.join(filter(None,tokens))


def lock_ink(ink, colored):
    """Reproject only chroma and broad values. Never substitute generated eyes or strokes."""
    gray=np.array(ink.convert('L'))
    rgb=np.array(colored.convert('RGB'))
    aligned,reg=registration.align(gray,rgb)
    aligned=cv2.resize(aligned,gray.shape[::-1],interpolation=cv2.INTER_AREA)
    ycc=cv2.cvtColor(aligned,cv2.COLOR_RGB2YCrCb).astype('f')
    # Preserve the shape and brightness of fine black strokes. Do not copy tonal
    # details from a differently drawn face even if its colours are plausible.
    radius=max(1.,min(gray.shape)*.016)
    shift=cv2.GaussianBlur(ycc[:,:,0]-gray,(0,0),radius)
    # Avoid a grey halo on white paper around the silhouette.
    _,components=cv2.connectedComponents((gray>246).astype('uint8'),8)
    border=np.concatenate([components[0,:],components[-1,:],components[:,0],components[:,-1]])
    ids,counts=np.unique(border[border>0],return_counts=True)
    paper=np.isin(components,ids[counts>.2*len(border)]) if len(ids) else np.zeros(gray.shape,bool)
    amount=np.where(paper,.12,1.)
    ycc[:,:,0]=np.clip(gray+np.clip(shift,-95,55)*np.clip(gray/160.,0,1)*amount,0,255)
    ycc[paper,1:]=128
    w=np.clip((gray.astype('f')-24)/80,0,1)
    ycc[:,:,1:]=128+(ycc[:,:,1:]-128)*w[:,:,None]
    final=cv2.cvtColor(ycc.round().astype('uint8'),cv2.COLOR_YCrCb2RGB)
    final[gray<=32]=gray[gray<=32,None]
    reg['protected_pixels']=int((gray<=32).sum())
    reg['final']=registration.match_score(gray,final)
    return Image.fromarray(final),reg


def color_pass(root,folder,ink,colors,seed):
    w,h=ink.size
    scale=min(1088/max(w,h),max(1.,608/min(w,h)))
    resolution=tuple(max(128,round(x*scale/16)*16) for x in (w,h))
    command=('Colorize this exact manga drawing. Preserve every feature, line, angle, crop, shadow, '
             'screen tone and the white background unchanged. Transparent manga colors. '+colors+'.')
    recipe=render.render(root,folder,[ink],command,'front','stand',seed,guide_image=False,
                         resolution=resolution,ref_size=resolution)
    with Image.open(folder/'candidate.png') as im:
        final,reg=lock_ink(ink,im)
    recipe.update(prompt=command,registration=reg)
    if reg['selected']<.38:
        recipe['withheld']=True
        return ink.convert('RGB'),recipe
    return final,recipe


def pose_points(image):
    gray=np.array(image.convert('L'))
    mask=(gray<210).astype(np.uint8)
    n,_,boxes,_=cv2.connectedComponentsWithStats(mask)
    if n<=1:
        return None
    x,y,w,h,amt=map(int,boxes[1+np.argmax(boxes[1:,4])])
    if h<.62*gray.shape[0] or amt<.025*gray.size:
        return None
    joints=pose.skeleton(gray,[x,y,x+w,y+h])
    if min(joints[k,2] for k in (5,6,11,12))<.30:
        return None
    return joints


def turn_check(basis, result, view):
    """Frontal vs requested view. Foreshortening is a warning, not a yaw estimate."""
    if view not in ('angle','side'):
        return None
    front,other=pose_points(basis),pose_points(result)
    if front is None or other is None:
        return None
    ratios=[]
    for a,b in ((5,6),(11,12)):
        width=abs(float(front[a,0]-front[b,0]))/basis.height
        if width<.045:
            return None
        ratios.append(round(abs(float(other[a,0]-other[b,0]))/result.height/width,3))
    return dict(shoulders=ratios[0],hips=ratios[1],
                possible_front=min(ratios)>(.94 if view=='angle' else .75))


def wardrobe_mask(base):
    """Keep the original head above the collar. Limit inpainting to the body envelope."""
    w,h=base.size
    pts=pose_points(base)
    if pts is None:
        raise ValueError('Не вижу плечи и бёдра. Выберите более читаемую базу.')
    y=int(min(pts[5,1],pts[6,1])-.055*h)
    if not .09*h<=y<.36*h or (pts[0,2]>.5 and min(pts[5,1],pts[6,1])<=pts[0,1]+.059*h):
        raise ValueError('Положение головы не позволяет отделить одежду.')
    mask=np.array(base.convert('L'))<231
    # Cover white gaps between the limbs as well (dresses, coats).
    left,right=[],[]
    for row in mask:
        indices=np.flatnonzero(row)
        left.append(indices[0] if indices.size else w)
        right.append(indices[-1] if indices.size else 0)
    canvas=np.zeros((h,w),np.uint8)
    for i,(l,r) in enumerate(zip(left,right)):
        if l<r:
            canvas[i,l:r+1]=255
    margin=2*round(.076*h)+1
    canvas=cv2.dilate(canvas,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(margin,margin)))
    # The chin may be low on a tilted head. Preserve it without exposing both shoulders.
    if pts[0,2]>.5:
        center=pts[0,0]
        border=np.maximum(y,pts[0,1]+.043*h-.56*np.maximum(0,np.abs(np.arange(w)-center)-.024*h))
        canvas[np.arange(h)[:,None]<border[None,:]]=0
    canvas[:y]=0
    return Image.fromarray(canvas),y


def clothing_canvas(basis, mask):
    """Keep global proportions without copying skin details onto a garment."""
    raw=np.array(basis.convert('L'))
    fg=(raw<200).astype('uint8')
    areas,idx,stats,_=cv2.connectedComponentsWithStats(fg,8)
    if areas<=1:
        raise ValueError('Нет видимой фигуры для примерки.')
    shapes=np.zeros_like(fg)
    contours,_=cv2.findContours((idx==1+np.argmax(stats[1:,4])).astype('uint8'),
                                cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(shapes,contours,-1,255,-1)
    # Only low-frequency shading survives. A flat grey fill can become a solid garment.
    blurred=cv2.GaussianBlur(raw,(0,0),max(10,basis.height*.021))
    profile=255.-cv2.GaussianBlur(shapes,(0,0),2)/255.*(22+.78*(255.-blurred))
    cv2.drawContours(profile,contours,-1,90,max(1,basis.height//480))
    return Image.composite(Image.fromarray(profile.astype('uint8')).convert('RGB'),basis.convert('RGB'),mask)


def fitted(base,new,mask,collar):
    """The saved image is never changed outside the edit mask. Reject large pose drift."""
    if new.size!=base.size:
        raise ValueError('Размер новой одежды отличается от основы.')
    a,b=pose_points(base),pose_points(new)
    if b is None or a is None:
        raise ValueError('Не вижу фигуру после примерки. Черновик оставлен в Logs.')
    valid=[k for k in (5,6,11,12,13,14,15,16) if min(a[k,2],b[k,2])>=.30]
    drift=np.linalg.norm(a[valid,:2]-b[valid,:2],axis=1)/base.height
    if np.median(drift)>.048 or max(drift)>.11:
        raise ValueError('После примерки изменилась поза. Черновик оставлен в Logs.')
    soft=np.asarray(mask.filter(ImageFilter.GaussianBlur(3)))
    alpha=Image.fromarray(np.minimum(soft,np.asarray(mask)))
    final=Image.composite(new.convert('RGB'),base.convert('RGB'),alpha)
    return final,dict(locked_rows=collar,joints=len(valid),median_drift=round(float(np.median(drift)),5),
                      max_drift=round(float(max(drift)),5),outside_changed=int(np.any(
                          np.asarray(final)!=np.asarray(base.convert('RGB')),axis=2)[np.asarray(mask)==0].sum()))


def verified_models(root,engine,analysis=False):
    rt=root/'engine/studio_runtime'
    py=rt/'py/python.exe'
    if not py.is_file():
        raise ValueError('Для исследовательского режима нужен Restore-Studio.ps1.')
    files=json.loads((root/'studio-weights.json').read_text('utf-8-sig'))
    versions={}
    for file in files:
        name=Path(file['path']).name
        if file['path'].startswith('analysis/') and not analysis:
            continue
        if file['path'].startswith('loras/') and name!=ADAPTERS[engine]:
            continue
        path=rt/'comfy/models'/file['path']
        if not path.is_file() or path.stat().st_size!=file['bytes'] or digest(path)!=file['sha256']:
            raise ValueError(f'Проверьте установку Studio. Не совпадает файл {name}.')
        versions[name]=file['sha256']
    return versions


def anima(root,folder,engine,refs,text,seed,*,base=None,mask=None,negative='',pin=False,adapters=(),camera='level'):
    versions=verified_models(root,engine)
    folder.mkdir(parents=True,exist_ok=False)
    names=[]
    for i,image in enumerate(refs[:1 if engine=='ref2' else 3]):
        name=folder/f'reference-{i+1}.png'
        image.convert('RGB').save(name)
        names.append(str(name))
    w,h=base.size if base else (640,960)
    job=dict(engine=engine,refs=names,output=str(folder/'candidate.png'),text=text,seed=seed,
             width=w,height=h,steps=26,cfg=4.5,sampler='er_sde' if engine=='ref2' else 'euler',
             negative='worst quality, low quality, score_1, score_2, artist name, blurry, jpeg artifacts, chromatic aberration, signature, text, multiple people, speech bubble, comic panels, cropped, 3d, extra fingers, deformed hands, photo, realistic, photorealistic, '+negative)
    if adapters:
        job['adapters'] = [{k: entry[k] for k in ('file','strength','sha256')} for entry in adapters]
    if len(names)==3:
        # The confirmed body deserves more weight than the third (clothed) crop.
        job['weight_2']=.87
    if adapters and len(names)==3:
        job.update(weight_2=.79,weight_3=.55)
    if camera in DETAILS:
        job.update(width=832,height=768,strength=-.6)
        job['negative']=job['negative'].replace(', cropped','')+', face, eyes, full body, head'
    if base:
        base.save(folder/'basis.png')
        mask.save(folder/'edit-mask.png')
        job.update(init=str(folder/'basis.png'),mask=str(folder/'edit-mask.png'),denoise=1. if pin else .9)
        if pin:
            job['weight_2']=.87
    peak=run_jobs(root,folder,[job])
    return dict(job=job,models=versions,peak_total_vram_mib=peak,
                image_sha256=digest(folder/'candidate.png'),worker_sha256=digest(root/'engine/studio_anima.py'),
                references=[dict(file=Path(x).name,sha256=digest(Path(x))) for x in names])


def run_jobs(root,folder,queue):
    py=root/'engine/studio_runtime/py/python.exe'
    jobs=folder/'job.json'
    jobs.write_text(json.dumps(queue,ensure_ascii=False,indent=2),encoding='utf8')
    stop=threading.Event()
    usage=[]
    thread=threading.Thread(target=render.vram_monitor,args=(stop,usage),daemon=True)
    thread.start()
    try:
        with (folder/'anima.log').open('wb') as log:
            subprocess.run([str(py),'-X','utf8','-u',str(root/'engine/studio_anima.py'),str(jobs)],
                           stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
    finally:
        stop.set()
        thread.join(5)
    for job in queue:
        if job.get('adapters'):
            image=Path(job['output'])
            receipt=json.loads(image.with_suffix('.adapters.json').read_text('utf8'))
            if receipt['sha256'] != digest(image):
                raise ValueError('Контрольная сумма изображения изменилась.')
            job['applied']=receipt['adapters']
    return max(usage,default=None)

def single_figure(im):
    gray=np.array(im.convert('L'))
    count,labels,boxes,_=cv2.connectedComponentsWithStats((gray<201).astype('uint8'),8)
    # A second detached head can be missed by the manga detector on model sheets.
    parts=sorted((int(n),int(h)) for x,y,w,h,n in boxes[1:] if h>.16*im.height and n>.012*gray.size)
    return len(parts)<=1


def describe(card,layer,view,stance,expression,outfit):
    adult=layer=='base'
    kind={'woman':'woman','man':'man'}.get(card['person'],'person')
    role=('mature adult ' if adult else '')+kind
    clothing=(direction.describe_clothes(outfit.get('description') or outfit.get('name','')) if outfit else
              direction.describe_clothes(card.get('guide_clothes','')))
    garments=('nude, adult, natural figure proportions, bare feet, natural posture, no clothes' if adult
              else 'fully dressed, '+clothing+(', opaque fabric, visible garment seams, fully clothed' if layer=='wardrobe' else ''))
    frame=', '.join([render.VIEWS[view],render.POSES[stance],render.EXPRESSIONS[expression]+' expression'])
    if adult and kind=='man':
        garments+=', adult male genitalia'
    if view=='angle' and stance=='stand':
        frame=('three-quarter view, standing at a 45 degree angle, front of torso clearly visible, '
               'shoulders turned to the left, looking at viewer, relaxed arms at sides, '
               +render.EXPRESSIONS[expression]+' expression')
    return role,garments,frame


def draw(root,folder,card,layer,engine,view,stance,expression,outfit,seed,face,body,
         *,basis=None,correction='',color=True,head=None,adapters=(),camera='level',crops=()):
    """One local draft. All passes and sources stay available for visual review."""
    folder.mkdir(parents=True,exist_ok=False)
    role,garments,frame=describe(card,layer,view,stance,expression,outfit)
    colors=palette(card,outfit if layer!='base' else None)
    if layer=='base':
        # The colour model otherwise mistakes leg screentones for fabric.
        colors+=(', adult nude figure. All visible limbs are bare skin from shoulders to fingertips and '
                 'from hips to toes. Keep the same skin undertone on legs, feet, arms and torso. '
                 'Ink hatching is shadow on skin. No fabric, pants, stockings or shoes')
    warnings=[]
    recipe=dict(seed=seed,engine=engine,layer=layer,passes={})
    recipe['camera'] = camera
    recipe['profiles'] = [{'id':a['id'], 'name':a['name'], 'weight':a['strength'],
                           'source':a['source'], 'trigger':a['trigger'], 'crops':a.get('crops',[])}
                          for a in adapters]
    passes=recipe['passes']
    face.save(folder/'source-face.png')
    if body is not None:
        body.save(folder/'source-body.png')
    text=''
    mask=None
    if layer=='portrait':
        ink=face
    else:
        if layer=='wardrobe':
            mask,collar=wardrobe_mask(basis)
            mask.save(folder/'mask.png')
            basis.save(folder/'basis.png')
        guide=body if layer!='wardrobe' else clothing_canvas(basis,mask)
        stage=folder/'drawing'
        if head:
            guide,mask,matrix=source_head(*head)
            recipe['anchor']=dict(matrix=matrix,dimensions=list(head[0].size),box=head[1],
                                  foreground_sha256=digest(root/'models/foreground.onnx'))
            head[0].save(folder/'anchor.png')
            face=face.resize((face.width*2,face.height*2),Image.Resampling.LANCZOS)
        if engine=='ink':
            if layer=='wardrobe':
                task='Dress this figure in '+garments+'. Keep exactly the same head, pose, scale, framing, hands, body shape and feet positions.'
            else:
                task=f'Extend this manga illustration to a single full length {role}, {frame}, both feet visible. '
                task+=garments+'.' if layer=='base' or outfit else 'Retain the original clothing.'
            text=('Edit image 1. '+task+' Black and white manga drawing on white. Retain the exact facial '
                  'features, hair strands, body shape, proportions, dark hatched shadows, screentone and '
                  'original pen strokes. Remove lettering, sweat, bubbles and background. Only one person. '
                  +card['features']+' '+correction)
            size=basis.size if layer=='wardrobe' else (640,896)
            passes['drawing']=render.render(root,stage,[guide,face] if layer=='wardrobe' else [guide],text,view,stance,seed,guide_image=False,
                                            resolution=size,ref_size=size if layer=='wardrobe' else (560,600))
        else:
            text=(', '.join(filter(None,['masterpiece, best quality, score_7, monochrome, greyscale, manga, '
                  'screentones, detailed lineart, hatching',role,'solo, full body',frame,
                  'white background, feet visible',garments,card['features'],correction])))
            refs=[face,body]
            if layer!='wardrobe' and basis is not None:
                refs=[face,basis,body]
            if crops:
                refs = [face,basis,crops[0]] if basis is not None else [face,*crops[:2]]
            if layer=='base' and adapters and not head:
                text=', '.join(filter(None,['monochrome, greyscale, manga, soft grey shading, detailed fine lineart',
                      'solo',role,card['features'], 'full body',frame,'white background, feet visible',
                      garments,correction]))
            if camera != 'level':
                text = text.replace(frame, CAMERAS[camera])
                if camera in DETAILS:
                    text = ', '.join(filter(None,['monochrome, greyscale, manga, soft grey shading, detailed fine lineart',
                         'solo',role,'nude, lower body focus',CAMERAS[camera],'white background',correction]))
                    if engine in ('snap2','snap3'):
                        refs = [basis if basis is not None else (crops[0] if crops else body), crops[-1] if crops else body]
                        if refs[0] is refs[1]:
                            refs=refs[:1]
                    text += ', vulva, labia' if camera=='pelvis' and card['person']=='woman' else ''
                    if camera=='rear':
                        text += ', from behind, anus'
                elif camera in ('low','high','tilt'):
                    text += ', '+frame
            if adapters:
                text = ', '.join([*(a['trigger'] for a in adapters),text])
            negative=('clothing, underwear, bikini, censored, child, teen, young, chibi, skeleton, x-ray, body armor' if layer=='base' else 'nude, naked, transparent fabric, see-through, nipples, navel, skin tight')
            if layer=='base':
                negative+=', mosaic, choker, collar, blindfold, multiple views, sweat'
            if head:
                text=text.replace('front view, relaxed standing, neutral expression',
                                  'straight-on, front view, standing, relaxed arms at sides')
            if view=='back' or camera=='rear':
                negative+=', front view, eyes, looking at viewer, looking back, over shoulder, profile, face'
            elif view=='angle' and stance=='stand' and camera=='level':
                negative+=', straight-on, profile, back view, from behind, looking back, back, facing away'
            passes['drawing']=anima(root,stage,engine,refs,text,seed,
                                     base=guide if mask is not None else None,mask=mask,negative=negative,pin=bool(head),adapters=adapters,camera=camera)
        with Image.open(stage/'candidate.png') as im:
            ink=im.convert('L')
        if head:
            ink=Image.composite(ink,guide,mask)
            ink.save(folder/'anchored-ink.png')
            locked=np.asarray(mask)==0
            recipe['anchor'].update(locked_pixels=int(locked.sum()),
                                    changed_ink=int((np.asarray(ink)[locked]!=np.asarray(guide)[locked]).sum()))
        if not single_figure(ink):
            warnings.append('Возможен лишний фрагмент или вторая фигура.')
    if color or layer=='portrait':
        final,passes['color']=color_pass(root,folder/'color',ink,colors,seed)
        if passes['color'].get('withheld'):
            warnings.append('Цвет не совмещён с рисунком. Оставлена тушь.')
    else:
        final=ink.convert('RGB')
    if layer=='wardrobe':
        final,recipe['fit']=fitted(basis,final,mask,collar)
    target=folder/'candidate.png'
    final.save(target)
    recipe.update(image_sha256=digest(target),width=final.width,height=final.height,
                  peak_total_vram_mib=max((step.get('peak_total_vram_mib') or 0 for step in passes.values()),default=0))
    return recipe,text or passes['color']['prompt'],warnings

def source_head(image,box,size=(640,960)):
    """Extend an intact, upright head. Never flip or non-rigidly warp the reference."""
    import semantic
    import surfaces
    g=np.asarray(image.convert('L'))
    l,t,r,b=box
    x=(l+r)/2
    if not (0<=l<r<=image.width and 0<t<b<=image.height and .5<(r-l)/(b-t)<1.65):
        raise ValueError('Нужен вертикальный оригинал с видимой головой.')
    fg=surfaces.foreground(semantic.session('foreground'),g)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(max(3,(r-l)//6),)*2)
    cleaned=cv2.morphologyEx((fg>.55).astype('uint8'),cv2.MORPH_OPEN,kernel)
    _,parts=cv2.connectedComponents(cleaned,8)
    ident=parts[(t+b)//2,round(x)]
    if not ident:
        raise ValueError('Не удалось отделить голову от фона.')
    yy,xx=np.indices(g.shape)
    region=(parts==ident)&(np.abs(xx-x)<1.25*(r-l))
    widths=region.sum(axis=1)
    if max(widths)<.55*(r-l):
        raise ValueError('Недостаточно данных о голове.')
    top=int(np.argmax(widths>.24*(r-l)))
    if top<2 or b-top<24:
        raise ValueError('Макушка обрезана. Выберите другой кадр.')
    w,h=size
    # Keep the central head and allow a soft overlap at the hair/neck seam.
    dh=b-top
    area=(yy<=t+.22*(b-t))&region
    if not area.any():
        raise ValueError('Не вижу верхней части головы.')
    center=float(np.median(xx[area]))
    scale=.148*h/dh
    matrix=np.float32([[scale,0,w/2-center*scale],[0,scale,h*.026-top*scale]])
    matte=np.clip((fg-.2)/.48,0,1)*region
    # Side strokes of an adjacent panel must not become part of the upper silhouette.
    matte*=np.abs(xx-center)<.50*dh
    # A thin ink rule joining the hair should not enter the protected region.
    support=cv2.morphologyEx((fg>.80).astype('uint8'),cv2.MORPH_OPEN,kernel)
    matte*=cv2.dilate(support,np.ones((7,7),np.uint8))
    matte*=((xx-center)/(.48*dh))**2+((yy-top-.39*dh)/(.76*dh))**2<=1
    _,components=cv2.connectedComponents((matte>.24).astype('uint8'),8)
    ident_center=int(components[(t+b)//2,round(x)])
    if not ident_center:
        raise ValueError('Маска не содержит лица. Выберите более крупный оригинал.')
    matte*=components==ident_center
    plate=255-matte*(255-g)
    plate=cv2.warpAffine(plate.astype('uint8'),matrix,(w,h),borderValue=255)
    y0,x0=np.indices((h,w))
    edge=.173*h-np.maximum(np.abs(x0-w/2)-.014*h,0)*1.55
    lock=np.clip((edge-y0)/(.012*h),0,1)
    # White outside the silhouette is a condition only in the top margin.
    lock=np.maximum(lock,np.clip((.063*h-y0)/(.012*h),0,1))
    canvas=Image.fromarray(plate)
    return canvas,Image.fromarray(np.uint8(255*(1-lock))),matrix.tolist()

def evidence_score(repo,ref):
    """Reward an observed face, upright eyes and shoulders instead of maximal crop size."""
    x,y,a,b=ref['face']
    l,t,r,u=ref['body']
    w,h=max(a-x,1),max(b-y,1)
    g=np.asarray(repo.image(ref,'body').convert('L'))
    pts=pose.skeleton(g,[0,0,r-l,u-t])
    nose,left,right=pts[:3]
    scale=min(1.,(w*h)**.5/125)
    local=bool(x-0.1*w<=nose[0]+l<=a+0.1*w and y<=nose[1]+t<=b+0.1*h)
    eyes=max(0.,1.-abs(float(left[1]-right[1]))/(.42*h))*min(left[2],right[2])
    shoulders=min(pts[5,2],pts[6,2]) if min(pts[5,1],pts[6,1])>nose[1]+.3*h else 0.
    clearance=min(1.,max(0,(y-t)/(.42*h)))
    score=scale*(.18+.25*clearance+local*(.7*nose[2]+.5*eyes+.36*shoulders))
    return round(float(score),5)
