"""Portrait acting: edit detected facial features, keep the source outside the matte."""
import json
from pathlib import Path
import subprocess
import time
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import studio_layers as layers, studio_library as library
from .runtime import digest, local_gpu_job

# Positive and competing cues for one expression only. Never describe a specific character.
CUES = {
    'neutral': ('calm neutral face, looking at viewer, relaxed eyelids and brows, (expressionless:1.18), (straight mouth:1.35), lips closed',
                'asymmetry, smile, happy, smirk, smug, blush, worried, sad, upturned eyebrows, open mouth, grinning, tears, sweat, angry'),
    'smile': ('joyful, laughing, (closed eyes:1.35), happy, open mouth smile, happy eyebrows',
              'angry, sad, open eyes, scared, frown'),
    'concern': ('worried, sad, raised inner eyebrows, glistening eyes, frown, trembling lips',
                'smile, grin, happy, smug, blush'),
    'angry': ('angry, irritated, furrowed eyebrows, glaring, gritted teeth, annoyed',
              'smile, happy, sad, tears, smirk'),
    'surprise': ('surprised, startled, wide open eyes, raised eyebrows, parted lips, open mouth, gasping',
                 'smile, happy, grin, smirk, closed mouth, sleepy, half closed eyes, closed eyes'),
}
# Indices follow the 48-tag vocabulary shipped with the pinned PE-Core export.
TAGS = {
    'neutral': (42, 43, 12), 'smile': (14, 33, 34, 0), 'concern': (37, 39, 18, 40),
    'angry': (35, 36, 5, 23), 'surprise': (38, 3, 21),
}
SERIES = tuple(CUES)
# Single requests only. No adult expression is added to a default batch.
CUES.update({
    'tears': ('crying, visible streams of tears, trembling lips, weeping, sad, glistening eyes',
              'smile, smirk, happy, dry eyes'),
    'ahegao': ('expressive ahegao, eyes rolled upwards, tongue out, flushed cheeks, blushing, parted lips, tears',
               'frown, closed eyes, closed mouth'),
})
TAGS.update(tears=(28,29,30,37),ahegao=(8,11,24,25))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')


def source_box(ref):
    return [v-ref['portrait'][i % 2] for i,v in enumerate(ref['face'])]


def landmarks(root, folder, entries):
    save(folder/'boxes.json', entries)
    with (folder/'landmarks.log').open('wb') as log:
        subprocess.run([str(root/'engine/studio_runtime/py/python.exe'), '-X', 'utf8',
                        str(root/'engine/studio_landmarks.py'), str(folder)],
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=100)
    return np.asarray(json.loads((folder/'landmarks.json').read_text('utf8')), np.float32)


def canvas_size(image):
    scale = 576/max(image.size)
    return tuple(max(128, round(v*scale/16)*16) for v in image.size)


def matte(size, box, points):
    """Expand connected groups with a margin but exclude jaw, nose and uncertain hidden eyes."""
    w,h = size
    x,y,a,b = box
    span = min(a-x,b-y)
    p = np.asarray(points, np.float32)
    if span < 36 or p.shape != (28,3) or not np.isfinite(p).all():
        raise ValueError('Нужно более крупное лицо.')
    mask = np.zeros((h,w), np.uint8)
    visible = []
    # Only use a brow if confident. A fringe may conceal one or both eyebrows.
    for name,ids,brow in [('left',slice(11,17),slice(5,8)),('right',slice(17,23),slice(8,11)),
                         ('mouth',slice(24,28),None)]:
        pts = p[ids]
        if np.median(pts[:,2]) < (.40 if brow else .37):
            continue
        if brow and np.median(p[brow,2]) >= .35:
            pts = np.vstack([pts,p[brow]])
        pts = pts[pts[:,2] >= .28,:2]
        if len(pts) < 3 or np.ptp(pts,axis=0).max() > span*.81:
            continue
        m = np.zeros_like(mask)
        hull = cv2.convexHull(np.rint(pts).astype('int32'))
        cv2.fillConvexPoly(m,hull,255)
        radius = round(span*(.103 if brow else .115))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2)
        mask = np.maximum(mask,cv2.dilate(m,kernel))
        visible.append(name)
    if 'mouth' not in visible or len(visible)<2:
        raise ValueError('Не видно глаз или рта. Выберите другой портрет.')
    if p[23,2] > .30:
        # HRNet's point 23 sits on the bridge. Protect the tapered ink down to
        # just before the upper lip, including the offset tip in three-quarter views.
        nose = p[23,:2]
        lips = p[24:27,:2]
        direction = p[2,:2] - p[23,:2]
        direction /= max(np.linalg.norm(direction),1)
        depth = min(span*.24, float((lips-nose)@direction @ np.array([.15,.70,.15])))
        if depth > 0:
            normal = np.array([direction[1],-direction[0]])
            offset = np.clip((nose-lips.mean(axis=0))@normal, -span*.09, span*.09)
            for k in range(10):
                t = k/9
                center = nose + direction*t*depth*.68 + normal*offset*t
                cv2.circle(mask,tuple(np.rint(center).astype(int)),round(span*(.071-.027*t)),0,-1)
            # A second nostril occasionally appears in the space above a new mouth.
            yy,xx = np.indices(mask.shape)
            dx,dy = xx-nose[0],yy-nose[1]
            along = dx*direction[0]+dy*direction[1]
            across = dx*normal[0]+dy*normal[1]
            mask[(along>0)&(along<depth*.86)&(np.abs(across)<span*.16)] = 0
    # A thin band on the original chin and facial contour is always outside the matte.
    outline = np.rint(p[:5,:2]).astype('int32')
    cv2.polylines(mask,[outline],False,0,max(3,round(span*.096)))
    mask = cv2.GaussianBlur(mask,(0,0),max(1.,.026*span))
    cv2.polylines(mask,[outline],False,0,max(1,round(span*.035)))
    mask[mask < 4] = 0
    if not .015 < (mask>0).mean() < .58:
        raise ValueError('Ненадёжные границы лица. Выберите другой кадр.')
    return Image.fromarray(mask), visible


def relaxed_mouth(mask, points, span):
    """Cover both corners of the original smile without expanding the whole face."""
    lips = np.asarray(points)[24:28,:2]
    if abs(lips[2,1]-lips[0,1])>.16*span:
        return mask
    shape = np.zeros_like(np.asarray(mask))
    cv2.fillConvexPoly(shape,cv2.convexHull(lips.astype('int32')),255)
    kernel = tuple(2*round(v*span)+1 for v in (.155,.056))
    shape = cv2.dilate(shape,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,kernel))
    shape = cv2.GaussianBlur(shape,(0,0),max(1.,.014*span))
    # Keep the protected outline even when a mouth sits next to the jaw.
    cv2.polylines(shape,[np.rint(points[:5,:2]).astype('int32')],False,0,max(1,round(span*.035)))
    return Image.fromarray(np.maximum(shape,np.asarray(mask)))


def prepare(root, folder, repo, card, face):
    # Auto mode assesses alternative originals in one CPU invocation. An explicit choice is binding.
    if face:
        refs = [card['refs'][face]]
    else:
        refs = sorted(card['refs'].values(), key=lambda r: (
            'portrait' in r['preferred'], layers.evidence_score(repo,r)), reverse=True)[:6]
    entries = []
    for i,ref in enumerate(refs):
        name = f'portrait-{i}.png'
        repo.image(ref,'portrait').convert('RGB').save(folder/name)
        entries.append(dict(image=name,box=source_box(ref),id=ref['id']))
    detected = landmarks(root,folder,entries)
    for entry,ref,p in zip(entries,refs,detected):
        original = folder/entry['image']
        with Image.open(original) as src:
            size = canvas_size(src)
            base = src.convert('RGB').resize(size,Image.Resampling.LANCZOS)
            ratio = np.array(size)/src.size
        box = np.array(entry['box'])*np.tile(ratio,2)
        try:
            mask,visible = matte(size,box,p*np.r_[ratio,1.])
        except ValueError:
            continue
        base.save(folder/'basis.png')
        mask.save(folder/'mask.png')
        relaxed_mouth(mask,p*np.r_[ratio,1.],min(box[2]-box[0],box[3]-box[1])).save(folder/'neutral-mask.png')
        return ref,original,base,mask,visible
    raise ValueError('Нужен оригинал с хорошо видимыми глазами и ртом.')


def describe(card, adapters, expression):
    positive,negative = CUES[expression]
    role = {'woman':'woman','man':'man'}.get(card['person'],'person')
    if expression=='ahegao':
        role='mature adult '+role
    text = ', '.join(filter(None,[*(a['trigger'] for a in adapters),
        'monochrome manga panel, greyscale, fine black pen strokes, delicate hatching, solo',
        role,card.get('features'), 'close-up of face, portrait',positive]))
    return text, ('worst quality, low quality, blurry, poorly drawn, signature, text, jpeg artifacts, '
                  'watermark, 3d, photo, photorealistic, multiple people, chibi, multiple views, '
                  'speech bubble, words, deformed eyes, '+negative)


def queue(folder, card, adapters, original, size, expressions, seed, count, figure=False):
    jobs = []
    for e in expressions:
        text,negative = describe(card,adapters,e)
        mask = 'mask.png'
        levels = (.73,.66,.79) if e in ('tears','ahegao') else (.72,.63,.79)
        if e=='neutral':
            negative = negative.replace('words, deformed eyes,','words,')
            if figure:
                text = text.replace(CUES[e][0], 'expressionless, (serious:1.35), closed mouth, flat lips, half closed eyes, steady distant stare, relaxed straight eyebrows')
                levels = (.73,.68,.78)
            else:
                mask = 'neutral-mask.png'
                levels = (.63,.71,.76)
        for i in range(count):
            jobs.append(dict(engine='snap3',expression=e,refs=[str(original)],text=text,negative=negative,
                        adapters=[{k:a[k] for k in ('file','strength','sha256')} for a in adapters],
                        output=str(folder/f'{e}-{i}.png'),seed=seed+i,steps=22,cfg=4.5,sampler='euler',
                        width=size[0],height=size[1],strength=.10,denoise=levels[i],
                        init=str(folder/'basis.png'),mask=str(folder/mask)))
    return jobs


def assess(root, images, jobs):
    """Advisory only. Similarity to the same source is not independent identity evidence."""
    import onnxruntime as rt
    opt = rt.SessionOptions()
    opt.intra_op_num_threads = 3
    path = root/'engine/studio_runtime/comfy/models/analysis/animeface.onnx'
    model = rt.InferenceSession(str(path),sess_options=opt,providers=['CPUExecutionProvider'])
    pixels = []
    for im in images:
        square = ImageOps.pad(im.convert('RGB'),(224,224),method=Image.Resampling.BICUBIC,color='white')
        pixels.append(np.asarray(square,dtype='f')/127.5-1.)
    feats,logits,_ = model.run(None,{'pixel_values':np.stack(pixels).transpose(0,3,1,2)})
    probs = 1/(1+np.exp(-np.clip(logits,-40,40)))
    feats = feats/np.maximum(1e-8,np.linalg.norm(feats,axis=1,keepdims=True))
    observations = []
    for job,sim,tags in zip(jobs,feats[1:]@feats[0],probs[1:]):
        e = job['expression']
        hits = tags[list(TAGS[e])]
        cue = .7*max(hits)+.3*hits.mean()
        conflict = tags[14] if e!='smile' else tags[18]
        score = .62*sim+.30*cue-.12*conflict
        observations.append(dict(similarity=round(float(sim),4),cues=round(float(cue),4),
                                 conflict=round(float(conflict),4),score=round(float(score),4)))
    return observations


def merge(patch, original, mask):
    if patch.size != original.size or mask.size != original.size:
        raise ValueError('Не совпадают размеры портрета и маски.')
    result = Image.composite(patch.convert('RGB'), original.convert('RGB'), mask)
    changed = np.any(np.asarray(result)!=np.asarray(original.convert('RGB')),axis=2)
    if np.any(changed & (np.asarray(mask)==0)):
        raise ValueError('Изменение вышло за границы маски.')
    return result


def figure_region(root, folder, im):
    """Localise eyes and mouth in a finished figure. Refuse ambiguous geometry."""
    joints = layers.pose_points(im)
    if joints is None or min(joints[:3,2])<.38:
        raise ValueError('Не видно лица на этой фигуре. Выберите другой вид.')
    x,y = joints[0,:2]
    distance = np.linalg.norm(joints[1,:2]-joints[2,:2])
    if not .015*im.height<distance<.09*im.height:
        raise ValueError('Не удалось оценить размер глаз на фигуре.')
    half = int(round(np.clip(distance*1.25,im.height*.036,im.height*.072)))
    left,top = round(x-2*half),round(y-2.25*half)
    rect = (left,top,left+4*half,top+4*half)
    base = im.convert('L').crop(rect).resize((576,576),Image.Resampling.LANCZOS).convert('RGB')
    base.save(folder/'basis.png')
    box = [144,166,432,454]
    points = landmarks(root,folder,[dict(image='basis.png',box=box)])[0]
    mask,visible = matte(base.size,box,points)
    if len(visible)!=3 or min(points[2,2],points[23,2])<.20:
        raise ValueError('Для этой операции нужен отчётливо видимый анфас.')
    mask.save(folder/'mask.png')
    return base,mask,visible,rect


def reinsert(im, rect, patch, mask):
    size = (rect[2]-rect[0],rect[3]-rect[1])
    alpha = Image.new('L',im.size)
    alpha.paste(mask.resize(size,Image.Resampling.BILINEAR),rect[:2])
    full = im.copy()
    full.paste(patch.resize(size,Image.Resampling.LANCZOS),rect[:2])
    return merge(full,im,alpha),alpha


def create(ctl, group, request, work, revision, card, expression, seed, count):
    if not card['refs'] or request.get('engine')!='snap3':
        raise ValueError('Для мимики нужен оригинальный портрет и SnapRef v3.')
    adapters = library.resolve(ctl.repo, work, card, request)
    root = ctl.repo.root
    batch = uuid4().hex
    folder = root/'Logs/studio-acting'/batch
    expressions = list(SERIES) if request.get('series') else [expression]
    if 'ahegao' in expressions and request.get('adult') is not True:
        raise ValueError('Этот вариант предназначен только для взрослого персонажа.')
    basis = None
    if request.get('basis'):
        basis = next((r for r in ctl.repo.generation_rows(work,card) if r['id']==request['basis']),None)
        if (not basis or basis.get('layer')!='base' or basis['view'] not in ('front','angle')
                or basis.get('camera','level')!='level'
                or card.get('variant_decisions',{}).get(basis['id'])!='confirmed'):
            raise ValueError('Выберите подтверждённую основу спереди или в три четверти.')
        for key in basis['inputs']+basis.get('training_inputs',[]):
            ctl.repo.source_file(card['refs'][key])
        with Image.open(ctl.repo.candidate_file(basis)) as image:
            figure = image.convert('RGB')
    begin = time.perf_counter()
    created = time.time_ns()//1_000_000

    def status(msg):
        ctl.status = dict(phase='generating',message=msg,group=group)

    with local_gpu_job(root):
        folder.mkdir(parents=True)
        status('Проверяю оригиналы и положение глаз, бровей и рта.')
        versions = layers.verified_models(root,'snap3',analysis=True)
        if basis:
            face = card['refs'][request.get('face') or basis['inputs'][0]]
            original = folder/'portrait-0.png'
            ctl.repo.image(face,'portrait').convert('RGB').save(original)
            base,mask,visible,rect = figure_region(root,folder,figure)
        else:
            face,original,base,mask,visible = prepare(root,folder,ctl.repo,card,request.get('face'))
        jobs = queue(folder,card,adapters,original,base.size,expressions,seed,count,figure=bool(basis))
        status(f'Рисую мимику по оригиналу · {len(jobs)} вариантов')
        peak = layers.run_jobs(root,folder,jobs)
        inks = []
        for job in jobs:
            with Image.open(job['output']) as patch, Image.open(job['mask']) as edit:
                inks.append(merge(patch.convert('L'),base,edit))
        status('Сверяю сходство и признаки эмоций.')
        metrics = assess(root,[base,*inks],jobs)
        save(folder/'scores.json',metrics)
        colored = base
        colors = None
        if not basis and request.get('color'):
            status('Подбираю общий цвет серии по палитре персонажа.')
            colored,colors = layers.color_pass(root,folder/'color',base,layers.palette(card,None),seed)
        colored.save(folder/'shared.png')
        peaks = max(peak or 0,(colors or {}).get('peak_total_vram_mib') or 0)
        profiles = [dict(id=a['id'],name=a['name'],weight=a['strength'],source=a['source'],
                         trigger=a['trigger']) for a in adapters]
        for e in expressions:
            possible = [i for i,j in enumerate(jobs) if j['expression']==e]
            index = max(possible,key=lambda i: metrics[i]['score'])
            job,ink = jobs[index],inks[index]
            with Image.open(job['mask']) as edit:
                mask = edit.copy()
            key = uuid4().hex
            target = root/'Logs/character-studio'/key
            target.mkdir()
            ink.save(target/'ink.png')
            warnings = []
            passes = dict(drawing=dict(job=job,models=versions,worker_sha256=digest(root/'engine/studio_anima.py'),
                                      image_sha256=digest(Path(job['output'])),peak_total_vram_mib=peak))
            final = ink
            if colors:
                passes['shared_color'] = colors
                if colors.get('withheld'):
                    warnings.append('Цвет не совмещён. Сохранена тушь.')
                else:
                    # Locked hair and clothes, fresh irises and lips. Reusing the original
                    # chroma on closed eyelids left the old iris colour under the lashes.
                    status(f'Уточняю цвет глаз и губ · {expressions.index(e)+1} из {len(expressions)}')
                    tint,passes['color'] = layers.color_pass(root,folder/('tint-'+e),ink,
                        layers.palette(card,None)+', consistent healthy skin across the cheeks and around the eyes, natural lips',seed)
                    if passes['color'].get('withheld'):
                        warnings.append('Цвет глаз и губ не совмещён. Внутри маски сохранена тушь.')
                    final = merge(tint,colored,mask)
            if len(visible)<3:
                warnings.append('Один глаз не локализован. Его область оставлена без отдельной правки.')
            if e=='neutral':
                warnings.append('Капли и штриховка щёк остаются в кадре и могут менять впечатление от нейтрального лица.')
            if e in ('tears','ahegao'):
                warnings.append('Экспериментальный вариант. Проверьте уголки рта и края слёз на щеках.')
            if metrics[index]['cues']<.18 or metrics[index]['conflict']>.55:
                warnings.append('Проверьте выражение лица. Автоматическая оценка неоднозначна.')
            if metrics[index]['similarity']<.6:
                warnings.append('Проверьте сходство с оригинальным лицом.')
            outside = colored
            bounds = mask
            if basis:
                outside = figure
                if 'color' in basis['recipe']['passes']:
                    final,passes['color'] = layers.color_pass(root,folder/('tint-'+e),ink,layers.palette(card,None),seed)
                    if passes['color'].get('withheld'):
                        raise ValueError('Цвет лица не удалось совместить с основой.')
                final,bounds = reinsert(figure,rect,final,mask)
                bounds.save(target/'changed-area.png')
            peaks = max(peaks,passes.get('color',{}).get('peak_total_vram_mib') or 0)
            final.save(target/'candidate.png')
            recipe = dict(seed=job['seed'],layer='expression',engine='snap3',batch=batch,
                          passes=passes,profiles=profiles,width=final.width,height=final.height,
                          candidates=[dict(seed=jobs[i]['seed'],**metrics[i]) for i in possible],
                          image_sha256=digest(target/'candidate.png'),ink_sha256=digest(target/'ink.png'),
                          portrait_sha256=digest(original),mask_sha256=digest(Path(job['mask'])),
                          mask_file=Path(job['mask']).name,
                          shared_sha256=digest(folder/'shared.png'),landmarks_sha256=digest(folder/'landmarks.json'),
                          peak_total_vram_mib=peaks,visible=visible,
                          fit=dict(outside_changed=int(np.any(np.asarray(final)!=np.asarray(outside),axis=2)
                                                     [np.asarray(bounds)==0].sum())))
            row = dict(id=key,character=card['id'],created_ms=created,view='face',pose='stand',camera='level',
                       layer='expression',engine='snap3',expression=e,basis=None,outfit=None,pin=False,
                       inputs=[face['id']],training_pages=sorted({h for a in adapters for h in a['pages']}),
                       original_hashes=[face['page_sha']],revision=revision,recipe=recipe,prompt=job['text'],
                       holdout=None,metrics=dict(observations=warnings,acting=metrics[index]),
                       slot='expression/face/'+e,seconds=round(time.perf_counter()-begin,1),
                       generated_parts='Мимика и цвет предположительны. Сходство измерено с тем же кадром.')
            if basis:
                recipe.update(layer='base',face_rect=list(rect),basis_sha256=basis['recipe']['image_sha256'],
                              bounds_sha256=digest(target/'changed-area.png'))
                row.update(layer='base',view=basis['view'],pose=basis['pose'],basis=basis['id'],
                           inputs=list(dict.fromkeys([face['id'],*basis['inputs']])),
                           original_hashes=sorted(set(row['original_hashes']+basis['original_hashes'])),
                           training_pages=sorted(set(row['training_pages']+basis['training_pages'])),
                           slot='/'.join(['base',basis['view'],basis['pose'],e,'default']),
                           generated_parts='Изменена только мимика готовой фигуры. Тело и поза из основы.')
            save(target/'candidate.json',row)
            ctl.repo.db.append(work,'character.candidate',key,row,
                               dict(source='character-studio',implementation='acting-v4'))
    ctl.status = dict(phase='done',message=f'Готово выражений лица · {len(expressions)}. Проверьте сходство.')


def confirmed(repo, card, rows, key):
    """Only reuse predictions explicitly confirmed on this card, with their original anchors."""
    row = next((r for r in rows if r['id']==key and r.get('layer')=='expression'),None)
    if not row or card.get('variant_decisions',{}).get(key)!='confirmed':
        raise ValueError('Сначала подтвердите выражение лица на этой карточке.')
    required = set(row['inputs']+row.get('training_inputs',[]))
    if not required<=card['refs'].keys():
        raise ValueError('Исходные кадры мимики перенесены в другую карточку.')
    for ref_id in required:
        repo.source_file(card['refs'][ref_id])
    path = repo.candidate_file(row).parent/'ink.png'
    if not path.is_file() or digest(path)!=row['recipe']['ink_sha256']:
        raise ValueError('Рисунок мимики изменён или отсутствует.')
    with Image.open(path) as im:
        return row,im.convert('L')


def apply_to_head(repo, ref, row, ink, source, rect):
    """Only the masked features of this exact source can enter the pinned head."""
    recipe = row['recipe']
    folder = repo.root/'Logs/studio-acting'/recipe['batch']
    path = folder/recipe.get('mask_file','mask.png')
    if not path.is_file() or digest(path)!=recipe['mask_sha256']:
        raise ValueError('Не найдена исходная маска мимики.')
    l,t,r,b = ref['portrait']
    size = r-l,b-t
    with Image.open(path) as fp:
        mask = fp.convert('L').resize(size,Image.Resampling.BILINEAR)
    result = source.copy()
    result.paste(ink.resize(size,Image.Resampling.LANCZOS),(l-rect[0],t-rect[1]),mask)
    return result
