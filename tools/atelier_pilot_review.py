"""Local review of a frozen choice of illustrations. Never certifies a likeness."""
from pathlib import Path
import argparse
import html
import json
import os
import shutil
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from PIL import Image,ImageDraw,ImageFont,ImageOps
import numpy as np
from mip import atelier_store as store,atelier_profiles,portrait_score,studio_cards
from mip.cloth_book import child,ensure
from mip.runtime import digest,fingerprint,local
from mip.knowledge import Knowledge
from atelier_repose import checked,REGION


def checked_crop(src,box):
    with Image.open(src) as im:
        l,t,r,b = box
        ensure(all(type(v) is int for v in box) and 0<=l<r<=im.width and
               0<=t<b<=im.height,'Область выходит за границы изображения.')
        return im.crop(box).convert('RGB')


def freeze(root,recipe,label):
    """Lock the selection and source identities before opening the control crops."""
    ensure(REGION.fullmatch(label),'Неверное имя просмотра.')
    home = child(root/'Logs/atelier','review-'+label)
    ensure(not home.exists(),'Решение уже зафиксировано. Используйте новое имя.')
    inputs = recipe['sources']
    cases = recipe['candidates']
    source_dir = child(root/'input',recipe['book'])
    names = [entry['id'] for entry in inputs+cases]
    ensure(all(REGION.fullmatch(k) for k in names) and len(names)==len(set(names)),
           'Повтор или недопустимое имя.')
    ensure(1<=len(cases)<=32 and recipe['winner'] in [v['id'] for v in cases] and
           inputs and not inputs[0]['control'],'Проверьте выбранный результат и оригинал.')
    selected = [recipe['winner']]
    for role in ('companion','baseline'):
        if role in recipe:
            ensure(recipe[role] in [v['id'] for v in cases],'Укажите существующий вариант для сравнения.')
            selected.append(recipe[role])
    selected_hashes = [v['sha256'] for v in cases if v['id'] in selected]
    ensure(len(set(selected_hashes))==len(selected),'Нужны разные изображения для каждого ракурса и образца.')
    ensure(all(type(i['control']) is bool for i in inputs) and
           all(isinstance(row[k],str) for row in inputs+cases for k in ('label','detail')),
           'Проверьте подписи и назначение страниц.')
    ensure(recipe['boards'] and recipe['boards'][0]['ids']==[inputs[0]['id'],recipe['winner']] and
           all(isinstance(g['title'],str) and 2<=len(g['ids'])<=5 and
               len(set(g['ids']))==len(g['ids']) and set(g['ids'])<=set(names) for g in recipe['boards']),
           'Первым покажите оригинал и выбранный арт.')
    primary = {item['sha256'] for item in inputs if not item['control']}
    control = {item['sha256'] for item in inputs if item['control']}
    ensure(control and not control.intersection(primary),'Разделяйте страницы до обрезки.')
    for item in inputs:
        with Image.open(checked(item,source_dir)) as src:
            l,t,r,b = item['box']
            ensure(all(type(v) is int for v in item['box']) and 0<=l<r<=src.width and
                   0<=t<b<=src.height,'Недопустимый фрагмент для проверки.')
    for case in cases:
        check_case(root,case,control)
    home.mkdir(parents=True,exist_ok=False)
    store.write(home/'choice.json',dict(spec=recipe,sha256=fingerprint(recipe),when=time.time()))
    return home


def assemble(root,parts,control):
    """Choose whole, non-overlapping sampled regions from verified siblings. No resampling."""
    from mip import atelier_focus
    ensure(isinstance(parts,list) and 1<=len(parts)<=8,'Нужны локальные варианты одного исходника.')
    parent = None
    pages = set()
    for part in parts:
        src = local(root/'Logs/atelier',Path(part['file']))
        ensure(src.parent.name.startswith('study-') and 'parts' not in part,
               'Разрешены только локальные проходы MOSS.')
        check_case(root,part,control)
        pages.update(part['source_hashes'])
        batch = store.read(src.parent/'plan.json')['recipe']
        ensure(batch['engine']=='moss4','Разрешены только локальные проходы MOSS.')
        matches = [j for j in batch['jobs'] if src.name=='out-'+j['id']+'.png']
        ensure(len(matches)==1 and 'focus' in matches[0],'У этого варианта нет локальных областей.')
        cfg = matches[0]['focus']
        original,_ = atelier_focus.origin(root,batch['book'],control,cfg)
        if parent is None:
            parent = original
            with Image.open(parent) as im:
                w,h = im.size
                base = np.array(im)
            final = base.copy()
            used = np.zeros((h,w),bool)
        ensure(parent==original,'Нужен один исходный рисунок.')
        with Image.open(src) as rendered:
            ensure(rendered.mode=='RGB' and rendered.size==(w,h),'Геометрия рисунка изменилась.')
            pixels = np.array(rendered)
        take = part['indices']
        ensure(take and len(set(take))==len(take) and
               all(type(i) is int and 0<=i<len(cfg['ellipses']) for i in take),'Проверьте номера областей.')
        own = np.zeros_like(used)
        for i,box in enumerate(cfg['ellipses']):
            _,alpha = atelier_focus.fields(dict(cfg,ellipses=[box]),w,h)
            region = alpha>0
            ensure(not np.any(own & region),'Вариант содержит пересекающиеся области.')
            own |= region
            if i in take:
                ensure(not np.any(used & region),'Выбранные области пересекаются.')
                ensure(np.any(base[region]!=pixels[region]),'Нет изменений в выбранной области.')
                final[region] = pixels[region]
                used |= region
        ensure(np.array_equal(base[~own],pixels[~own]),'Лишние изменения в варианте.')
    ensure(np.array_equal(base[~used],final[~used]),'Изменился исходный рисунок.')
    return Image.fromarray(final),sorted(pages)


def check_case(root,case,control):
    path = local(root/'Logs/atelier',Path(case['file']))
    ensure(path.suffix.lower()=='.png' and digest(path)==case['sha256'],'Изменился вариант.')
    # Imported runs carry a declaration rather than a verified training split.
    proof = case.get('source_hashes')
    ensure(isinstance(proof,list) and proof and all(len(v)==64 for v in proof) and
           not set(proof).intersection(control),'Проверьте источники варианта.')
    if path.parent.name.startswith('selection-') or 'parts' in case:
        ensure(path.parent.name.startswith('selection-') and 'parts' in case,
               'Для сборки нужны источники каждого участка.')
        rebuilt,pages = assemble(root,case['parts'],control)
        with Image.open(path) as im:
            ensure(set(pages)==set(proof) and im.mode=='RGB' and im.size==rebuilt.size and
                   im.tobytes()==rebuilt.tobytes(),'Результат не соответствует выбранным областям.')
        return path
    planned = (path.parent/'plan.json').is_file()
    ensure(planned or not path.parent.name.startswith('study-'),'Нет плана эксперимента.')
    if planned:
        plan = store.read(path.parent/'plan.json')
        result = store.read(path.parent/'result.json')
        ensure(control<={s['sha256'] for s in plan['recipe']['holdout']},
               'Контрольные страницы не были отложены до генерации.')
        ensure(fingerprint(plan)==result['plan'] and any(
            row['file']==path.name and row['sha256']==case['sha256'] for row in result['frames']),
            'Нет связи с протоколом генерации.')
        sources = {i['sha256'] for i in plan['recipe']['references'].values()}
        for job in plan['recipe']['jobs']:
            if 'focus' in job:
                from mip import atelier_focus
                _,parents = atelier_focus.origin(root,plan['recipe']['book'],control,job['focus'])
                sources.update(parents)
        adapter = plan['recipe'].get('adapter')
        if adapter:
            data = local(root/'Logs',Path(adapter['dataset']))
            checkpoint = local(root/'Logs',Path(adapter['checkpoint']))
            meta,_ = atelier_profiles.metadata(root,checkpoint)
            ensure(digest(data)==meta['dataset'] and digest(checkpoint)==adapter['sha256'],
                   'Изменился учебный набор или адаптер.')
            sources.update(i['page_sha256'] for i in store.read(data)['samples'])
        ensure(set(proof)==sources and not sources.intersection(control),'Проверьте разделение данных.')
    return path


def project_text(canvas,xy,text,size,ink='#edf0f7',bold=False):
    path = Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/('seguisb.ttf' if bold else 'segoeui.ttf')
    font = ImageFont.truetype(str(path) if path.exists() else 'DejaVuSans.ttf',size)
    ImageDraw.Draw(canvas).text(xy,text,font=font,fill=ink,anchor='lt')


def paste(canvas,art,box,fill=False):
    x,y,w,h = box
    method = ImageOps.fit if fill else ImageOps.contain
    scaled = method(art,(w,h),method=Image.Resampling.LANCZOS)
    canvas.paste(scaled,(x+(w-scaled.width)//2,y+(h-scaled.height)//2))


def board(out,title,panels,ordered=False):
    """Fit whole images with their original aspect ratios. No face morphing."""
    n = len(panels)
    ensure(2<=n<=5,'В строке сравнения нужно от двух до пяти изображений.')
    w = {2:708,3:512,4:420,5:360}[n]
    h = round(w*min(1.40,max(im.height/im.width for _,_,im in panels)))
    bg = Image.new('RGB',(64+n*w+(n-1)*18,h+178),'#14171e')
    project_text(bg,(32,24),title,30,bold=True)
    for i,(tag,desc,im) in enumerate(panels):
        x = 32+i*(w+18)
        project_text(bg,(x,86),tag,22,ink='#fbb393' if ordered and i==1 else '#e3e7f2',bold=True)
        paste(bg,im,(x,124,w,h))
        project_text(bg,(x,140+h),desc,17,ink='#bfc6d7')
    bg.save(out)


def face_crop(im,box):
    l,t,r,b = box
    side = max(b-t,r-l)*1.20
    x,y = (l+r)/2,(b+t)/2
    side = min(side,*im.size)
    left = max(0,min(im.width-side,x-side/2))
    top = max(0,min(im.height-side,y-side/2))
    return im.crop((round(left),round(top),round(left+side),round(top+side)))


def pose_evidence(pic):
    """Keep only confidently localized joints inside the frame. Never complete occluded arms."""
    import pose
    gray = np.asarray(pic.convert('L'))
    points = pose.skeleton(gray,[0,0,*pic.size])
    return {str(i):[round(x/pic.width,4),round(y/pic.height,4),round(q,4)]
            for i,(x,y,q) in enumerate(points.tolist())
            if (i==0 or 5<=i<=16) and q>=.36 and 0<=x<pic.width and 0<=y<pic.height}


def eye_alignment(pic,points):
    """Same roll and eye spacing for the comparison sheet, no change to face proportions."""
    (x,y),(u,v) = points
    ensure(all(type(t) in (float,int) for t in (x,y,u,v)) and
           0<=x<u<pic.width and 0<=min(y,v)<=max(y,v)<pic.height and u-x>=12,
           'Отметьте два видимых зрачка слева направо.')
    # PIL requires the inverse transformation, from the sheet to the unmodified image.
    a,b = (u-x)/108.,(v-y)/108.
    tx,ty = (x+u)/2-209*a+192*b,(y+v)/2-209*b-192*a
    return pic.transform((418,418),Image.Transform.AFFINE,(a,-b,tx,b,a,ty),
                         Image.Resampling.BICUBIC,fillcolor='#282b32')


def faces(out,rows,title='Лицо  /  сравнение крупным планом'):
    w = 418
    bg = Image.new('RGB',(56+len(rows)*(w+12),w+131),'#14171e')
    project_text(bg,(32,22),title,28,bold=True)
    for i,(label,pic,selected) in enumerate(rows):
        x = 32+i*(w+12)
        project_text(bg,(x,72),label,20,ink='#fbb393' if selected else '#d3d9e7',bold=True)
        paste(bg,pic,(x,108,w,w))
    bg.save(out)


def gallery(stage,samples,frames,winner,baseline=None,companion=None):
    items = samples+frames
    nav = []
    for row in items:
        key = row['id']
        nav.append('<button data-id="'+key+'" title="'+html.escape(row['detail'],quote=True)+'">'+
                   html.escape(row['label'])+'</button>')
    body = (Path(__file__).with_name('atelier_pilot.html')).read_text('utf-8')
    # A previous drawing can sit on the left without being used as a canonical reference.
    data = {'winner':winner,'source':items[0]['id'],'baseline':baseline,'companion':companion,
            'sources':[r['id'] for r in samples]+([baseline] if baseline else []),
            'cases':[r['id'] for r in frames if r['id']!=baseline],
            'faces':(stage/'Faces.png').exists(),'aligned':(stage/'Aligned.png').exists(),
            'items':{r['id']:[r['label'],r['detail']] for r in items}}
    body = body.replace('%ITEMS%',''.join(nav)).replace('%DATA%',json.dumps(data,ensure_ascii=False).replace('<','\\u003c'))
    (stage/'Compare.html').write_text(body,encoding='utf-8')


def publish(root,label,reader=None,estimate=pose_evidence):
    ensure(REGION.fullmatch(label),'Неверный код просмотра.')
    decision = child(root/'Logs/atelier','review-'+label)/'choice.json'
    choice = store.read(decision)
    recipe = choice['spec']
    ensure(fingerprint(recipe)==choice['sha256'],'Изменился протокол решения.')
    book = child(root/'input',recipe['book'])
    final = child(child(child(root/'Result','Illustrations'),book.name),label)
    ensure(not final.exists(),'Выдача уже существует.')
    stage = child(final.parent,'.partial-'+uuid4().hex)
    assets = stage/'images'
    keep = recipe['winner']
    samples,frames = recipe['sources'],recipe['candidates']
    control = {item['sha256'] for item in samples if item['control']}
    verified = {row['id']:check_case(root,row,control) for row in frames}
    for row in samples:
        checked(row,book)
    assets.mkdir(parents=True)
    for row in samples:
        pic = checked_crop(checked(row,book),row['box'])
        pic.save(assets/(row['id']+'.png'))
    for row in frames:
        src = verified[row['id']]
        dest = assets/(row['id']+'.png')
        shutil.copyfile(src,dest)
        ensure(digest(dest)==row['sha256'],'Вариант изменился при копировании.')
    companion = recipe.get('companion')
    baseline = recipe.get('baseline')
    selected = [keep]+([companion] if companion else [])
    output = {}
    for key,name in zip(selected,('Art.png','Art-2.png')):
        raw = assets/(key+'.png')
        shutil.copyfile(raw,stage/name)
        ensure(digest(stage/name)==digest(raw),'Файл вывода отличается от выбранного оригинала.')
        output[key] = name
    reader = reader or portrait_score.Reader(root)
    table = {}
    closeups = {}
    face_order = [s['id'] for s in samples[:3]]
    if baseline:
        face_order = [samples[0]['id'],baseline]
    face_order += selected
    all_items = {r['id']:r for r in samples+frames}
    def picture(key):
        with Image.open(assets/(key+'.png')) as im:
            return im.convert('RGB')
    for key,row in all_items.items():
        path = assets/(key+'.png')
        detection = reader.extract(path)
        if len(detection)==1 and detection[0]['rotate']==0:
            table[key] = dict(head=detection[0]['head'],face=detection[0]['face'])
        else:
            table[key] = dict(unresolved=True)
        if key in face_order:
            box = row.get('head',table[key].get('head'))
            if box:
                closeups[key] = (row['label'],face_crop(picture(key),box),key in selected)
        if key in (samples[0]['id'],keep) or key not in [s['id'] for s in samples]:
            table[key]['visible_joints'] = estimate(picture(key))
            scores = {}
            for ref in samples:
                result = reader.compare([assets/(ref['id']+'.png')],path)
                scores[ref['id']] = result['matches'][0] if result['status']=='measured' else None
            table[key]['checks'] = scores
    for i,group in enumerate(recipe['boards']):
        keys = group['ids']
        out = stage/('Comparison.png' if i==0 else f'Trial-{i}.png')
        board(out,group['title'],[(all_items[k]['label'],all_items[k]['detail'],picture(k)) for k in keys],i==0)
    if len(closeups)>=2:
        faces(stage/'Faces.png',[closeups[k] for k in face_order if k in closeups])
    aligned = [(all_items[k]['label'],eye_alignment(picture(k),all_items[k]['eyes']),k in selected)
               for k in face_order if 'eyes' in all_items[k]]
    if len(aligned)>=2:
        faces(stage/'Aligned.png',aligned,'Лицо  /  одинаковое расстояние между зрачками')
    gallery(stage,samples,frames,keep,baseline,companion)
    receipt = dict(choice=choice['sha256'],selection=keep,status='hypothesis',analysis=table,
                   outputs=output,baseline=baseline,
                   sources=samples,candidates=frames,boards=recipe['boards'],book=book.name,
                   measures=portrait_score.VERSION,selected_sha256=digest(stage/'Art.png'),
                   files={p.name:digest(p) for p in assets.iterdir()})
    store.write(stage/'Evidence.json',receipt)
    stage.rename(final)
    db = Knowledge(root/'Logs/platform/knowledge.sqlite3')
    db.append(studio_cards.work_key(root/'input',book),'generation.pilot',label,
              dict(sha256=receipt['selected_sha256'],choice=choice['sha256'],
                   result=(final/'Art.png').relative_to(root).as_posix(),references=samples,
                   selected=[dict(id=k,sha256=receipt['files'][k+'.png'],
                             file=(final/v).relative_to(root).as_posix()) for k,v in output.items()],
                   baseline=receipt['files'][baseline+'.png'] if baseline else None),
              dict(source='illustration-pilot',evidence=fingerprint(receipt)),status='hypothesis',expected=0)
    return final


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('freeze','publish'))
    parser.add_argument('label')
    parser.add_argument('--recipe',type=Path)
    opt = parser.parse_args()
    if opt.stage=='freeze':
        if not opt.recipe:
            parser.error('Pass --recipe pointing to the private review file in Logs.')
        print(freeze(ROOT,store.read(local(ROOT/'Logs',opt.recipe.resolve())),opt.label))
    else:
        print(publish(ROOT,opt.label))
