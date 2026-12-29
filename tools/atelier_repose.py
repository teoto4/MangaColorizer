"""One local illustration study. Optionally pair originals with a proven earlier portrait."""
from pathlib import Path
import argparse
import os
import re
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from PIL import Image
from mip import atelier,atelier_store as store,studio_cards
from mip.cloth_book import child,ensure,EXTENSIONS
from mip.runtime import digest,fingerprint,local,local_gpu_job

VERSION = 'illustration-pilot-2'
ENGINES = {'moss4':'moss','snap3':'base','anima':'base'}
REGION = re.compile(r'[a-z][a-z0-9_-]{0,40}')


def checked(entry,book):
    src = child(book,entry['page'])
    ensure(src.suffix.lower() in EXTENSIONS and digest(src)==entry['sha256'],
           'Неверный источник или страница изменилась.')
    return src


def originals(recipe,book):
    """Split by page content before cropping. Duplicate editions cannot cross the split."""
    blocked = {digest(checked(row,book)) for row in recipe['holdout']}
    ensure(blocked,'Укажите контрольные страницы.')
    refs = {}
    for key,source in recipe['references'].items():
        ensure(REGION.fullmatch(key) and source['sha256'] not in blocked,
               'Контрольные страницы нельзя использовать при генерации.')
        src = checked(source,book)
        with Image.open(src) as im:
            l,t,r,b = source['box']
            ensure(all(type(v) is int for v in (l,t,r,b)) and 0<=l<r<=im.width and
                   0<=t<b<=im.height and min(r-l,b-t)>=64 and getattr(im,'n_frames',1)==1 and
                   im.getexif().get(274,1) in (1,None),'Неверный фрагмент страницы.')
            refs[key] = im.crop((l,t,r,b)).convert('RGB')
    ensure(1<=len(refs)<=8,'Нужно от одного до восьми фрагментов.')
    return refs,blocked


def portrait_refs(root,recipe,refs,blocked):
    """Keep generated likenesses separate from originals. Disallow feedback chains."""
    from mip import atelier_focus
    portraits = recipe.get('portraits',{})
    if not portraits:
        return
    ensure(recipe['engine']=='moss4' and len(portraits)<=2,'Неверный набор портретов.')
    originals_used = set(refs)
    for key,source in portraits.items():
        ensure(REGION.fullmatch(key) and key not in refs,'Повтор имени референса.')
        src,_ = atelier_focus.origin(root,recipe['book'],blocked,source,portrait=True)
        with Image.open(src) as im:
            l,t,r,b = source['box']
            ensure(im.format=='PNG' and im.mode=='RGB' and im.n_frames==1 and
                   all(type(v) is int for v in (l,t,r,b)) and 0<=l<r<=im.width and
                   0<=t<b<=im.height,'Неверные границы портрета.')
            refs[key] = im.crop((l,t,r,b))
    for job in recipe['jobs']:
        ensure(originals_used.intersection(job['refs']),'Сохраните минимум один исходный фрагмент.')


def validate_adapter(root,spec,blocked,book):
    """Only import locally trained, attested Anima character weights from this book."""
    from mip import atelier_profiles
    logs = root/'Logs'
    dataset,path = [local(logs,Path(spec[key])) for key in ('dataset','checkpoint')]
    ensure(path.suffix=='.safetensors' and digest(path)==spec['sha256'],'Изменились веса адаптера.')
    data = store.read(dataset)
    ensure(data['kind']=='character' and data['samples'] and blocked<=set(data['holdout']),
           'Не выделены контрольные страницы обучения.')
    for item in data['samples']:
        ensure(item['page_sha256'] not in blocked and
               digest(child(book,item['source']))==item['page_sha256'] and
               digest(child(dataset.parent,item['image']))==item['sha256'],'Проверьте материал обучения.')
        if item.get('mask'):
            ensure(digest(child(dataset.parent,item['mask']))==item['mask_sha256'],'Изменилась маска.')
    meta,n = atelier_profiles.metadata(root,path)
    base = root/'engine/studio_runtime/comfy/models'
    ensure(n>0 and meta['dataset']==digest(dataset) and meta['trigger']==data['trigger'] and
           meta['trainer']==digest(root/'engine/studio_train.py'),'Адаптер от другого обучения.')
    name = 'library/'+spec['sha256']+'.safetensors'
    dest = local(base/'loras',Path(name))
    dest.parent.mkdir(exist_ok=True)
    atelier_profiles._copy(path,dest,spec['sha256'])
    return dict(file=name,sha256=spec['sha256'])


def build_job(spec,folder,engine,refs,adapter=None):
    ensure(engine in ENGINES and REGION.fullmatch(spec['id']),'Неизвестный метод или имя.')
    names = spec.get('refs',[])
    ensure(isinstance(names,list) and all(k in refs for k in names) and len(set(names))==len(names),
           'Проверьте список референсов.')
    mode = spec.get('mode','cs')
    ensure((engine=='anima' and not names and mode=='cs') or
           (engine!='anima' and ((mode in ('char','cs') and 1<=len(names)<=3)
                                  or (mode=='mix' and len(names) in (2,3)))),
           'Неверный набор референсов.')
    ensure(type(spec['seed']) is int and 0<=spec['seed']<2**31 and
           isinstance(spec['text'],str) and spec['text'].strip() and
           isinstance(spec.get('negative',''),str),'Проверьте seed и описание.')
    w,h = spec.get('size',[832,1152])
    ensure(all(type(v) is int and 512<=v<=1536 and v%32==0 for v in (w,h)) and
           w*h<=1280*1024,'Проверьте размер иллюстрации.')
    steps = spec.get('steps',28)
    ensure(type(steps) is int and 18<=steps<=44,'Неверное число шагов.')
    job = dict(engine=engine,backbone=ENGINES[engine],sampler='euler',scheduler='simple',
               seed=spec['seed'],steps=steps,cfg=4. if engine=='moss4' else 4.5,
               refs=[str(folder/('ref-'+k+'.png')) for k in names],reference_mode=mode,
               text=spec['text'],negative=spec.get('negative',''),two_characters=False,
               width=w,height=h,output=str(folder/('out-'+spec['id']+'.png')),
               stop_file=str(folder/'stop.request'))
    for field in ('fidelity','character_strength','style_strength','weight_2','weight_3'):
        if field in spec or field=='fidelity':
            value = float(spec.get(field,1.))
            ensure(0<value<=(1. if field=='fidelity' else 1.5),'Неверная сила референса.')
            ensure(field=='fidelity' or (mode=='mix' and field.endswith('_strength')) or
                   (field.startswith('weight_') and mode!='mix' and engine=='snap3'),
                   'Этот параметр не применяется выбранным адаптером.')
            job[field] = value
    if engine=='moss4':
        job['slg'] = 22
    if 'focus' in spec:
        from mip import atelier_focus
        ensure(engine=='moss4','Локальный проход доступен для MOSS.')
        atelier_focus.fields(spec['focus'],w,h)
        job['focus'] = spec['focus']
    if 'adapter_strength' in spec:
        strength = float(spec['adapter_strength'])
        ensure(adapter and engine!='moss4' and 0<strength<=1.5,'Несовместимый адаптер.')
        job['adapters'] = [dict(adapter,strength=strength)]
    return job


def render(root,recipe,label):
    ensure(REGION.fullmatch(label),'Укажите короткое имя эксперимента латиницей.')
    book = child(root/'input',recipe['book'])
    refs,blocked = originals(recipe,book)
    portrait_refs(root,recipe,refs,blocked)
    engine = recipe['engine']
    requests = recipe['jobs']
    ensure(1<=len(requests)<=5 and len({c['id'] for c in requests})==len(requests),
           'Ожидается до пяти разных имён.')
    uses_adapter = any('adapter_strength' in c for c in requests)
    wants_art = any('art_strength' in c for c in requests)
    ensure(uses_adapter==('adapter' in recipe) and not (uses_adapter and engine=='moss4') and
           wants_art==('art_adapter' in recipe) and (not wants_art or engine=='moss4'),
           'Для MOSS и Anima нужны разные адаптеры.')
    folder = child(root/'Logs/atelier','study-'+label)
    ensure(not folder.exists(),'Каталог занят. Укажите новое имя.')
    adapter = validate_adapter(root,recipe['adapter'],blocked,book) if uses_adapter else None
    jobs = [build_job(c,folder,engine,refs,adapter) for c in requests]
    if wants_art:
        from mip import atelier_adapter
        art = atelier_adapter.proof(root,recipe['book'],blocked,recipe['art_adapter'])
        for request,job in zip(requests,jobs):
            if 'art_strength' in request:
                strength = request['art_strength']
                ensure(type(strength) in (float,int) and 0 < strength <= 1.25,'Неверный вес LoRA.')
                job['art_adapter'] = dict(art,strength=strength)
    parents = {}
    for job in jobs:
        if 'focus' in job:
            from mip import atelier_focus
            src,_ = atelier_focus.origin(root,recipe['book'],blocked,job['focus'])
            with Image.open(src) as im:
                ensure(im.mode=='RGB' and im.size==(job['width'],job['height']),'Изменилось разрешение.')
            parents['parent-'+Path(job['output']).stem+'.png'] = (src,job['focus']['sha256'])
    start = time.monotonic()
    weights = store.verify(root,jobs,{})
    folder.mkdir(parents=True,exist_ok=False)
    for k,im in refs.items():
        im.save(folder/('ref-'+k+'.png'))
    sources = {p.name:digest(p) for p in folder.glob('ref-*.png')}
    for name,(src,sha) in parents.items():
        shutil.copyfile(src,folder/name)
        sources[name]=sha
    stamp = dict(version=VERSION,work=studio_cards.work_key(root/'input',book),recipe=recipe,
                 weights=weights,refs=sources,worker=digest(atelier.worker_script(root,jobs)),
                 runner=digest(Path(__file__)))
    if parents:
        stamp['focus_worker'] = digest(Path(atelier_focus.__file__))
    if wants_art:
        stamp['art_loader'] = digest(Path(atelier_adapter.__file__))
    store.write(folder/'plan.json',stamp)
    print(folder,flush=True)
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    with local_gpu_job(root):
        rc = atelier.execute(root,folder,jobs,lambda **kw:None)
    ensure(rc==0,'Проверьте engine.log в каталоге прогона.')
    ensure(all(digest(child(folder,key))==sha for key,sha in sources.items()),'Изменился референс.')
    frames = []
    for c,job in zip(requests,jobs):
        out = Path(job['output'])
        with Image.open(out) as im:
            ensure(im.format=='PNG' and list(im.size)==[job['width'],job['height']],'Неверный формат.')
            im.verify()
        sha = digest(out)
        if engine=='moss4':
            proof = store.read(out.with_suffix('.moss.json'))
            ensure(proof['sha256']==sha and proof['read_count']>=job['steps']-1,'Нет подтверждения SnapRef.')
            if 'art_adapter' in job:
                att = job['art_adapter']
                ensure(proof['illustration']==dict(att,layers=(42-att['first'])*2),
                       'Не подтверждена LoRA иллюстрации.')
            if 'focus' in job:
                import numpy as np
                cfg = job['focus']
                with Image.open(folder/('parent-'+out.name)) as prev,Image.open(out) as rendered:
                    old,new = np.array(prev),np.array(rendered)
                _,alpha = atelier_focus.fields(cfg,job['width'],job['height'])
                changed = np.any(new!=old,axis=2)
                ensure(proof['focus']['parent']==cfg['sha256'] and
                       0<int(changed.sum())==proof['focus']['changed'] and
                       not np.any(changed & (alpha==0)),'Локальный проход вышел за пределы области.')
        if 'adapters' in job:
            proof = store.read(out.with_suffix('.adapters.json'))
            ensure(proof['sha256']==sha and proof['adapters'][0]['sha256']==adapter['sha256'] and
                   proof['adapters'][0]['layers']>0,'Нет подтверждения адаптера.')
        frames.append(dict(id=c['id'],file=out.name,sha256=sha))
    store.write(folder/'result.json',dict(plan=fingerprint(stamp),frames=frames,
               seconds=round(time.monotonic()-start,3),status='hypothesis'))
    return frames


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recipe',type=Path,help='Private JSON inside Logs')
    parser.add_argument('label')
    args = parser.parse_args()
    print(render(ROOT,store.read(local(ROOT/'Logs',args.recipe.resolve())),args.label))
