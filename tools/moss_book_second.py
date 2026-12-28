"""Veto contradicted MOSS inputs in an opt-in route. Existing RAWs are immutable."""
from pathlib import Path
import sys
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from mip import material_veto as mv,cloth_paper,wardrobe
from mip.runtime import digest,fingerprint
from mip.cloth_book import child,ensure
from moss_material_check import load_observation
from moss_author_set import entry,checked,read,write
from moss_author_scores import pixels
from moss_book_flow import immutable,Pause,ADAPTER
from moss_book_paper import save


def review_page(flow,folder,i,views,source,control,out,box):
    job=flow.job
    root=source/str(i)
    rules=control/str(i)
    spec=read(root/'guide.json')
    ctl=read(rules/'regions.json')
    ensure(spec['index']==i==ctl['index'] and spec['setup']==digest(source/'setup.json')
           and ctl['spec']==digest(control/'setup.json') and ctl['input']==digest(root/'guide.json')
           and spec['source']['sha256']==flow.rows[i]['scan']['sha256'],
           'Неверный источник подсказки для проверки материала.')
    gray=pixels(checked(spec['scan'],root),'L')
    hint=pixels(checked(spec['hint'],root),'RGB')
    tags=pixels(checked(spec['mask'],root),'L')
    mark=pixels(checked(ctl['regions'],rules),'L')
    target=views/f'{i:04}.npz'
    first,detail=load_observation(views,i,flow.rows[i]['scan'],job/'fields'/target.name,target)
    art,labels,regions,claims,blocked,audit=mv.withdraw(gray,hint,tags,mark,ctl['targets'],first,detail)
    if not audit['controls'] and not audit['hints']:
        return False
    token=dict(origin=entry(root/'guide.json'),prior=entry(rules/'regions.json'),
               scale=entry(target.with_suffix('.json')),model=entry(folder/'frozen.json'),**audit)
    dest=out/str(i)
    masks=box/str(i)
    guide_key=digest(out/'setup.json')
    mask_key=digest(box/'setup.json')
    if not dest.exists():
        temp=child(out,'.partial-'+uuid4().hex)
        temp.mkdir(exist_ok=False)
        area={wardrobe.LABELS[k]:int(np.count_nonzero((labels==k)&np.any(art!=gray[:,:,None],axis=2)))
              for k in (1,2,3)}
        updated=dict(spec,setup=guide_key,coverage=area,material_review=token,
                     scan=save(temp,dest,'scan.png',gray),hint=save(temp,dest,'hint.png',art),
                     mask=save(temp,dest,'labels.png',labels),
                     rejected=save(temp,dest,'withdrawn.png',blocked.astype('uint8')*255))
        write(temp/'guide.json',updated)
        temp.rename(dest)
    stored=read(dest/'guide.json')
    ensure(stored['setup']==guide_key and stored['material_review']==token and
           stored['index']==i and stored['source']==spec['source'],'Подмена проверки материала.')
    for key,mode,expected in (('scan','L',gray),('hint','RGB',art),('mask','L',labels),
                              ('rejected','L',blocked.astype('uint8')*255)):
        ensure(np.array_equal(pixels(checked(stored[key],dest),mode),expected),
               'Изменилась маска второго взгляда.')
    key=digest(dest/'guide.json')
    if not masks.exists():
        temp=child(box,'.partial-'+uuid4().hex)
        temp.mkdir(exist_ok=False)
        updated=dict(ctl,spec=mask_key,input=key,targets=claims,material_review=token,
                     regions=save(temp,masks,'regions.png',regions))
        write(temp/'regions.json',updated)
        temp.rename(masks)
    masks_spec=read(masks/'regions.json')
    ensure(masks_spec['index']==i and masks_spec['input']==key and masks_spec['spec']==mask_key and
           masks_spec['targets']==claims and masks_spec['material_review']==token and
           np.array_equal(regions,pixels(checked(masks_spec['regions'],masks),'L')),
           'Изменилась проверка управления цветом.')
    print('Проверка материала ·',flow.rows[i]['scan']['name'],'· снято подсказок',audit['hints'],
          '· пикселей контроллера',audit['controls'],flush=True)
    return True


def guard(flow,groups):
    """Only before the first receipt for the selected page, never when reopening a book."""
    if not getattr(flow,'material_review',False):
        return groups
    job=flow.job
    folder=child(ADAPTER.parent,ADAPTER.name+'-surfaces')
    ensure((folder/'frozen.json').is_file(),'Нет личного профиля материалов. Инструкция в MOSS_CONTINUITY.md.')
    model=read(folder/'frozen.json')
    blocked=set(model['keys'])
    allowed=[i for _,_,indices in groups for i in indices if flow.rows[i]['scan']['sha256'] not in blocked]
    if not allowed:
        print('Все эти страницы использовались для обучения материалов. Оставляю исходные подсказки.')
        return groups
    stamp=dict(schema=mv.VERSION,model=digest(folder/'frozen.json'),program=digest(Path(__file__)),
               code=[digest(Path(m.__file__)) for m in (mv,cloth_paper,mv.review)],
               tools=[digest(ROOT/'tools'/f) for f in ('moss_material_observe.py','moss_material_check.py',
                                                        'moss_material_book_views.py')])
    views=child(job,'detail-'+fingerprint(stamp)[:12])
    flow.run('material_book_views',job.name,folder.name,views.name,*allowed,studio=True)
    meta=read(views/'setup.json')
    ensure(meta['archive']==digest(job/'fields'/'plan.json') and meta['profile']==stamp['model'],
           'Проверка относится к другой книге или модели.')
    output=[]
    for field,regions,ids in groups:
        source=child(job,field)
        control=child(job,regions)
        old=read(source/'setup.json')
        masks=read(control/'setup.json')
        ensure(masks['guide']==digest(source/'setup.json'),'Другой набор областей.')
        token=dict(code=stamp,guide=masks['guide'],policy=digest(control/'setup.json'),
                   scales=digest(views/'setup.json'))
        prefix='inspect-'+fingerprint(token)[:10]+'-'
        out=child(job,prefix+field)
        box=child(job,prefix+regions)
        out.mkdir(exist_ok=True)
        box.mkdir(exist_ok=True)
        immutable(out/'setup.json',dict(old,material_review=token))
        immutable(box/'setup.json',dict(masks,guide=digest(out/'setup.json'),material_review=token))
        keep=[]
        changed=[]
        for i in ids:
            if flow.poll():
                raise Pause()
            modified=i in allowed and review_page(flow,folder,i,views,source,control,out,box)
            (changed if modified else keep).append(i)
        if keep:
            output.append((field,regions,keep))
        if changed:
            output.append((out.name,box.name,changed))
    return output
