"""One source-only paper assessment per page for the local MOSS book reader."""
from pathlib import Path
import sys
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
from mip import cloth_paper as paper,press_bubbles as model,cloth_balance,wardrobe
from mip.runtime import digest,fingerprint
from mip.cloth_book import ensure,child
from moss_author_set import entry,checked,read,write
from moss_author_scores import pixels
from moss_book_flow import immutable,Pause


def recipe():
    return dict(schema=paper.VERSION,model=model.MODEL if model.available(ROOT) else None,
                package=digest(Path(model.__file__)),rules=digest(Path(paper.__file__)),
                alignment=digest(Path(cloth_balance.__file__)),worker=digest(Path(__file__)))


def save(stage,dest,name,image):
    path=stage/name
    with path.open('xb') as f:
        Image.fromarray(image).save(f,format='PNG')
    return dict(file=(dest/name).relative_to(ROOT).as_posix(),sha256=digest(path))


def assess(job,scan,gray,stamp,stop):
    """Never infer from a coloured image. Same scan may be used in several selections."""
    ensure(gray.dtype==np.uint8 and gray.ndim==2,'Неверный формат скана.')
    if not stamp['model']:
        return np.zeros_like(gray,'u2'),[],None
    slot=child(job,'words-'+fingerprint(dict(scan=scan['sha256'],recipe=stamp))[:24])
    receipt=slot/'proof.json'
    if receipt.is_file():
        previous=read(receipt)
        ensure(previous['scan']==scan['sha256'] and previous['recipe']==stamp,
               'Изменились условия проверки реплик.')
        with Image.open(checked(previous['sheet'],slot)) as img:
            field=np.array(img,dtype='u2')
        ensure(field.shape==gray.shape,'Изменились границы реплик.')
        return field,previous['info'],entry(receipt)
    if stop():
        raise Pause()
    try:
        score,env=model.estimate(ROOT,gray,stop)
    except InterruptedError:
        raise Pause() from None
    mask,_,count=model.geometry(score,gray.shape[::-1])
    field,info=paper.printed(gray,mask)
    temp=job/('.partial-'+uuid4().hex)
    temp.mkdir(exist_ok=False)
    sheet=save(temp,slot,'paper.png',field)
    write(temp/'proof.json',dict(scan=scan['sha256'],recipe=stamp,implementation=env,
          hosts=count,sheet=sheet,info=info))
    ensure(not slot.exists(),'Запись проверки реплик уже существует.')
    temp.rename(slot)
    return field,info,entry(receipt)


def write_guides(job,i,origin,targets,out,controls,old,new,maskkey,regkey,stamp,stop):
    g=origin/str(i)
    c=targets/str(i)
    src=read(g/'guide.json')
    rec=read(c/'regions.json')
    ensure(src['index']==i==rec['index'] and src['setup']==old and rec['spec']==maskkey and
           digest(g/'guide.json')==rec['input'],'Не совпадают подписи цветовых подсказок.')
    checked(src['source'],ROOT/'input')
    gray=pixels(checked(src['scan'],g),'L')
    field,_,proof=assess(job,src['scan'],gray,stamp,stop)
    hint=pixels(checked(src['hint'],g),'RGB')
    tags=pixels(checked(src['mask'],g),'L')
    mask=pixels(checked(rec['regions'],c),'L')
    art,labels,regions,claims,stats=paper.exclude(gray,hint,tags,mask,rec['targets'],field)
    # No extra branch for pages whose conditioning already respects all letters.
    if not stats['hints'] and not stats['controls']:
        return False
    dest=out/str(i)
    box=controls/str(i)
    token=dict(origin=entry(g/'guide.json'),prior=entry(c/'regions.json'),evidence=proof,**stats)
    if dest.exists():
        spec=read(dest/'guide.json')
        ensure(spec['paper']==token and spec['index']==i and spec['setup']==new and
               spec['source']==src['source'],'Подсказка к репликам изменилась.')
        for name,value,mode in [('scan',gray,'L'),('hint',art,'RGB'),('mask',labels,'L')]:
            ensure(np.array_equal(pixels(checked(spec[name],dest),mode),value),'Подсказки не совпали.')
    else:
        stage=out/('.partial-'+uuid4().hex)
        stage.mkdir(exist_ok=False)
        coverage={wardrobe.LABELS[k]:int(np.count_nonzero((labels==k)&np.any(art!=gray[:,:,None],axis=2)))
                  for k in (1,2,3)}
        guide=dict(src,setup=new,paper=token,coverage=coverage,
                   scan=save(stage,dest,'scan.png',gray),hint=save(stage,dest,'hint.png',art),
                   mask=save(stage,dest,'labels.png',labels))
        write(stage/'guide.json',guide)
        stage.rename(dest)
    signature=digest(dest/'guide.json')
    if box.exists():
        prior=read(box/'regions.json')
        ensure(prior['input']==signature and prior['spec']==regkey and prior['targets']==claims and
               prior['paper']==token and np.array_equal(regions,pixels(checked(prior['regions'],box),'L')),
               'Изменилась маска текста.')
    else:
        stage=controls/('.partial-'+uuid4().hex)
        stage.mkdir(exist_ok=False)
        clean=dict(rec,spec=regkey,input=signature,targets=claims,paper=token,
                   regions=save(stage,box,'regions.png',regions))
        write(stage/'regions.json',clean)
        stage.rename(box)
    return True


def points(flow,groups):
    stamp=recipe()
    if not stamp['model']:
        return groups
    output=[]
    job=flow.job
    for hints,masks,ids in groups:
        source=child(job,hints)
        fields=child(job,masks)
        old=digest(source/'setup.json')
        lock=digest(fields/'setup.json')
        base=read(source/'setup.json')
        previous=read(fields/'setup.json')
        ensure(previous['guide']==old,'Маски другой версии.')
        token=dict(code=stamp,origin=old,policy=lock)
        prefix='clean-'+fingerprint(token)[:10]+'-'
        out=child(job,prefix+hints)
        box=child(job,prefix+masks)
        out.mkdir(exist_ok=True)
        box.mkdir(exist_ok=True)
        immutable(out/'setup.json',dict(base,paper=token))
        new=digest(out/'setup.json')
        immutable(box/'setup.json',dict(previous,guide=new,paper=token))
        key=digest(box/'setup.json')
        untouched=[]
        modified=[]
        for i in ids:
            if flow.poll():
                raise Pause()
            changed=write_guides(job,i,source,fields,out,box,old,new,lock,key,stamp,flow.poll)
            (modified if changed else untouched).append(i)
        if untouched:
            output.append((hints,masks,untouched))
        if modified:
            output.append((out.name,box.name,modified))
    return output
