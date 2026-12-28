"""Versioned translation gallery and independent pixel checks on the two raster layers."""
import json
from pathlib import Path
import shutil
import uuid

import numpy as np
from PIL import Image

from . import translation_letter as lettering
from . import translation_models as models
from .translation_scan import image
from .translation_job import put
from .runtime import digest,encode,fingerprint,local
from .knowledge import Knowledge

KINDS = {"en":"Английский","zh":"Китайский","ja":"Японский","ko":"Корейский","ru":"Русский",
         "und":"Язык не установлен"}


def store_png(path,pixels):
    with path.open('xb') as f:
        Image.fromarray(pixels).save(f,'PNG',compress_level=4)


def verify(path,original,mask):
    with Image.open(path) as im:
        out=np.asarray(im)
    if out.shape!=original.shape or not np.array_equal(out[mask==0],original[mask==0]):
        raise ValueError("Нарушена геометрия или пиксели вне маски")
    return dict(png=digest(path),allowed=int((mask>0).sum()),
                changed=int(np.any(original!=out,axis=2).sum()),outside=0)


def record(root,book,pages,target,proof,edition,reviewed):
    db=Knowledge(root/'Logs/platform/knowledge.sqlite3')
    work=book.relative_to(root).as_posix().lower()
    entries=[]
    for p in pages:
        for i,b in enumerate(p['blocks']):
            entries.append([p,b])
    for i,(p,b) in enumerate(entries):
        b['previous']=entries[i-1][1]['id'] if i else None
        b['next']=entries[i+1][1]['id'] if i+1<len(entries) else None
    for p in pages:
        source=dict(source='translation.pilot',page=p['sha256'],edition=edition,
                    recipe=fingerprint(proof),editorial=reviewed)
        data=dict(file=p["file"],page=p['number'],language=p['language'],target=target,
                  dimensions=p["size"],panels=p['panels'],dialogue=p["blocks"],
                  evidence=p.get("markers",[]),terms=p.get("terms",[]),note=p.get("editor_note",""))
        key=p["sha256"]+":"+target+":"+str(p["number"])
        latest=db.get(work,'translation.dialogue',key)
        if latest and (latest.status in {'confirmed','rejected'} or latest.value==data):
            continue
        db.append(work,"translation.dialogue",key,data,source,
                  expected=latest.number if latest else 0)
    return work


def publish(root,book,pages,target,proof,folder,*,edited=None,title=None):
    if not pages or (edited is not None and len(edited)!=len(pages)):
        raise ValueError("Неполная книга")
    book=local(root/'input',book)
    folder=local(root/'Result',folder)
    if folder.exists():
        raise FileExistsError(folder)
    fonts=models.assets(root)
    stage=folder.parent/('.partial-'+uuid.uuid4().hex)
    stage.mkdir(exist_ok=False,parents=True)
    for sub in ['Source','Auto','Masks','Details','Preview']+(['Reading'] if edited else []):
        (stage/sub).mkdir()
    ui=dict(title=title or book.name,target=KINDS[target],reviewed=bool(edited),pages=[])
    valid=[]
    for index,p in enumerate(pages):
        source=local(book,Path(p['file']))
        if source.parent!=book or digest(source)!=p['sha256']:
            raise ValueError("Исходник изменился, повторите распознавание")
        orig=image(source)
        if list(orig.shape[1::-1])!=p['size']:
            raise ValueError("Проверьте размер страницы")
        n=f"{p['number']:03d}"
        src='Source/'+n+source.suffix.lower()
        thumb='Preview/'+n+'.png'
        name='Auto/'+n+'.png'
        shutil.copyfile(source,stage/src)
        prev=Image.fromarray(orig)
        prev.thumbnail((190,282))
        prev.save(stage/thumb)
        auto,m,meta=lettering.compose(orig,p["blocks"],fonts)
        store_png(stage/name,auto)
        store_png(stage/'Masks'/(n+'-auto.png'),m)
        metrics=dict(source=p["sha256"],auto=verify(stage/name,orig,m),blocks=meta)
        final_page=edited[index] if edited else p
        reviewed=final_page['blocks']
        if final_page["sha256"]!=p["sha256"] or {b["id"] for b in reviewed}!={b["id"] for b in p["blocks"]}:
            raise ValueError("Чужая вычитка")
        real=name
        if edited:
            safe,base,layout=lettering.compose(orig,reviewed,fonts)
            full,allowed=lettering.reading_copy(safe,base,reviewed,layout,fonts)
            real='Reading/'+n+'.png'
            store_png(stage/real,full)
            store_png(stage/'Masks'/(n+'-reading.png'),allowed)
            metrics.update(reading=verify(stage/real,orig,allowed),review=layout)
        else:
            layout=meta
        if digest(source)!=p["sha256"] or digest(stage/src)!=p["sha256"]:
            raise ValueError("Файл изменился в процессе работы")
        by_id={b['id']:(b,r) for b,r in zip(p["blocks"],meta,strict=True)}
        rows=[]
        for b,check in zip(reviewed,layout,strict=True):
            raw,measured=by_id[b['id']]
            if b.get("hold")=="excluded" and edited:
                continue
            rows.append(dict(id=b['id'],panel=b.get('panel'),speaker=b['speaker'],guess=raw['speaker'],
                             source=b["source"],ocr=raw.get('ocr',''),visual=raw.get('visual',''),
                             translation=b['translation'],draft=raw.get("draft",""),
                             auto=raw['translation'],first=raw.get("before_proof",""),
                             suggestion=raw.get("suggestion",""),
                             warnings=raw.get("warnings",[]),status=measured['status'],status2=check['status']))
        ui['pages'].append(dict(number=p["number"],label=source.name,lang=KINDS.get(p['language'],'Авто'),
                               size=p["size"],thumb=thumb,src=src,auto=name,final=real,rows=rows,
                               summary=p['story']['summary'],note=final_page.get('editor_note',''),
                               markers=p.get("markers",[])))
        valid.append(metrics)
        put(stage/'Details'/(n+'.json'),dict(auto=p,reviewed=final_page if edited else None,
                                            metrics=metrics))
    html=(root/'tools/translation.html').read_text(encoding="utf-8")
    if html.count('__MIP_PAYLOAD__')!=1:
        raise ValueError("Не найдена заготовка просмотра")
    (stage/'Read.html').write_text(html.replace('__MIP_PAYLOAD__',encode(ui).replace('<','\\u003c')),encoding="utf-8")
    edition=fingerprint([p['sha256'] for p in pages]+[proof,target,valid])
    work=record(root,book,edited or pages,target,proof,edition,bool(edited))
    put(stage/'Edition.json',dict(book=book.relative_to(root/'input').as_posix(),work=work,
                                  reviewed=bool(edited),edition=edition,recipe=proof,
                                  results=valid,target=target,version=1))
    stage.rename(folder)
    return folder/'Read.html'
