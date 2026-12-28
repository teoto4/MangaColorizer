"""Resolve colour from accepted MOSS outputs only. Archive no edits to originals or user feedback."""
from pathlib import Path
from collections import defaultdict
import os
import shutil
import sys
from urllib.parse import quote
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
import cv2
from mip import cloth_balance as balance,cloth_hair as hairs,cloth_book as bk,cloth_colour
from mip.cloth_book import ensure,child
from mip.runtime import digest,fingerprint
from moss_author_set import entry,checked,read,write
from moss_author_scores import pixels
from moss_continuity_publish import pack,last_pass
import moss_hair_balance as hb
import moss_chapter_balance as cb
from moss_book_flow import immutable,Pause,ADAPTER
from moss_book_light import Highlights
from moss_book_eyes import Eyes
from moss_book_ornaments import Ornaments
from moss_book_tones import Tones
import moss_book_complexion as complexion
import moss_book_witness as links
import moss_book_paper as balloons
from moss_book_scene import Panels
from moss_wardrobe_index import Owners,Scans

RELEASE='02.7'
PALETTE_RELEASE='02.8'


def fabric(job,table,ready):
    observed=[]
    parts={}
    owner=set()
    for i,rec in ready.items():
        row=table[i]
        if not row['policy']:
            continue
        signature,clips=cb.load(job,job/row['render'],job/row['controls'],i)
        ensure(signature['raw']==rec['raw'] and signature['scan']==rec['scan'] and
               signature['source']==rec['source'],'Ошибочная связь с одеждой.')
        owner.add(signature['owners'])
        parts[i]=(signature,clips)
        observed.extend((key,rec['source']['sha256'],o) for _,key,o in clips)
    ensure(len(owner)<=1,'Смешаны разные индексы персонажей.')
    goals=balance.consensus(observed)
    for k in list(goals):
        witnesses=[{tuple(pair) for pair in obs['witnesses']} for label,_,obs in observed if label==k and obs]
        if any(not x&y for j,x in enumerate(witnesses) for y in witnesses[j+1:]):
            del goals[k]
    return parts,goals


def shades(job,ready,fields,stamp,expand=True):
    if len(ready)<2:
        return {},{},[]
    source=Scans(job/'fields')
    people=Owners(source,job/'people')
    ids,seq,rows,dists,faces=hb.chapter(source,people,list(ready))
    subjects={}
    for i,record in ready.items():
        gray=checked(record['scan'],job)
        ensure(np.array_equal(source.image(i),pixels(gray,'L')),'Изменился исходник при согласовании.')
        heads=seq[ids.index(i)][0]['heads']
        loc=[k for k,r in enumerate(rows) if ids[r['page']]==i]
        hb.observe(source,i,pixels(checked(record['raw'],job),'RGB'),heads,loc,
                   fields,stamp,rows,subjects)
    groups,edges=hairs.groups(rows,dists,subjects)
    followers=hairs.followers(groups,rows,dists,subjects)
    colours=[hairs.palette(g,subjects) for g in groups]
    goals={j:c for g,c in zip(groups,colours) if c for j in g}
    goals.update({j:colours[v] for j,v in followers.items() if colours[v]})
    if expand:
        links.improve(source,ready,fields,stamp,ids,seq,rows,dists,subjects,goals,groups,edges)
    return subjects,goals,faces


def combine(i,raw,subjects,goals,parts,fabric_goals,inset=None,repeat=None):
    """No transfer across ambiguous overlaps. All proposals must refer to the same unaltered image."""
    proposals=[]
    stats={}
    extra=None
    if subjects:
        changed,mask,stats['hair']=hb.paint(raw,i,subjects,goals)
        if any('links' in g for g in goals.values()):
            extra=links.witness.contract(raw,changed,mask,stats['hair'],subjects,goals)
        if mask.any():
            proposals.append((1,changed,mask>0))
    if i in parts:
        signature,clips=parts[i]
        labels=pixels(checked(signature['label']),'L')
        selected=raw.copy()
        stats['cloth']=[]
        for key,k,obs in clips:
            if k not in fabric_goals or not obs:
                continue
            selected,amount=balance.correct(selected,labels==key,obs,fabric_goals[k])
            stats['cloth'].append(dict(key=key,track=k[1],goal=fabric_goals[k],**amount))
        mask=np.any(selected!=raw,axis=2)
        if mask.any():
            proposals.append((2,selected,mask))
    if inset is not None:
        ensure(inset.shape==raw.shape,'Различаются размеры двух портретов.')
        proposals.append((3,inset,np.any(inset!=raw,axis=2)))
    if repeat is not None:
        image,mask,proof=repeat
        ensure(image.shape==raw.shape and np.array_equal(mask,np.any(image!=raw,axis=2)),
               'Изменилась граница повторного ракурса.')
        stats['repeat']=proof
        if mask.any():
            proposals.append((5,image,mask))
    marks=np.zeros(raw.shape[:2],np.uint8)
    if extra is not None and extra.any():
        # A newly recovered view must never displace a garment or a cover reference.
        original=proposals[0][2]
        for _,_,m in proposals[1:]:
            original[extra&m]=False
    counts=np.zeros_like(marks)
    for _,_,m in proposals:
        counts+=m
    out=raw.copy()
    for ident,version,m in proposals:
        active=m&(counts==1)
        out[active]=version[active]
        marks[active]=ident
    if extra is not None:
        marks[extra&(marks==1)]=12
    changed=marks>0
    ensure(np.array_equal(changed,np.any(out!=raw,axis=2)),'Неверная граница изменения цвета.')
    delta=0.
    if changed.any():
        labs=[cloth_colour.linear_lab(pic[changed][None])[0,:,0] for pic in (out,raw)]
        delta=float(np.max(np.abs(labs[0]-labs[1])))
        ensure(delta<=.581,'Согласование изменило светлоту.')
    stats.update(changes=[int((marks==k).sum()) for k in (1,2,3)],conflicts=int((counts>1).sum()),
                 max_light=round(delta,5))
    return out,marks,stats


def save_result(dest,record,out,marks,stats):
    stage=dest.parent/('.partial-'+uuid4().hex)
    stage.mkdir(exist_ok=False)
    def save(name,image):
        with (stage/name).open('xb') as f:
            Image.fromarray(image).save(f,format='PNG')
        return dict(file=(dest/name).relative_to(ROOT).as_posix(),sha256=digest(stage/name))
    result=save('colour.png',out) if marks.any() else record['raw']
    write(stage/'ready.json',dict(record=record,notes=stats,
         result=result,changes=save('changes.png',marks)))
    ensure(not dest.exists(),'Файлы уже существуют.')
    stage.rename(dest)
    return result


def portrait_proposals(flow,table,ready,fields):
    job=flow.job
    evidence={}
    extra=set()
    by_run=defaultdict(list)
    # A panel can contain a verifiable portrait even without a verifiable
    # garment. The cover must still belong to this particular volume.
    fallback=None
    checked_cover=False
    for i in ready:
        row=table[i]
        guides=read(job/row['fields']/'setup.json')
        ref=guides.get('reference')
        if not ref and guides.get('standalone'):
            if not checked_cover:
                from moss_cover_plan import reference,excluded_pages
                blocked=excluded_pages(guides)
                hashes={r['scan']['sha256'] for r in flow.rows}
                if len(hashes)>=3 and not hashes.intersection(blocked):
                    source=Scans(job/'fields')
                    fallback,_=reference(source,Owners(source,job/'people'),flow.book,blocked)
                checked_cover=True
            ref=fallback
        if ref and 'hair' in ref['tones']:
            if ready[i]['source']['sha256'] in {ref[k]['sha256'] for k in ('cover','twin')}:
                continue
            for key in ('cover','twin'):
                matches=[k for k,r in enumerate(flow.rows) if r['scan']['sha256']==ref[key]['sha256']]
                ensure(matches,'Обложка не из этой книги.')
                extra.add(matches[0])
            by_run[row['render']].append(i)
    if len(ready)>1 or extra or complexion.available(flow,ADAPTER):
        flow.run('hair_fields',job.name,'fields','people',fields.name,*sorted(set(ready)|extra),'--gpu')
    for run,numbers in by_run.items():
        guide=table[numbers[0]]['fields']
        signature=fingerprint([digest(ROOT/v) for v in ('tools/moss_cover_inset.py',
             'engine/mip/cloth_relight.py','engine/mip/cloth_hair.py','tools/moss_hair_balance.py',
             'engine/mip/cloth_cast.py','tools/moss_cover_plan.py','engine/mip/cloth_colour.py')])
        target='inset-'+run+'-'+signature[:12]
        flow.run('cover_inset',job.name,'fields','people',fields.name,guide,run,target,*numbers,'--gpu')
        for i in numbers:
            receipt=job/target/str(i)/'ready.json'
            if not receipt.exists():
                continue
            rec=ready[i]
            path,signature=last_pass(job/target,i,checked(rec['scan'],job),checked(rec['raw'],job),
                                     job,'inset',job/run)
            evidence[str(i)]=dict(image=entry(path),receipt=signature)
    return evidence


def context(flow,table,ready,targets,tone_profile=None):
    """A single palette history for this volume. Different sampler branches share confirmed source IDs."""
    ensure(table.keys()==ready.keys() and set(targets)<=set(ready),'Нет опоры для выбранной страницы.')
    job=flow.job
    fields=job/'portraits'
    portraits=portrait_proposals(flow,table,ready,fields)
    multiple=len(ready)>1 or portraits or complexion.available(flow,ADAPTER)
    stamp=digest(fields/'setup.json') if multiple else None
    expand=not getattr(flow,'preserve_groups',False)
    subjects,tones,faces=shades(job,ready,fields,stamp,expand)
    parts,goals=fabric(job,table,ready)
    proof=balloons.recipe()
    panels=Panels(job,table,ready)
    lights=Highlights(job,{} if getattr(flow,'preserve_light',False) else portraits,ADAPTER)
    eyes=Eyes(lights,fields,stamp,flow.poll)
    skin=complexion.Complexion(flow,ADAPTER,table,ready,fields,stamp)
    ornaments=Ornaments(flow,ready)
    author=Tones(flow,ADAPTER,table,ready,tone_profile)
    flow.tone_notes={}
    flow.ornament_notes={}
    flow.skin_notes={}
    flow.link_notes={}
    flow.light_notes={}
    flow.eye_notes={}
    config=dict(version=bk.VERSION,recipe=digest(Path(__file__)),index=faces,fields=stamp,paper=proof,
                links=links.signatures() if expand else [],
                light=lights.config,eyes=eyes.config,skin=skin.config,
                ornaments=ornaments.config,author_tones=author.config,
                portrait=portraits,panels=panels.config,records=[ready[i] for i in sorted(ready)],
                eligible=sorted(ready),
                controls=[entry(fields/f'{i:04d}.json') for i in sorted(ready)] if multiple else [],
                code=[digest(Path(m.__file__)) for m in (balance,hairs,cb,hb,cloth_colour)])
    root=job/('context-'+fingerprint(config)[:16])
    flow.context_root=root
    root.mkdir(exist_ok=True)
    immutable(root/'setup.json',config)
    output={}
    for i in targets:
        if flow.poll():
            raise Pause()
        place=root/str(i)
        raw=pixels(checked(ready[i]['raw'],job),'RGB')
        if (place/'ready.json').is_file():
            known=read(place/'ready.json')
            ensure(known['record']==ready[i],'Изменился контекст страницы.')
            sample=pixels(checked(known['result'],job),'RGB')
            change=pixels(checked(known['changes'],place),'L')
            ensure(np.array_equal(change>0,np.any(raw!=sample,2)),'Не совпадает запись границ.')
            if known['notes'].get('paper'):
                checked(known['notes']['paper'],job)
            ensure(not (change==4).any() or np.all(sample[change==4]==
                   pixels(checked(ready[i]['scan'],job),'L')[change==4,None]),'Изменилась бумага.')
            if known['notes'].get('lighting'):
                ensure(i in lights.cases,'Свет без подтверждённой пары портретов.')
                flow.light_notes[i]=known['notes']['lighting']
            if known['notes'].get('eyes'):
                eyes.verify(known['notes']['eyes'])
                flow.eye_notes[i]=known['notes']['eyes']
            if known['notes'].get('links'):
                ensure(expand and 0<known['notes']['links']['pixels']==int((change==12).sum()),
                       'Неверная запись о повторных ракурсах.')
                flow.link_notes[i]=known['notes']['links']
            else:
                ensure(not (change==12).any(),'Перенос между ракурсами без подтверждения.')
            if skin.config:
                skin.verify(known['notes']['complexion'],change)
                flow.skin_notes[i]=known['notes']['complexion']
            else:
                ensure(not ((change==10)|(change==11)).any(),'Оттенки кожи без профиля.')
            gray=paper=None
            if i in ornaments.cases or author.config:
                gray=pixels(checked(ready[i]['scan'],job),'L')
                paper,_,_=balloons.assess(job,ready[i]['scan'],gray,proof,flow.poll)
            notes=known['notes'].get('author_tones')
            sample,change=author.verify(i,gray,raw,sample,change,paper,notes)
            if notes:
                flow.tone_notes[i]=notes
            detail=known['notes'].get('ornaments')
            ornaments.verify(i,raw,sample,change,detail,paper)
            if detail:
                flow.ornament_notes[i]=detail
            output[i]=known['result']
            continue
        prior=portraits.get(str(i))
        extra=pixels(checked(prior['image'],job),'RGB') if prior else None
        image,mask,stats=combine(i,raw,subjects,tones,parts,goals,extra,panels.apply(i,raw))
        gray=pixels(checked(ready[i]['scan'],job),'L')
        paper,info,receipt=balloons.assess(job,ready[i]['scan'],gray,proof,flow.poll)
        protected,changed,audit=balloons.paper.preserve(gray,raw,paper,info)
        # A confirmed region of paper has priority over colour hints.
        image[paper>0]=protected[paper>0]
        mask[paper>0]=0
        mask[changed]=4
        count=int((mask==12).sum())
        if count:
            selected=[n for n in stats['hair']['heads'] if n.get('proposed',{}).get('links') and n['pixels']]
            ensure(selected,'Нет обоснования для переноса цвета.')
            flow.link_notes[i]=stats['links']=dict(pixels=count,
                cases=[dict(face=n['portrait'],proof=n['proposed']['links']) for n in selected])
        image,mask,art=lights.apply(i,gray,raw,image,mask,paper)
        if art:
            stats['lighting']=art
            flow.light_notes[i]=art
        image,mask,detail=eyes.apply(i,gray,image,mask,paper)
        if detail:
            stats['eyes']=detail
            flow.eye_notes[i]=detail
        image,mask,skin_note=skin.apply(i,gray,image,mask,paper)
        if skin_note:
            stats['complexion']=skin_note
            flow.skin_notes[i]=skin_note
        image,mask,detail=ornaments.apply(i,image,mask,paper)
        if detail:
            stats['ornaments']=flow.ornament_notes[i]=detail
        image,mask,detail=author.apply(i,gray,image,mask,paper)
        if detail:
            stats['author_tones']=flow.tone_notes[i]=detail
        ensure(np.array_equal(mask>0,np.any(image!=raw,2)),'Неверная граница защиты бумаги.')
        stats.update(paper=receipt,restored=audit,changes=[int((mask==k).sum()) for k in range(1,15)])
        output[i]=save_result(place,ready[i],image,mask,stats)
    return output


def letters(flow,ready,pages):
    job=flow.job
    doc=dict(pages=[dict(index=i,scan=ready[i]['scan'],input=pages[i]) for i in sorted(pages)])
    name='paper-'+fingerprint(dict(doc=doc,ink=digest(ROOT/'engine/mip/cloth_lettering.py'),
                                   worker=digest(ROOT/'tools/moss_letter_proof.py')))[:18]
    plan=job/(name+'.json')
    immutable(plan,doc)
    if not flow.run('letter_proof',job.name,plan.name,name,optional=True):
        return pages,{}
    output={}
    notes={}
    for i,src in pages.items():
        result,signature=last_pass(job/name,i,checked(ready[i]['scan'],job),checked(src,job),job,'lettering',job)
        output[i]=entry(result)
        rec=read(job/name/str(i)/'ready.json')['notes']
        notes[i]=dict(proof=signature,**{k:rec[k] for k in ('verified','before','after','pixels','rollback')})
    return output,notes


def preserved(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'))


def export(flow,selected,refs,ready,prepared,ocr,paused=False):
    """Publish only complete pages. Keep user-owned PNGs outside caches and never replace them."""
    job=flow.job
    evidence=[]
    skipped=[]
    for i in selected:
        row=flow.rows[i]
        scan=row['scan']
        src=child(child(ROOT/'input',flow.book),Path(scan['file']).name)
        source=entry(src)
        ensure(source['sha256']==scan['sha256'],'Во время работы изменился оригинал '+src.name)
        if row['mode']=='preserve':
            evidence.append(dict(index=i,source=source,preserve=True,name=scan['name'],size=scan['size']))
            continue
        if row['mode']!='native':
            skipped.append(dict(index=i,name=src.name,reason='oversize'))
            continue
        origin=refs[i]
        if origin not in prepared:
            ensure(paused,'Пропущен результат '+src.name)
            skipped.append(dict(index=i,name=src.name,reason='paused'))
            continue
        proof=ready[origin]
        ensure(proof['source']['sha256']==source['sha256'],'Подмена оригинала.')
        evidence.append(dict(index=i,origin=origin,source=source,name=scan['name'],size=scan['size'],preserve=False,
                    scan=proof['scan'],raw=proof['raw'],result=prepared[origin],receipt=proof['record'],
                    seconds=proof['seconds'],peak=proof['peak'],type=ocr.get(origin)))
        if not paused and origin in getattr(flow,'light_notes',{}):
            evidence[-1]['lighting']=flow.light_notes[origin]
        if not paused and origin in getattr(flow,'eye_notes',{}):
            evidence[-1]['eyes']=flow.eye_notes[origin]
        if not paused and origin in getattr(flow,'skin_notes',{}):
            evidence[-1]['complexion']=flow.skin_notes[origin]
        if not paused and origin in getattr(flow,'link_notes',{}):
            evidence[-1]['links']=flow.link_notes[origin]
        if not paused and origin in getattr(flow,'ornament_notes',{}):
            evidence[-1]['ornaments']=flow.ornament_notes[origin]
        if not paused and origin in getattr(flow,'tone_notes',{}):
            evidence[-1]['author_tones']=flow.tone_notes[origin]
        if not paused and origin in getattr(flow,'raster_notes',{}):
            evidence[-1]['raster']=flow.raster_notes[origin]
        if not paused and origin in getattr(flow,'polish_notes',{}):
            evidence[-1]['polish']=flow.polish_notes[origin]
        if not paused and origin in getattr(flow,'pigment_notes',{}):
            evidence[-1]['pigment']=flow.pigment_notes[origin]
        if 'replay' in proof:
            checked(proof['replay'],job)
            evidence[-1]['replay']=proof['replay']
    if not evidence:
        return None
    status='пауза' if paused else 'проверка' if skipped else 'готово'
    release=PALETTE_RELEASE if any('pigment' in row for row in evidence) else RELEASE
    doc=dict(version=bk.VERSION,release=release,adapter=flow.adapter,book=flow.book,pages=evidence,
             selected=selected,skipped=skipped,paused=paused)
    if not paused and prepared:
        doc['palette']=dict(scope='selection' if getattr(flow,'selection_only',False) else 'book',
                            extra=getattr(flow,'palette_witnesses',[]),skipped=getattr(flow,'palette_skipped',[]))
    stem='MOSS '+release+' — '+flow.book[:54]+' — '+status+' '+fingerprint(doc)[:10]
    dest=child(ROOT/'Result',stem)
    if dest.exists():
        verify_album(dest,doc)
        return dest
    tmp=child(ROOT/'Result','.moss-'+uuid4().hex)
    tmp.mkdir()
    target=tmp/'Готовые'
    target.mkdir()
    data=[]
    outputs=[]
    for row in evidence:
        src=checked(row['source'],ROOT/'input')
        final=child(target,row['name']+'.png')
        if row['preserve']:
            with Image.open(src) as im:
                if im.format=='PNG':
                    with src.open('rb') as raw,final.open('xb') as f:
                        shutil.copyfileobj(raw,f)
                else:
                    with final.open('xb') as f:
                        im.convert('RGB').save(f,format='PNG')
            ensure(np.array_equal(preserved(final),preserved(src)),'Не совпадает цветной оригинал.')
        else:
            original=checked(row['result'],job)
            with original.open('rb') as raw,final.open('xb') as f:
                shutil.copyfileobj(raw,f)
            ensure(digest(final)==row['result']['sha256'],'Ошибка при копировании PNG.')
        size=row['size']
        outputs.append(dict(file=final.name,sha256=digest(final),size=size))
        if row['preserve']:
            continue
        variants={}
        name=row['name']
        for k,title,image in [('scan','Монохромный скан',checked(row['scan'],job)),
                              ('raw','MOSS · до согласования',checked(row['raw'],job)),
                              ('final','Готовая страница',final)]:
            if k=='raw' and row['raw']['sha256']==row['result']['sha256']:
                continue
            with Image.open(image) as pic:
                ensure(list(pic.size)==size and pic.format=='PNG','Не подтверждён размер готовой страницы.')
            path=quote(Path(os.path.relpath(image,tmp)).as_posix())
            variants[k]=dict(name=title,path=path,size=size,sha256=digest(image),
                             caption=f'{size[0]} × {size[1]}   ·   {title}',quality=None)
        hint='Цвет получен одним проходом MOSS с авторским профилем. Сравнение использует локальные файлы в Logs.'
        if paused:
            hint+=' Сохранено по паузе, без итогового согласования.'
        elif doc.get('palette',{}).get('extra'):
            hint+=f" Для сверки палитры доступны дополнительные RAW этой книги ({len(doc['palette']['extra'])})."
        if row.get('replay'):
            hint+=' Повторно использован проверенный RAW. Время и память указаны для исходного запуска.'
        if row.get('lighting'):
            hint+=' Светлые волосы сверены с обложкой и соседними кадрами. Яркость двух причёсок подобрана по образцу автора. Это гипотеза.'
        if row.get('eyes'):
            hint+=' Радужки получили палитру обложки по замкнутым границам скана. Сила бликов оценочная.'
        if row.get('complexion',{}).get('pixels'):
            hint+=' Оттенки кожи уточнены по кривой автора с сохранением светотени. Привязка фигуры оценочная.'
        if row.get('complexion',{}).get('hatching',{}).get('pixels'):
            hint+=' На штриховке лица добавлен оттенок из авторских образцов. Это гипотеза.'
        if row.get('links'):
            hint+=' Цвет волос сверялся по нескольким ракурсам из этой книги. Идентичность пока предположительная.'
        if row.get('ornaments'):
            hint+=' Оттенок повторяющейся детали предложен по двум другим оригиналам и их RAW.'
            if any(obj['sheen'] for obj in row['ornaments']['items']):
                hint+=' Блеск рассчитан по форме детали. Это гипотеза.'
        if row.get('author_tones',{}).get('pixels'):
            hint+=' Образцы этого автора уточнили оттенки с сохранением яркости. Это гипотеза.'
        if row.get('raster'):
            hint+=' Ослаблен цветной муар. Период определён по растровым точкам исходника.'
        if row.get('polish',{}).get('garment'):
            hint+=' Цвет одежды подсказали другие страницы этой книги. Это гипотеза.'
        if row.get('polish',{}).get('light'):
            hint+=' Яркость полутонов уточнена по исходному скану.'
        if row.get('pigment'):
            hint+=' Оттенки сверены с печатной палитрой. Цвет отдельных предметов остаётся предположением.'
            prior=checked(row['pigment']['source'],job)
            variants['prior']=dict(name='До палитры',path=quote(Path(os.path.relpath(prior,tmp)).as_posix()),
                                   size=size,sha256=digest(prior),caption='До палитры и финальной проверки текста',quality=None)
        if row['type'] and row['type']['verified']:
            info=row['type']
            hint+=f" Повторно прочитано {info['after']} из {info['verified']} проверяемых слов."
        data.append(dict(name=name,book=flow.book,kind='Авторский профиль '+release,note=hint,variants=variants))
    where=tmp/'Сравнить.html'
    if data:
        with where.open('x',encoding='utf-8') as stream:
            stream.write(pack([dict(name='Страницы',pages=data,left='scan')]))
    write(tmp/'receipt.json',dict(meta=doc,files=outputs,gallery=digest(where) if data else None))
    verify_album(tmp,doc)
    ensure(not dest.exists() and dest.parent==tmp.parent==(ROOT/'Result').resolve(),'Результат уже существует.')
    tmp.rename(dest)
    verify_album(dest,doc)
    return dest


def verify_album(dest,meta):
    record=read(dest/'receipt.json')
    ensure(record['meta']==meta and len(record['files'])==len(meta['pages']),'Проверьте имя результата.')
    if record['gallery']:
        ensure(digest(dest/'Сравнить.html')==record['gallery'],'Галерея была изменена.')
    for item,row in zip(record['files'],meta['pages']):
        path=child(dest/'Готовые',item['file'])
        ensure(item['file']==row['name']+'.png' and digest(path)==item['sha256'],'Готовая страница отредактирована.')
        with Image.open(path) as result:
            ensure(list(result.size)==item['size']==row['size'] and result.format=='PNG',
                   'Сохранён неверный размер страницы.')
        if row['preserve']:
            ensure(np.array_equal(preserved(path),preserved(checked(row['source'],ROOT/'input'))),
                   'Изменена цветная обложка.')
        else:
            ensure(item['sha256']==row['result']['sha256'],'Изменена раскраска.')
