"""Opt-in final print-pigment stage. No diffusion call and no model access to a held-out colour target."""
from pathlib import Path
from uuid import uuid4
import numpy as np
from mip import cloth_contracts as rules, cloth_pigment as pg, cloth_focus as focus, cloth_piece_blend, cloth_accents
from mip import cloth_raster, cloth_memory, cloth_colour, moss_light, press_light, ink_review
from mip.runtime import digest,fingerprint,local
from mip.cloth_book import ensure,child
from moss_author_set import entry,checked,read,write
from moss_author_scores import pixels
from moss_wardrobe_index import Scans
from moss_book_flow import Pause
from moss_region_cache import Locations,Observations
import moss_author_pigment as study
import moss_region_models as detectors
import moss_book_paper as paper

ROOT=Path(__file__).resolve().parents[1]


def verify(adapter):
    card=rules.portable(adapter)
    place=study.sibling(adapter)
    ensure(place.is_dir(),'Не собрана библиотека печатных цветов. См. MOSS_CONTINUITY.md.')
    model,doc=study.load(place,card)
    weights=list(detectors.catalogue(False))
    available=all(detectors.verify(ROOT/'models/illustrated-regions'/spec[0],spec)for *_,spec in weights)
    if not available:
        print('Дополнительные модели деталей не установлены. Доступна общая палитра.',flush=True)
    return model,card,doc['accents'],dict(library=entry(place/'profile.json'),profile=doc['signature'],
        networks=[spec[2]for *_,spec in weights] if available else [],
        recipe=[digest(Path(m.__file__))for m in (pg,focus,cloth_piece_blend,cloth_raster,cloth_memory,
                cloth_colour,moss_light,press_light,ink_review)],script=digest(Path(__file__)))


class Palette:
    def __init__(self,adapter,stop=lambda:False):
        self.model,self.card,self.samples,self.config=verify(adapter)
        self.stop=stop
        if self.config['networks']:
            self.loc=Locations(Path('moss-regions-v1'),stop)
            self.obs=Observations(Path('moss-regions-v1'),stop)

    def evaluate(self,gray,tokens,scores):
        observations=[]
        proposals=[]
        if self.config['networks']:
            try:
                boxes,observations=study.locate(gray,self.loc,self.obs)
                proposals=cloth_accents.assign(gray.shape,tokens,boxes,self.samples)
            except InterruptedError as exc:
                raise Pause() from exc
        if self.stop():
            raise Pause()
        field=pg.neighbours(self.model,tokens)
        return field,cloth_accents.fields(gray.shape,proposals),dict(regions=proposals,observations=observations)

    def apply(self,gray,render,raw,scores,block,field,attention):
        ensure(render.shape==raw.shape==gray.shape+(3,),'Размер скана и раскраски различается.')
        forbid=block|(gray<14)|(moss_light.luma(render)<12)
        layer,peaks=attention
        out,info=pg.grade(gray,render,raw,scores,field,self.model['curves'],forbid,layer,peaks)
        mask=np.any(render!=out,axis=2)
        ensure(not mask[forbid].any() and np.array_equal(moss_light.luma(out),moss_light.luma(render)),
               'Нарушена защита печати или исходного света.')
        info.update(pixels=int(mask.sum()),active_focus=int((mask&(layer>.4)).sum()))
        return out,np.uint8(mask)*255,info


def persist(job,proof,notes,colour,mask):
    dest=child(job,'pigment-'+fingerprint(proof)[:22])
    if not dest.exists():
        temp=child(job,'.partial-'+uuid4().hex)
        temp.mkdir()
        images={k:paper.save(temp,dest,k+'.png',v) for k,v in dict(result=colour,mask=mask).items()}
        write(temp/'ready.json',dict(proof=proof,notes=notes,images=images))
        ensure(not dest.exists(),'Параллельная запись палитры.')
        temp.rename(dest)
    stored=read(dest/'ready.json')
    ensure(stored['proof']==proof and stored['notes']==notes,'Изменились условия переноса цвета.')
    for key,array in [('result',colour),('mask',mask)]:
        path=checked(stored['images'][key],dest)
        ensure(np.array_equal(array,pixels(path,'RGB' if key=='result' else 'L')),
               'Ошибка сверки сохранённого цвета.')
    return stored['images']['result'],entry(dest/'ready.json')


def refine(flow,ready,pages):
    flow.pigment_notes={}
    job=flow.job
    bank=flow.print_palette
    scans=Scans(local(job,Path('fields')))
    plan=read(scans.home/'plan.json')
    ensure(plan['model']==bank.card['head'] and plan['features']==digest(ROOT/'tools/moss_cloth_encode.py'),
           'Другая версия признаков исходника.')
    result=pages.copy()
    for i,source in pages.items():
        if flow.poll():
            raise Pause()
        rec=ready[i]
        row=scans.rows[i]
        ensure(row==flow.rows[i]['scan'] and row['book']==flow.book and rec['index']==i and
               rec['source']['sha256']==row['sha256'] and row['sha256'] not in bank.card['train'],
               'Другая страница или цветной учебный оригинал.')
        gray=pixels(checked(rec['scan'],job),'L')
        ensure(np.array_equal(gray,scans.image(i)),'Изменён скан.')
        if gray.size>4200000:
            continue
        rgb=pixels(checked(source,job),'RGB')
        raw=pixels(checked(rec['raw'],job),'RGB')
        guards,_,paper_ref=paper.assess(job,rec['scan'],gray,paper.recipe(),flow.poll)
        tokens,scores=scans.field(i)
        field,attention,details=bank.evaluate(gray,tokens,scores)
        proof=dict(version=bank.config,index=i,scan=rec['scan'],source=source,raw=rec['raw'],
                   field=entry(scans.home/f'{i:04d}.json'),paper=paper_ref,details=details)
        out,mask,stats=bank.apply(gray,rgb,raw,scores,guards>0,field,attention)
        result[i],receipt=persist(job,proof,stats,out,mask)
        flow.pigment_notes[i]=dict(source=source,receipt=receipt,pixels=stats['pixels'])
    return result
