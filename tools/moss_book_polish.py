"""Two optional, independent passes for verified MOSS pages, before final lettering."""
from pathlib import Path
import sys
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from mip import cloth_book as bk,cloth_pieces as pieces,cloth_piece_blend as blend,cloth_exposure as exposure
from mip import cloth_cast,cloth_colour,cloth_memory,cloth_raster,moss_light,press_light,fusion_people
from mip.runtime import digest,local,fingerprint
from mip.cloth_book import child,ensure
from moss_author_set import entry,checked,read,write
from moss_author_scores import pixels
from moss_wardrobe_index import Owners,Scans
from moss_book_flow import Pause,guided,immutable
import moss_book_paper as paper


def linked_archive(flow):
    """A book-scoped opt-in, separate from the generation cache and the default profile."""
    override=getattr(flow,'wardrobe_archive',None)
    if getattr(flow,'selection_only',False):
        ensure(not override,'Архив не совместим с изолированной выборкой.')
        return None
    if override is not None:
        return local(ROOT/'Logs',override)
    pointer=child(flow.job,'wardrobe-source.json')
    if not pointer.exists():
        return None
    try:
        record=read(pointer)
        ensure(record['book']==flow.book and record['profile']==flow.profile and
               record['inventory']==entry(child(flow.job,'book.json')),'Изменился состав книги.')
        return checked(record['report'],ROOT/'Logs')
    except (OSError,ValueError,TypeError,KeyError):
        print('Ссылка на архив устарела. Использую только проверенные RAW текущего задания.',flush=True)
        return None


def attach(book,report):
    """Register one verified set of old, native RAWs as optional palette evidence."""
    import moss_book_flow as app
    rows=bk.inventory(ROOT/'input',book)
    flow=app.Flow(book,rows)
    with app.lock(flow.job):
        inventory=child(flow.job,'book.json')
        ensure(inventory.is_file() and read(inventory)==dict(version=bk.VERSION,book=book,inputs=rows,
               author=flow.profile,adapter=flow.adapter),'Сначала нужен индекс этой книги.')
        source=local(ROOT/'Logs',report)
        proof=entry(source)
        count=len(archived(flow,{},source))
        ensure(count>=2 and proof==entry(source),'Нужны два проверенных оригинала из этой книги.')
        immutable(child(flow.job,'wardrobe-source.json'),dict(book=book,profile=flow.profile,
                  inventory=entry(inventory),report=proof))
        print('Подтверждена связь с архивом. Найдено RAW в этой книге —',count)


def archived(flow,ready,name):
    """Use a signed old experiment ONLY as another palette observation, never as a finished page."""
    ensure(not getattr(flow,'selection_only',False),'Архив не совместим с изолированной выборкой.')
    report=local(ROOT/'Logs',name)
    rows=read(report)['pages']
    links={}
    valid={v['scan']['sha256']:i for i,v in enumerate(flow.rows) if v['mode']=='native'}
    for item in rows:
        if flow.poll():
            raise Pause()
        if item['book']!=flow.book or item['source'] not in valid:
            continue
        i=valid[item['source']]
        if i in ready:
            continue
        ensure(i not in links,'Разные примеры одного исходника в архиве.')
        scan=flow.rows[i]['scan']
        record=item['versions']['model']
        image=checked(record,ROOT/'Logs')
        run=image.parent.parent
        ensure(image.name=='raw.png' and type(item['index']) is int and item['index']>=0
               and image.parent.name==str(item['index']),'Ожидается исходная раскраска MOSS.')
        raw,meta,gray,guide,native=guided(run.parent,run,item['index'])
        setup=read(run/'setup.json')
        ensure(raw==image and guide['source']==entry(local(ROOT/'input',Path(scan['file'])))
               and guide['source']['sha256']==scan['sha256']==meta['source']
               and native['size']==scan['size'] and native['padded']==list(bk.full_geometry(*scan['size']))
               and setup['proof']['sha256']==flow.adapter and setup['strength']==1.
               and pixels(raw,'RGB').shape==tuple(reversed(scan['size']))+(3,),
               'Не совпадает книга, версия адаптера или исходная геометрия.')
        links[i]=record
    return links


class Wardrobe:
    def __init__(self,flow,ready):
        self.flow=flow
        self.scans=Scans(flow.job/'fields')
        self.owners=Owners(self.scans,flow.job/'people')
        ensure(self.scans.rows==[r['scan'] for r in flow.rows] and
               self.owners.inputs==list(range(len(flow.rows))),'Другой индекс персонажей.')
        seq=[]
        for i in self.owners.inputs:
            if flow.poll():
                raise Pause()
            fields,_,faces=self.owners.load(i)
            seq.append((fields,faces))
        _,d,rows=fusion_people.chapter(seq)
        self.tracks=cloth_cast.anchors(rows,d)
        observations={i:r['raw'] for i,r in ready.items()}
        archive=linked_archive(flow)
        if archive is not None:
            try:
                extra=archived(flow,ready,archive)
            except (OSError,ValueError,KeyError,TypeError):
                if getattr(flow,'wardrobe_archive',None):
                    raise
                print('Архивные RAW не прошли проверку. Использую только текущую книгу.',flush=True)
            else:
                observations.update(extra)
                print('Дополнительные RAW из проверенного архива этой книги —',len(extra),flush=True)
        self.observations=[dict(index=i,raw=observations[i]) for i in sorted(observations)]
        self.bank=[]
        for item in self.observations:
            if flow.poll():
                raise Pause()
            i=item['index']
            if np.prod(self.scans.rows[i]['size'])>4200000:
                continue
            rgb=pixels(checked(item['raw'],ROOT/'Logs'),'RGB')
            self.bank.extend(self.describe(i,self.scans.image(i),rgb)[0])

    def describe(self,i,gray,reference=None):
        tracks={n:t['track']for (j,n),t in self.tracks.items() if j==i}
        return pieces.analyse(self.scans.rows[i],gray,self.owners.load(i)[1],
                              *self.scans.field(i),tracks,reference=reference)

    def transfer(self,i,row,gray,rgb,block):
        state=child(child(self.flow.job,row['fields']),str(i))
        guide=read(state/'guide.json')
        ensure(guide['source']==row['source'] and np.array_equal(self.scans.image(i),gray),
               'Карта материала принадлежит другому скану.')
        tags=pixels(checked(guide['mask'],state),'L')
        group,planes=self.describe(i,gray)
        protected=block|(tags>=2)|pieces.automatic_skin(tags,planes)
        matches=pieces.choose(group,self.bank,planes,rgb,protected)
        return blend.apply(gray,rgb,protected,planes,matches)


def persist(job,proof,notes,colour,wardrobe,light):
    dest=child(job,'polish-'+fingerprint(proof)[:22])
    arrays={'result':colour,'garments':wardrobe,'light':light}
    if not dest.exists():
        temp=child(job,'.partial-'+uuid4().hex)
        temp.mkdir()
        images={k:paper.save(temp,dest,k+'.png',v) for k,v in arrays.items()}
        write(temp/'ready.json',dict(proof=proof,notes=notes,images=images))
        ensure(not dest.exists(),'Параллельная запись исправлений.')
        temp.rename(dest)
    stored=read(dest/'ready.json')
    ensure(stored['proof']==proof and stored['notes']==notes,'Изменились условия обработки.')
    for k,item in arrays.items():
        src=checked(stored['images'][k],dest)
        ensure(np.array_equal(item,pixels(src,'RGB' if k=='result' else 'L')),
               'Ошибка повторной проверки сохранённой обработки.')
    return stored['images']['result'],entry(dest/'ready.json')


def refine(flow,table,ready,pages):
    flow.polish_notes={}
    job=flow.job
    context=local(job,flow.context_root)
    setup=read(context/'setup.json')
    enable_light=flow.scan_light
    shirts=Wardrobe(flow,ready) if flow.garment_memory else None
    version=dict(worker=digest(Path(__file__)),light=enable_light,garments=bool(shirts),
                 code=[digest(Path(m.__file__)) for m in (pieces,blend,exposure,cloth_cast,cloth_colour,
                       cloth_memory,cloth_raster,moss_light,press_light,fusion_people)])
    if shirts:
        version.update(observations=shirts.observations,people=shirts.owners.key,fields=shirts.scans.signature)
    result=pages.copy()
    for i,source in pages.items():
        if flow.poll():
            raise Pause()
        state=context/str(i)/'ready.json'
        record=read(state)
        primary=record['result']
        raster=getattr(flow,'raster_notes',{}).get(i)
        if raster:
            mid=read(checked(raster['receipt'],job))
            ensure(mid['proof']['input']==primary and mid['result']==source,'Другая проверка растра.')
        else:
            ensure(primary==source,'Ожидается проверенный результат согласования.')
        ensure(record['record']==ready[i] and ready[i] in setup['records']
               and ready[i]['source']==table[i]['source'],'Другой результат страницы.')
        gray=pixels(checked(ready[i]['scan'],job),'L')
        rgb=pixels(checked(source,job),'RGB')
        ensure(rgb.shape==gray.shape+(3,),'Размер скана и раскраски различается.')
        if gray.size>4200000:
            continue
        guards,_,paper_ref=paper.assess(job,ready[i]['scan'],gray,paper.recipe(),flow.poll)
        protected=(guards>0)|(gray<14)|(moss_light.luma(rgb)<12)
        proof=dict(version=version,receipt=entry(state),source=source,paper=paper_ref,index=i)
        garment=np.zeros_like(gray)
        light=np.zeros_like(gray)
        notes={}
        out=rgb
        if shirts:
            out,garment,notes['garment']=shirts.transfer(i,table[i],gray,out,protected)
        if enable_light:
            out,light,notes['light']=exposure.apply(gray,out,protected,before=rgb if garment.any() else None)
        if not (garment.any() or light.any()):
            continue
        ensure(not (garment[protected].any() or light[protected].any())
               and np.array_equal((garment>0)|(light>0),np.any(out!=rgb,2)),
               'Нарушена защита печати или граница изменений.')
        result[i],receipt=persist(job,proof,notes,out,garment,light)
        flow.polish_notes[i]=dict(source=source,receipt=receipt,garment=int((garment>0).sum()),
                                  light=int((light>0).sum()))
    return result


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description='Связать готовую книгу с проверенным архивом RAW без генерации.')
    cli.add_argument('--book',required=True,help='Имя папки в input')
    cli.add_argument('--link-archive',required=True,type=Path,help='Путь от Logs до отчёта с RAW')
    args=cli.parse_args()
    attach(args.book,args.link_archive)
