"""Separate, local diagnostic album. Never enroll a repair as evidence for another page."""
import argparse
from pathlib import Path
import sys
import os
from urllib.parse import quote
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image,ImageDraw
from mip import ink_review as ir,ink_detail as trial,ink_parts,ink_protect,ink_locator,ink_history
from mip import cloth_exposure,cloth_colour,cloth_piece_blend,cloth_raster,moss_light,press_light
from mip.cloth_book import child,ensure
from mip.runtime import digest,local
from moss_author_set import entry,checked,read,write
from moss_author_scores import pixels
from moss_continuity_publish import pack
from moss_region_cache import Locations,Observations
from moss_wardrobe_index import Scans
import moss_book_paper as paper


class Check:
    """No torch or generative model is loaded. Each input is a verified grey scan."""
    def __init__(self,stop=lambda:False):
        import object_mask as om
        import moss_region_cache as store
        cache=Path('moss-regions-v1')
        self.box=Locations(cache,stop)
        self.mask=Observations(cache,stop)
        self.guard=Observations(cache,stop)
        self.bounds=None
        self.stop=stop
        self.proof=dict(worker=digest(Path(__file__)),locator=self.box.recipe,segmenter=self.mask.recipe,
                        weights=[ink_parts.WEIGHTS['medium'][2],ink_locator.WEIGHT[2],ink_protect.WEIGHT[2]],
                        code=[digest(Path(m.__file__)) for m in (ir,trial,ink_history,ink_protect,om,store,cloth_exposure,
                              cloth_colour,cloth_piece_blend,cloth_raster,moss_light,press_light)])

    def detect(self,gray):
        receipts=[]
        def collect(result):
            objects,receipt=result
            receipts.append(receipt)
            return objects
        def segment(g,side):
            return collect(self.mask.observe(g,'medium',side))
        def locate(g,side):
            return collect(self.box.observe(g,side))
        def protect(g,side):
            return collect(self.guard.observe(g,'protect',side))
        return ir.review(gray,locate,segment,protect),receipts

    def run(self,gray,rgb,block,*,index=None,context=None):
        def contour(i,s,p):
            if self.bounds is None:
                self.bounds=trial.Boundaries(ROOT,self.stop)
            if i not in outlines:
                outlines[i]=self.bounds(gray,s,p)
            return outlines[i]
        outlines={}
        items,receipts=self.detect(gray)
        if context:
            items=ink_history.annotate(index,items,context)
        out,mask,notes=trial.trial(gray,rgb,block,items,contour)
        notes.update(model=self.bounds.model.version() if outlines else None,evidence=receipts)
        return out,mask,notes


def overlay(gray,notes,changed):
    image=Image.fromarray(gray).convert('RGB')
    draw=ImageDraw.Draw(image)
    for row in notes['regions']:
        x,y,r,b=row['box']
        colour={'protected':'#93abca','candidate':'#18bcaa','conflict':'#ef8759',
                'context-veto':'#bb93ff'}.get(row['status'],'#ebbd51')
        draw.rectangle((x,y,r-1,b-1),outline=colour,width=3)
    img=np.array(image)
    img[changed>0]=[255,65,136]
    return img


def panel(dest,title,path,size,caption):
    path=local(ROOT,Path(path))
    name=Path(os.path.relpath(path,dest)).as_posix()
    return dict(name=title,path=quote(name),size=list(size),caption=caption)


def save(path,image):
    with path.open('xb') as f:
        Image.fromarray(image).save(f,format='PNG')
    return digest(path)


def neighbours(meta,checker):
    """Only unedited, distinct drawings from the selected album are eligible."""
    known=set()
    views=[]
    fields=[]
    for row in meta['pages']:
        if row.get('preserve') or row['source']['sha256'] in known:
            continue
        job=checked(row['raw'],ROOT/'Logs').parent.parent.parent
        scans=Scans(job/'fields')
        i=row['origin']
        ensure(type(i)is int and 0<=i<len(scans.rows) and scans.rows[i]['book']==meta['book']
               and scans.rows[i]['sha256']==row['source']['sha256'],'Другой индекс книги.')
        gray=scans.image(i)
        ensure(gray.size<=4200000 and np.array_equal(gray,pixels(checked(row['scan'],job),'L')),
               'Индекс контекста не соответствует этому скану.')
        items,_=checker.detect(gray)
        known.add(row['source']['sha256'])
        if items:
            views.extend(ink_history.observe(scans.rows[i],i,items,scans.field(i)[0]))
            fields.append(dict(index=i,plan=scans.signature,record=entry(scans.home/f'{i:04d}.json')))
    checker.proof['context']=fields
    return ink_history.compare(views)


def inspect(album,name):
    source=child(ROOT/'Result',album)
    manifest=child(source,'receipt.json')
    data=read(manifest)
    meta=data['meta']
    ensure(meta.get('paused') is False and meta.get('pages') and len(meta['pages'])==len(data['files']),
           'Нужен законченный альбом MOSS Автор.')
    dest=child(ROOT/'Result',name)
    ensure(not dest.exists(),'Выберите новое имя альбома проверки.')
    temp=child(ROOT/'Result','.partial-'+uuid4().hex)
    temp.mkdir()
    checker=Check()
    decisions=neighbours(meta,checker)
    rows=[]
    proofs=[]
    for row,declared in zip(meta['pages'],data['files']):
        if row.get('preserve'):
            continue
        i=row['index']
        ensure(type(i)is int and i>=0,'Неверный номер страницы.')
        raw=checked(row['raw'],ROOT/'Logs')
        job=raw.parent.parent.parent
        target=checked(row['result'],job)
        scan=checked(row['scan'],job)
        original=checked(row['source'],child(ROOT/'input',meta['book']))
        page=child(child(source,'Готовые'),declared['file'])
        ensure(digest(page)==declared['sha256']==row['result']['sha256']
               and row['size']==declared['size'],'Экспорт уже изменён. Сохраните правки отдельно.')
        g=pixels(scan,'L')
        with Image.open(original) as src:
            ensure(np.array_equal(np.array(src.convert('RGB').convert('L')),g)
                   and list(src.size)==row['size'],'Нарушена связь страницы со сканом.')
        before=pixels(target,'RGB')
        veto,_,receipt=paper.assess(job,row['scan'],g,paper.recipe(),checker.stop)
        ensure(before.shape==g.shape+(3,) and g.size<=4200000,'Размер выходит за пределы эксперимента.')
        out,mask,note=checker.run(g,before,veto>0,index=row['origin'],context=decisions)
        filename=str(i)+'-audit.png'
        marked=save(temp/filename,overlay(g,note,mask))
        colour=page
        if note['pixels']:
            colour=dest/(str(i)+'-trial.png')
            result=save(temp/colour.name,out)
        else:
            result=declared['sha256']
        n=len(note['regions'])
        proof=dict(index=i,paper=receipt,detail=note,trial=result,overlay=marked)
        proofs.append(proof)
        variants=dict(scan=panel(dest,'Оригинал',scan,row['size'],'Вход детекторов'),
                      prior=panel(dest,'До проверки',page,row['size'],'Завершённый альбом'),
                      map=panel(dest,'Диагностика',dest/filename,row['size'],'Розовым отмечены реально изменённые пиксели'),
                      final=panel(dest,'Проба',colour,row['size'],'Изменено пикселей — '+str(note['pixels'])))
        hint=('Голубая рамка — закрыто, оранжевая — конфликт, жёлтая — мало данных, бирюзовая — согласие масок. '
              'Сиреневая — другие страницы противоречат метке. Цвет самой рамки не задаёт палитру.')
        rows.append(dict(name=str(row['name']),book=meta['book'],kind='Найдено областей — '+str(n),
                         variants=variants,note=hint))
        print(row['name'],'· областей',n,'· пикселей изменено',note['pixels'],flush=True)
    ensure(bool(rows),'В альбоме отсутствуют монохромные оригиналы.')
    with (temp/'Сравнить.html').open('x',encoding='utf-8') as f:
        f.write(pack([dict(name='Проверка участков',left='prior',pages=rows)]))
    write(temp/'review.json',dict(proof=checker.proof,source=entry(manifest),pages=proofs))
    ensure(not dest.exists(),'Альбом уже существует.')
    temp.rename(dest)
    return dest/'Сравнить.html'


if __name__=='__main__':
    cli=argparse.ArgumentParser(description='Отдельная проверка готового альбома MOSS Автор на локальном ПК.')
    cli.add_argument('--album',required=True,help='Имя существующей папки в Result')
    cli.add_argument('--out',required=True,help='Новое имя для отчёта в Result')
    args=cli.parse_args()
    print(inspect(args.album,args.out))
