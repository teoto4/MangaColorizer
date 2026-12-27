"""Publish a verified, self-contained before/after locally. No GPU or network."""
import argparse
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from colour_trial import check,read,save,checked,entry
from fusion_chapter import signature
from publish_fusion import copied
from score_colour_trial import rgb
from mip import color_compare,moss_direct as direct,fusion_materials as mat
from mip.runtime import digest,local,fingerprint

LEGEND=np.uint8([[0,0,0],[244,159,102],[51,166,247],[255,216,62],[174,110,255],[53,215,179],[174,110,255]])


def changes(mask,old,new):
    weight=np.max(np.abs(old.astype('f')-new),axis=2)
    radius=max(35,min(mask.shape)//11)
    peaks=cv2.blur(weight,(radius,radius))
    areas=[]
    for category in (3,4,6,5,2,1):
        field=peaks*(mask==category)
        if field.max()<2:
            continue
        y,x=map(int,np.unravel_index(field.argmax(),field.shape))
        box=[max(0,x-radius),max(0,y-radius),min(mask.shape[1],x+radius),min(mask.shape[0],y+radius)]
        l,t,r,b=box
        areas.append(dict(rect=box,center=[x,y],pixels=int(np.count_nonzero(mask[t:b,l:r]))))
    return [dict(start='beforepress',end='result',areas=areas)] if areas else []


def verify(folder):
    ledger=folder/'selection-proof.json'
    selection=read(ledger)
    check(selection['code']==signature(),'Version changed since chapter analysis')
    ctx=fingerprint([digest(folder/str(i)/'observation.json') for i in selection['numbers']])
    for n,packet in zip(selection['numbers'],selection['inputs'],strict=True):
        job=folder/str(n)
        data=read(checked(packet['layers']))
        prior=read(checked(packet['baseline']))
        observed=read(job/'observation.json')
        record=read(job/'material.json')
        check(observed['pack']==packet and record['name']==data['name']==prior['name'])
        check(record['proof']==dict(chapter=digest(ledger),context=ctx))
        if 'source' in data:
            checked(data['source'])
        gray=rgb(data['scan'])[:,:,0]
        old=rgb(prior['final'])
        new=rgb(record['final'])
        with Image.open(checked(record['mask'])) as im:
            mask=np.asarray(im)
        check(mask.shape==gray.shape and int(mask.max())<len(LEGEND))
        check(new.shape==old.shape==(*gray.shape,3))
        check(np.array_equal(np.any(new!=old,2),mask!=0))
        report=record['report']
        check(np.count_nonzero(mask)==report['changed'])
        with np.load(checked(data['maps']),allow_pickle=False) as pack:
            from mip.fusion_light import protect_chapters
            locked=protect_chapters(gray,pack['lock'],pack['texts'].tolist())
        panels=[dict(id=str(i),rect=rect) for i,rect in enumerate(data['panels'])]
        scan=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
        audit=direct.audit(gray,scan,new,locked,panels)
        check(audit==report['checks'] and all(p['edges']==p['retained'] for p in audit))
        check(set(report['review'])<=set(prior['report']['direct_review']))
        check(not np.any(mask[locked|(gray<=52)]))
        check(np.array_equal(scan[locked],new[locked]))
        yield n,data,prior,record,old,new,mask


def publish(folder,target,notes=None):
    check(not target.exists(),'Select a new output directory')
    gallery=color_compare.Gallery(ROOT)
    values=[]
    layers=target/'Слои'
    for i,data,prior,record,old,new,mask in verify(folder):
        name=record['name']
        check(name and Path(name).name==name and name not in ('.','..'))
        report=record['report']
        layers.mkdir(parents=True,exist_ok=True)
        variants,labels,hashes={},{},{}
        def add(key,caption,path):
            sha=digest(path)
            variants[key]=gallery.image(target,path,sha)
            labels[key]=caption
            hashes[key]=sha
        final=local(target,Path(name+('' if data['whole'] else '-crop')+'.png'))
        for key,label,item in [('scan','Оригинал',data['scan']),
             ('raw','FLUX.2 klein · RAW',data['flux']),('moss_raw','MOSS · RAW',data['raw']),
             ('moss','MOSS · сборка',data['print']),('beforepress','Гибрид 1 · до',prior['final']),
             ('result','Гибрид 2 · после',record['final'])]:
            path=checked(item)
            dest=final if key=='result' else layers/f'{i:02}-{key}{path.suffix}'
            copied(item,dest)
            if key in ('raw','moss_raw'):
                with Image.open(dest) as im:
                    label+=f' {im.width}×{im.height}'
            add(key,label,dest)
        preview=layers/f'{i:02}-mask.png'
        dim=cv2.cvtColor(old,cv2.COLOR_RGB2GRAY).astype('f')*.26
        display=LEGEND[mask].astype('f')*.81+dim[...,None]
        with preview.open('xb') as stream:
            Image.fromarray(display.clip(0,255).astype('uint8')).save(stream,format='PNG')
        add('mask','Карта изменений',preview)
        note=[]
        if notes and name in notes:
            note.append(notes[name])
        if report['review']:
            note.append('Уже у первой версии было предупреждение о сильной разнице освещения или градиентов со сканом. Оно сохранилось.')
        if report.get('previous_light'):
            note.append('Из-за расхождения с рисунком оставлена яркость первой версии.')
        if not report['changed']:
            note.append('Убедительных оснований менять цвет не нашлось. Сохранена первая версия.')
        note.append('На карте кожа показана персиковым, восстановленный участок жёлтым, ткань голубым, волосы фиолетовым, мягкий свет бирюзовым. Это гипотезы алгоритма.')
        stats=dict(panels=len(data['panels']),lines=f"{report['checks'][-1]['retained']:,}".replace(',',' '),ink=0)
        gallery.pages.append(dict(title=name,section='Палитра и освещение',variants=variants,mode='FLUX + MOSS 2',
            warning=bool(report['review']),compact=False,notes=note,changes=changes(mask,old,new),
            panels=data['panels'],labels=labels,width=new.shape[1],height=new.shape[0],stats=stats))
        values.append(dict(name=name,size=list(new.shape[1::-1]),sha256=hashes,counts=np.bincount(
            mask.ravel(),minlength=len(LEGEND)).tolist(),report=report))
    check(values)
    save(layers/'metrics.json',dict(version=mat.VERSION,code=signature(),cases=values))
    dest=target/'Сравнить.html'
    content=gallery.render(destination=dest,heading='FLUX + MOSS · палитра и свет',
            about=['Слева предыдущий гибрид, справа новая версия. Пробел меняет стороны местами.',
                   'На вкладке «Где изменился цвет» выберите фрагмент для увеличения.',
                   'В списках доступны оба RAW, исходник, MOSS и карта изменений.',
                   'Для переноса сохраните папку целиком со всеми слоями.'])
    with dest.open('xb') as f:
        f.write(content)
    return len(values)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('chapter',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--notes',type=Path)
    a=cli.parse_args()
    cv2.setNumThreads(5)
    print(publish(local(ROOT/'Logs',a.chapter),local(ROOT/'Result',a.output),
                  read(local(ROOT/'Logs',a.notes)) if a.notes else None))
