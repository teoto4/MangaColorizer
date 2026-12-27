"""Evaluate the same fixed Direct compositor on each local donor. Do not retrain or resample."""
import argparse
from pathlib import Path
import sys
import time
import json

import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from colour_trial import checked, check, entry, read, save
from mip.runtime import local, digest
from mip import color_compare, color_panels, moss_direct, moss_light
import registration
import layout

LABELS={
    'moss':'MOSS · MangaColorist v1',
    'native':'MOSS · Native 1:1',
    'v5':'MOSS · Colorize v5',
    'panelpainter':'Qwen · PanelPainter v3',
    'painted':'Sana · Painted v2',
    'flux':'FLUX.2 klein 4B',
    'sana':'Sana · INT8',
    'unet':'ColorUNet 61M',
    'light':'Manga Light v6',
    'compact':'Manga Colorization v2 · INT8',
}


def rgb(item):
    with Image.open(checked(item)) as image:
        return np.array(image.convert('RGB'))


def data(gray,pixels,mask,sites):
    """Report registration, line survival, colour spread and shift in selected source regions."""
    sample=cv2.resize(pixels,gray.shape[::-1],interpolation=cv2.INTER_CUBIC)
    original=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
    total,kept=moss_light.line_check(gray,original,sample)
    gap=np.ptp(sample,axis=2)
    eligible=~mask & (gray>32) & (gray<248)
    local_samples={}
    for name,(x,y,r) in sites.items():
        check(0<=x-r<x+r<=gray.shape[1] and 0<=y-r<y+r<=gray.shape[0])
        box=sample[y-r:y+r,x-r:x+r]
        local_samples[name]=np.rint(np.median(box.reshape(-1,3),axis=0)).astype(int).tolist()
    return dict(match=registration.match_score(gray,sample),strong=total,retained=kept,
                median_chroma=float(np.median(gap[eligible])) if eligible.any() else None,
                coloured=float(np.mean(gap[eligible]>=18)) if eligible.any() else None,
                sites=local_samples)


def evaluate(folder,row,points,native,stored):
    sub=local(folder,Path(row['folder']))
    with Image.open(checked(row['scan'])) as source:
        gray=np.array(source.convert('L'))
    boxes=layout.layout(gray)
    if row['whole']:
        panels=color_panels.plan(gray,dict(boxes=boxes,source_hash=row['scan']['sha256']))
    else:
        panels=[dict(id=str(n),rect=box) for n,box in enumerate(boxes[0])]
    lock,_=moss_direct.paper(gray,boxes,ROOT,lambda:False)
    result=dict(name=row['name'],scan=row['scan'],whole=row['whole'],panels=[p['rect'] for p in panels],
                variants={},rect=row['rect'])
    for key in LABELS:
        reuse=None
        if key=='native':
            if not native or read(native/'native.json')['source']!=row['scan']['sha256']:
                continue
            info=read(native/'native.json')
            item=entry(native/'raw.png',source='new',seconds=info['receipt']['elapsed'])
            check(item['sha256']==info['sha256'] and info['size']==list(gray.shape[::-1]))
            if (native/'direct.json').exists():
                info2=read(native/'direct.json')
                reuse=entry(native/'direct.png',source='new')
                check(info2['code']==digest(Path(moss_direct.__file__)) and info2['raw']==info['sha256']
                      and info2['direct']==reuse['sha256'])
        else:
            if key=='moss':
                reuse=row['methods']['direct']
            if key in row['methods']:
                item=row['methods'][key]
            else:
                item=read(sub/key/'run.json')
                check(item['scan']==row['scan']['sha256'])
        donor=rgb(item)
        record=dict(raw=item,metrics=data(gray,donor,lock,points))
        if reuse:
            record['final']=reuse
        else:
            path=stored/row['folder']/key
            path.mkdir(exist_ok=True,parents=True)
            out=path/'direct.png'
            proof=path/'verified.json'
            inputs=dict(raw=item['sha256'],scan=row['scan']['sha256'],code=digest(Path(moss_direct.__file__)),
                        edges=digest(Path(moss_direct.press_edges.__file__)))
            if proof.exists():
                report=read(proof)
                check(report['inputs']==inputs)
            else:
                t=time.perf_counter()
                try:
                    candidate,log=moss_direct.render(gray,donor,lock,panels)
                except ValueError as e:
                    report=dict(inputs=inputs,rejected=str(e))
                else:
                    with out.open('xb') as f:
                        Image.fromarray(candidate).save(f,format='PNG')
                    report=dict(inputs=inputs,final=entry(out,source='new'),checks=log,
                                seconds=round(time.perf_counter()-t,3))
                save(proof,report)
            if 'final' in report:
                record['final']=report['final']
            else:
                record['rejected']=report['rejected']
        if 'final' in record:
            final=rgb(record['final'])
            check(final.shape[:2]==gray.shape)
            record['after']=data(gray,final,lock,points)
            check(record['after']['strong']==record['after']['retained'])
        result['variants'][key]=record
        print(row['name'],key,record['metrics']['match'],record.get('after',{}).get('match','rejected'),flush=True)
    return result


def export(destination,report):
    gallery=color_compare.Gallery(ROOT)
    for row in report['rows']:
        variants={'scan':gallery.image(ROOT,checked(row['scan']),row['scan']['sha256'])}
        labels={'scan':'Исходник'}
        notes=[]
        for key,info in row['variants'].items():
            for kind in ('raw','final'):
                if kind not in info:
                    notes.append(LABELS[key]+' · результат Direct отклонён. '+info['rejected'])
                    continue
                tag=('result' if key=='moss' and kind=='final' else
                     'beforepress' if key=='native' and kind=='final' else key+'_'+kind)
                art=info[kind]
                variants[tag]=gallery.image(ROOT,checked(art),art['sha256'])
                labels[tag]=LABELS[key]+(' · вывод модели' if kind=='raw' else ' · Direct')
        if not row['whole']:
            notes.append('Фрагмент. Старые слои взяты со страницы, новые модели видели только показанный участок.')
        title=row['name']+('' if row['whole'] else ' · фрагмент')
        gallery.pages.append(dict(title=title,section='Проверка цвета',variants=variants,mode='MOSS Direct',
            warning=False,compact=False,notes=notes,changes=[],panels=row['panels'],labels=labels,
            stats=dict(panels=len(row['panels']))))
    page=destination/'Сравнить.html'
    html=gallery.render(destination=page,heading='Раскраска манги · сравнение моделей',
        about=['Слева и справа можно выбрать вывод модели или тот же цвет на линиях скана после Direct.',
               'На странице с Native доступно дополнительное сравнение 1:1. Увеличьте фрагмент для проверки штрихов.',
               'Все материалы открываются с этого компьютера. Для просмотра нужны исходники, Logs и Result.'])
    with page.open('xb') as file:
        file.write(html)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--native',type=Path)
    cli.add_argument('--index',default='index.json',type=Path)
    args=cli.parse_args()
    cv2.setNumThreads(5)
    folder=local(ROOT/'Logs',args.folder)
    destination=local(ROOT/'Result',args.output)
    native=local(folder,args.native) if args.native else None
    rows=read(local(folder,args.index))
    points=read(folder/'sites.json') if (folder/'sites.json').exists() else [{} for _ in rows]
    check(len(points)==len(rows))
    results=[evaluate(folder,row,sites,native,folder/'composite') for row,sites in zip(rows,points)]
    report=dict(rows=results,labels=LABELS,opencv=cv2.__version__,numpy=np.__version__,
                compositor=digest(Path(moss_direct.__file__)),bench=digest(Path(__file__)))
    destination.mkdir(parents=True,exist_ok=False)
    save(destination/'scores.json',report)
    export(destination,report)


if __name__=='__main__':
    main()
