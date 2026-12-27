"""Local chapter pass. No generative model is invoked by this tool."""
import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from colour_trial import read,save,checked,check,entry
from fusion_trial import inputs,validated,png
from score_colour_trial import rgb
from mip.runtime import digest,local,fingerprint
from mip import fusion_light as first, fusion_materials as mat, fusion_montage as montage
from mip import fusion_hair as hair, fusion_people as cast, moss_direct as direct, moss_light as ml


def signature():
    return dict(versions={Path(path).name:digest(Path(path)) for path in
        (__file__,first.__file__,mat.__file__,cast.__file__,montage.__file__,hair.__file__,direct.__file__)},
        numpy=np.__version__,opencv=cv2.__version__)


def source(evidence,fmt,number):
    layer=local(evidence,Path(str(number))/'layers.json')
    old=local(fmt,Path(str(number))/'run.json')
    data=validated(read(layer))
    prior=read(old)
    if 'source' in data:
        checked(data['source'])
    check(data['name']==prior['name'] and str(data['folder'])==str(number))
    check(prior['stamp']==dict(code=digest(Path(first.__file__)),layers=digest(layer)),
          'The baseline was built from different layers or code')
    check(data['direct_code']==digest(Path(direct.__file__)))
    for key in ('mask','final'):
        checked(prior[key])
    return dict(layers=entry(layer),baseline=entry(old)),data,prior


def images(data,prior):
    gray,moss,raw,_,_,lock,panels=inputs(data)
    flux,alignment=direct.align(gray,raw)
    base=rgb(prior['final'])
    fg=rgb(prior['mask'])[:,:,0].astype('f')/255
    check(base.shape==(*gray.shape,3) and fg.shape==gray.shape)
    check(np.array_equal(base[lock],cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)[lock]))
    return gray,moss,flux,fg,lock,panels,base,alignment


def observe(pack,data,prior,folder,cache,previous=None):
    out=folder/'observation.json'
    if out.exists():
        info=read(out)
        check(info['pack']==pack)
        checked(info['maps'])
        return info
    start=time.perf_counter()
    g,m,f,fg,lock,panels,base,registration=images(data,prior)
    if previous:
        proof=read(previous.parent/'selection-proof.json')
        versions=proof['code']['versions']
        old=read(previous/'observation.json')
        check(old['pack']==pack and old['meta']['version']==cast.VERSION)
        for mod in (cast,montage):
            path=Path(mod.__file__)
            check(digest(path)==versions[path.name],'Detector changed, a new observation is required')
        with np.load(checked(old['maps']),allow_pickle=False) as packfile:
            fields,features=packfile['fields'],packfile['features']
            if 'raw_seg' in packfile:
                raw_seg=packfile['raw_seg']
            else:
                check('local_crops' not in old)
                raw_seg=packfile['seg']
        meta=old['meta']
        check(raw_seg.shape==(2,*g.shape) and len(features)==len(meta['heads']))
    else:
        meta,fields,features=cast.detect(ROOT,g,panels,cache)
        if meta['heads']:
            raw_seg,weights=montage.parse(ROOT,g,m,cache)
            meta['weights'].update(weights)
        else:
            raw_seg=np.zeros((2,*g.shape),np.uint8)
    ids,rows=mat.figures(g,m,f,fg,lock,fields,meta['heads'])
    if meta['heads'] and 'parse' not in cache:
        from semantic import session
        check(meta['weights']['skin.onnx']==dict(cast.verify(ROOT,cache,('skin.onnx',)))['skin.onnx'])
        cache['parse']=session('skin')
    parsed,crops=hair.local_parse(g,m,meta['heads'],raw_seg,cache.get('parse'))
    parsed=hair.resolve_cloth(g,meta['heads'],parsed,ids)
    labels,hair_evidence=hair.observe(g,meta['heads'],parsed,fg,lock,base,f,ids,rows)
    folder.mkdir(parents=True,exist_ok=False)
    maps=folder/'observed.npz'
    with maps.open('xb') as stream:
        np.savez_compressed(stream,fields=fields,features=features,ids=ids,labels=labels,seg=parsed,raw_seg=raw_seg)
    info=dict(pack=pack,meta=meta,rows=rows,local_crops=crops,hair=hair_evidence,maps=entry(maps),registration=registration,
              observation_seconds=round(time.perf_counter()-start,3))
    save(out,info)
    return info


def vector(record):
    with np.load(checked(record['maps']),allow_pickle=False) as pack:
        return record['meta'],pack['features']


def changed_report(before,after,gray,mask,lock,extras):
    frozen=(mask<=.54)
    for k,_,_ in extras:
        frozen[k]=False
    ok=frozen|lock|(gray<=52)
    check(np.array_equal(before[ok],after[ok]),'Protected region was modified')
    zones={}
    for name,part in [('background',frozen),('foreground',(mask>=.91)&~lock&(gray>=65))]:
        if not part.any():
            continue
        def stats(image):
            pixels=image[part]
            return dict(range=round(float(np.ptp(pixels,axis=1).mean()),3),
                        brightness=round(float(ml.luma(image)[part].mean()),3))
        zones[name]=dict(before=stats(before),after=stats(after),pixels=int(part.sum()),
                         changed=int(np.any(before[part]!=after[part],axis=1).sum()))
    return zones


def process(record,data,prior,index,book,links,pairs,strands):
    g,m,f,fg,lock,panels,base,_=images(data,prior)
    with np.load(checked(record['maps']),allow_pickle=False) as pack:
        fields,ids,labels,parsed=pack['fields'],pack['ids'],pack['labels'],pack['seg']
    check(ids.shape==g.shape)
    heads=record['meta']['heads']
    rows=book[index]
    palettes={i:mat.references(book,index,i,links[index],links) for i in links[index]}
    plan=mat.resolve(rows,palettes)
    insets=montage.overlays(pairs,g,base,f,fg,lock,fields,parsed)
    guard,_=hair.protect(g,heads,parsed)
    cloth=mat.weave(g,m,f,base,fg,lock,fields,palettes,heads)
    relief=mat.relief(g,m,base,f,fg,lock)
    def additional(delta,light,marks):
        if cloth:
            cloth(delta,light,marks)
        mat.joined_fabric(g,m,base,f,fg,parsed,lock,fields,palettes,delta,light,marks)
        hair.transfer(base,f,g,parsed,labels,guard,strands,delta,light,marks)
        if insets:
            montage.transfer(g,base,insets,delta,light,marks)
    image,marks,report=mat.apply(g,base,f,fg,lock,panels,ids,rows,palettes,plan,additional,relief)
    report.update(links=links[index],palettes=palettes,
                  decisions=[r[-1] for r in insets+relief]+strands,protected=int(lock.sum()))
    inherited=set(prior['report']['direct_review'])
    new=set(report['review'])-inherited
    if new:
        # If added light fails a print check, retain the previous luminance.
        # This is local CPU composition and never invokes the old generator.
        y=ml.luma(base)
        same=mat.exact(ml.gamut_map(y,image.astype('f')-ml.luma(image)[...,None]),y)
        same[marks==0]=base[marks==0]
        audit=direct.audit(g,cv2.cvtColor(g,cv2.COLOR_GRAY2RGB),same,lock,panels)
        check(all(p['edges']==p['retained'] for p in audit))
        if set(p['panel'] for p in audit if not p['passed'])<=inherited:
            image=same
            marks[np.all(image==base,axis=2)]=0
            report.update(checks=audit,review=[p['panel'] for p in audit if not p['passed']],
                          previous_light=True,adjusted_light=0,changed=int((marks!=0).sum()))
        else:
            raise ValueError('This material proposal fails the original checks')
    report['areas']=changed_report(base,image,g,fg,lock,relief)
    check(np.array_equal(marks!=0,np.any(image!=base,axis=2)))
    check(not np.any(lock & (marks!=0)))
    return image,marks,report


def run(evidence,baseline,folder,numbers,stop=lambda:False,previous=None):
    cv2.setNumThreads(5)
    check(numbers and all(i>=1 for i in numbers) and sorted(set(numbers))==list(numbers))
    packs=[source(evidence,baseline,i) for i in numbers]
    names=[data['name'].casefold() for _,data,_ in packs]
    check(len(set(names))==len(names))
    # Refuse to carry colour across books or seed a chapter with duplicate scans.
    origins={checked(d['source']).parent for _,d,_ in packs if 'source' in d}
    check(len(origins)<=1 and len({d['scan']['sha256'] for _,d,_ in packs})==len(packs))
    stamp=dict(code=signature(),inputs=[p[0] for p in packs],numbers=list(numbers))
    ledger=folder/'selection-proof.json'
    if ledger.exists():
        check(stamp==read(ledger),'Chapter context changed. Use a new folder.')
    else:
        folder.mkdir(parents=True,exist_ok=False)
        save(ledger,stamp)
    cache={}
    observed=[]
    for number,args in zip(numbers,packs,strict=True):
        if stop():
            raise InterruptedError('Analysis stopped')
        path=local(folder,Path(str(number)))
        item=observe(*args,path,cache,local(previous,Path(str(number))) if previous else None)
        observed.append(item)
        print('observed',args[1]['name'],len(item['meta']['heads']),len(item['rows']),flush=True)
    links,dists,heads=cast.chapter([vector(item) for item in observed])
    book=[item['rows'] for item in observed]
    context=fingerprint([digest(folder/str(i)/'observation.json') for i in numbers])
    results=[]
    for index,(number,record,(_,data,prior)) in enumerate(zip(numbers,observed,packs,strict=True)):
        if stop():
            raise InterruptedError('Assembly stopped')
        path=folder/str(number)
        out=path/'material.json'
        proof=dict(chapter=digest(ledger),context=context)
        if out.exists():
            run=read(out)
            check(run['proof']==proof)
            checked(run['final'])
            checked(run['mask'])
        else:
            start=time.perf_counter()
            pairs=montage.candidates(index,heads,dists)
            strands=hair.plan(index,[z['hair'] for z in observed],heads,dists)
            image,mask,report=process(record,data,prior,index,book,links,pairs,strands)
            run=dict(name=data['name'],proof=proof,report=report,seconds=round(time.perf_counter()-start,3),
                     final=png(path/'material.png',image),mask=png(path/'changes.png',mask))
            save(out,run)
        results.append(run)
        print('ready',run['name'],run['report']['changed'],run['report']['review'],flush=True)
    return results


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('layers',type=Path)
    cli.add_argument('baseline',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--count',type=int,required=True)
    cli.add_argument('--detectors',type=Path,help='Reuse verified observations from a previous material trial')
    args=cli.parse_args()
    check(1<=args.count<=100)
    run(*(local(ROOT/'Logs',name) for name in (args.layers,args.baseline,args.output)),
        range(1,args.count+1),previous=local(ROOT/'Logs',args.detectors) if args.detectors else None)
