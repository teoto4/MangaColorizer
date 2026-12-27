"""Reproducible local hybrid trials. This command never starts a generator."""
import argparse
from pathlib import Path
import sys
import time
import json

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from colour_trial import read,save,checked,check,entry
from colour_results import verify_selection
from score_colour_trial import rgb
from acquire_fusion import receipt
from mip.runtime import digest,local
from mip import color_panels, moss_direct, moss_light as ml, fusion_light as fusion
import layout


def png(path, pixels):
    with path.open('xb') as f:
        Image.fromarray(pixels).save(f,format='PNG')
    return entry(path)


def validated(record):
    for k in ('scan','flux','raw','print','maps'):
        checked(record[k])
    return record


def archive(scores, control):
    archived = read(scores)
    check(archived['compositor']==digest(Path(moss_direct.__file__)))
    choices = [None]*len(archived['rows'])
    if control:
        proof = read(control)
        check(proof['scores']==digest(scores))
        choices = proof['rows']
    for i,(r,d) in enumerate(zip(archived['rows'],choices,strict=True),1):
        variant = r['variants']
        key = 'native' if 'native' in variant else 'moss'
        donor = variant[key]
        original = donor['final']
        if d and 'file' in d:
            verify_selection(r,d)
            original = d['file']
            key = 'controlled'
        yield dict(name=r['name'],folder=str(i),whole=r['whole'],scan=r['scan'],
                   flux=variant['flux']['raw'],raw=donor['raw'],panels=r['panels'],
                   origin=key,**{'print':original})


def sequence(folder):
    for row in read(folder/'selection.json'):
        checked(row['source'])
        scan = checked(row['scan'])
        sub = local(folder,Path(row['folder']))
        check(scan==sub/'scan.png')
        yield dict(row,whole=True,origin='native',flux=receipt(row,sub/'flux','flux'),
                   raw=receipt(row,sub/'native','native'))


def layers(dest, item, cache):
    record = dest/'layers.json'
    if record.is_file():
        old = validated(read(record))
        check(all(old[k]==v for k,v in item.items()),'Input changed since preparation')
        return old
    dest.mkdir(parents=True,exist_ok=False)
    gray = rgb(item['scan'])[:,:,0].copy()
    flux, moss = rgb(item['flux']),rgb(item['raw'])
    if 'detector' not in cache:
        cache['detector'] = layout.new_session()
    boxes = layout.layout(gray,session=cache['detector'])
    if 'panels' in item:
        panels = [dict(id=str(n),rect=box) for n,box in enumerate(item['panels'])]
    else:
        job = dict(boxes=boxes,source_hash=item['source']['sha256'])
        panels = color_panels.plan(gray,job,session=cache['detector'])
    lock,_ = moss_direct.paper(gray,boxes,ROOT,lambda:False)
    result = dict(item,panels=[p['rect'] for p in panels])
    if 'print' not in item:
        # A first print for the new scan. Stored finals are never regenerated.
        image,checks = moss_direct.render(gray,moss,lock,panels)
        result['print'] = png(dest/'moss.png',image)
        result['direct'] = checks
    printed = rgb(result['print'])
    check(printed.shape[:2]==gray.shape)
    mattes,body,meta = fusion.evidence(ROOT,gray,[flux,moss],cache,lambda:False)
    path = dest/'evidence.npz'
    with path.open('xb') as f:
        np.savez_compressed(f,fg=np.rint(mattes*255).astype('uint8'),body=np.rint(body*255).astype('uint8'),
                            lock=lock,texts=np.array(boxes[1],dtype=np.int32).reshape(-1,4))
    result.update(maps=entry(path),evidence=meta,direct_code=digest(Path(moss_direct.__file__)))
    save(record,result)
    return validated(result)


def prepare(folder,items,index=None):
    state = {}
    for i,item in enumerate(items,1):
        if index and index!=i:
            continue
        path = local(folder,Path(item['folder']))
        record = layers(path,item,state)
        print(item['name'],'verified',record['origin'],record['evidence']['instances'],
              'luma rollback:',record.get('direct',{}).get('recovery',{}).get('rollback'),flush=True)
        if index:
            return
    check(not index,'No such page in selection')


def inputs(data):
    gray = rgb(data['scan'])[:,:,0].copy()
    with np.load(checked(data['maps']),allow_pickle=False) as pack:
        mattes = pack['fg'].astype('f')/255
        body = pack['body'].astype('f')/255
        mask = fusion.protect_chapters(gray,pack['lock'],pack['texts'].tolist())
    panels = [dict(id=str(i),rect=box) for i,box in enumerate(data['panels'])]
    return gray,rgb(data['print']),rgb(data['flux']),mattes,body,mask,panels


def render(folder,dest,number):
    cv2.setNumThreads(5)
    results = []
    code = digest(Path(fusion.__file__))
    for child in sorted(folder.glob('*/layers.json'),key=lambda f:int(f.parent.name)):
        data = validated(read(child))
        if number and int(data['folder'])!=number:
            continue
        out = local(dest,Path(data['folder']))
        stamp = dict(code=code,layers=digest(child))
        if (out/'run.json').is_file():
            proof = read(out/'run.json')
            check(proof['stamp']==stamp,'Use a new folder for a new revision')
            checked(proof['final'])
            checked(proof['mask'])
        else:
            args = inputs(data)
            start = time.perf_counter()
            image,prob,report = fusion.render(*args)
            seconds = round(time.perf_counter()-start,3)
            out.mkdir(parents=True,exist_ok=False)
            proof = dict(name=data['name'],stamp=stamp,report=report,seconds=seconds,
                         final=png(out/'final.png',image),mask=png(out/'mask.png',np.rint(255*prob).astype('uint8')))
            save(out/'run.json',proof)
        p = proof['report']['checks']
        print(data['name'],proof['seconds'],p[-1]['candidate_match'],p[-1]['luma_error'],
              [s['panel'] for s in p if not s['passed']],flush=True)
        results.append(proof)
    check(results,'No selected layers')
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path,help='Evidence directory relative to Logs')
    cli.add_argument('action',choices=['sequence','archive','render'])
    cli.add_argument('path',type=Path,help='Source job in Logs, saved scores in Result or new revision in Logs')
    cli.add_argument('--control',type=Path)
    cli.add_argument('--index',type=int)
    args = cli.parse_args()
    cv2.setNumThreads(5)
    folder = local(ROOT/'Logs',args.folder)
    if args.action=='render':
        return render(folder,local(ROOT/'Logs',args.path),args.index)
    if args.action=='archive':
        rows = archive(local(ROOT/'Result',args.path),local(ROOT/'Result',args.control) if args.control else None)
    else:
        rows = sequence(local(ROOT/'Logs',args.path))
    prepare(folder,rows,args.index)


if __name__=='__main__':
    main()
