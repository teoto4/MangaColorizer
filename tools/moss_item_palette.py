"""Calibrate stored MOSS item diagnostics. There is no colour target in the inference path."""
import os
from pathlib import Path
import argparse
import sys
os.environ['OPENBLAS_NUM_THREADS']='4'
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
import cv2
from mip import cloth_atmosphere as at,cloth_adjust as adjust
from mip.runtime import local,digest
from mip.wardrobe import check
from moss_author_set import entry,checked,read,write
from moss_author_scores import verified,pixels
from moss_control_faces import Controls
from moss_wardrobe_index import Scans
from moss_cloth_plan import save_picture


def scene(scans,file,training=False):
    key=checked(file,ROOT/'input').relative_to(ROOT/'input').as_posix()
    i=scans.ids[key]
    r=scans.rows[i]
    check(r['sha256']==file['sha256'])
    rgb=None
    if training:
        with Image.open(checked(file,ROOT/'input')) as pic:
            rgb=np.asarray(pic.convert('RGB'))
    return at.field(scans.image(i),*scans.field(i),r['sha256'],r['book'],r['position'],rgb)


def provenance(study,row,ref):
    permitted={x['sha256'] for x in study['split']['train']}
    excluded={x['sha256'] for name in ('validation','test','evaluation') for x in study['split'][name]}
    check(row['group'] in ('validation','test') and row['source'] in study['split'][row['group']]
          and not permitted.intersection(excluded) and not row.get('cue') and
          len(permitted)==len(study['split']['train']))
    if ref:
        check(set(ref['supporting'])<=permitted and ref['reference'] in ref['supporting'] and
              len(set(ref['supporting']))==len(ref['supporting']))


def prepare(job,maps,options):
    cv2.setNumThreads(3)
    roster=Controls(job)
    source=Scans(maps)
    fields=local(job,options.fields)
    subjects=local(job,options.guides)
    run=local(job/'render',options.render)
    out=local(job,options.output)
    plan=read(run/'setup.json')
    regions=read(subjects/'setup.json')
    check(len(options.indices)==len(set(options.indices)) and regions['maps']==source.signature
          and digest(fields/'setup.json')==regions['fields'] and
          plan['data']==roster.signature==regions['study'] and set(options.indices)<=set(plan['indices'])
          and plan['group'] in ('validation','test') and plan['proof'])
    settings=dict(tool=digest(Path(__file__)),code=[digest(Path(m.__file__)) for m in (at,adjust)],
                  preview=options.metal,scans=source.signature,study=roster.signature,
                  regions=digest(subjects/'setup.json'),generated=digest(run/'setup.json'))
    out.mkdir(exist_ok=True,parents=True)
    spec=out/'setup.json'
    if spec.is_file():
        check(read(spec)==settings)
    else:
        write(spec,settings)
    history=roster.study['split']['train']
    bank=None
    for i in options.indices:
        row=roster.rows[i]
        check(plan['group']==row['group'])
        src=subjects/str(i)
        case=read(src/'guide.json')
        check(case['setup']==settings['regions'] and case['index']==i and case['scan']==row['scan'])
        check(len(case['colours'])<=1 and len(case['evidence'])==3)
        rec=case['colours'][0] if case['colours'] else None
        provenance(roster.study,row,rec)
        if rec:
            check(case['proposal'] and case['quality']['heads']==0 and
                  rec['material']==case['proposal']['material'] and rec['loose'])
        checked(case['hint'],src)
        detail=pixels(checked(case['protected'],src),'L')>0
        primary=pixels(checked(case['registered'],src),'L')>0
        check(detail.shape==primary.shape==tuple(row['crop'][2:][::-1]) and
              bool(primary.any())==bool(rec) and not (detail&primary).any())
        raw,_=verified(run,i,row['scan'])
        key=digest(src/'guide.json')
        folder=out/str(i)
        report=folder/'ready.json'
        if report.is_file():
            known=read(report)
            check(known['index']==i and known['setup']==digest(spec) and known['guide']==key
                  and known['input']==entry(raw))
            check(checked(known['result'],folder if known['new'] else run)==
                  (folder/'colour.png' if known['new'] else raw))
            checked(known['labels'],folder)
            continue
        gray=roster.image(i)
        rgb=pixels(raw,'RGB')
        check(rgb.shape==(*gray.shape,3))
        base=None
        if not case['colours']:
            result,labels,info=rgb,np.zeros_like(gray),dict(pixels=0,reason='abstain')
        else:
            current=scene(source,row['source'])
            if bank is None:
                bank=[scene(source,v,True) for v in history]
            asset=fields/f'{i}.npz'
            receipt=read(asset.with_suffix('.json'))
            check(receipt['map']==digest(asset) and receipt['index']==i and
                  receipt['setup']==regions['fields'] and receipt['scan']==row['scan'])
            with np.load(asset,allow_pickle=False) as pack:
                crop=pack['scores'].astype('f')
            ident=source.ids[Path(row['source']['file']).relative_to('input').as_posix()]
            grid=source.field(ident)[1]
            x,y,w,h=row['crop']
            full=cv2.resize(grid,current['gray'].shape[::-1])[y:y+h,x:x+w]
            small=cv2.resize(crop,(w,h))
            base=at.compare(current,bank),at.compare(current,bank,row['crop'])
            result,labels,info=adjust.adjust(gray,rgb,primary,detail,rec,(full,small,*base),
                                              options.metal and 'ring' in case['proposal'])
        folder.mkdir(exist_ok=False)
        active=bool(info['pixels'])
        output=save_picture(folder/'colour.png',result) if active else entry(raw)
        write(report,dict(index=i,setup=digest(spec),input=entry(raw),guide=key,scan=row['scan'],
                          new=active,result=output,labels=save_picture(folder/'zones.png',labels),notes=info,
                          context=[r[:3] for r in base] if base else None))
        print(i,info['pixels'],info.get('aperture'),info.get('object'),info.get('surround',{}).get('pixels'))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('job','maps','fields','guides','render','output'):
        cli.add_argument(name,type=Path)
    cli.add_argument('indices',nargs='+',type=int)
    cli.add_argument('--metal',action='store_true',help='Optional neutral-metal alternative for a closed ring')
    args=cli.parse_args()
    prepare(local(ROOT/'Logs',args.job),local(ROOT/'Logs',args.maps),args)
