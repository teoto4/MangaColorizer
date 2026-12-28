"""Replay a verified published 02.2 comparison using only colour readout and unchanged cached renders."""
from pathlib import Path
from urllib.parse import unquote
import argparse
import os
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
os.environ['OPENBLAS_NUM_THREADS']='4'
import cv2
import numpy as np
from PIL import Image
from mip import cloth_contracts as rules,cloth_tones as tones,moss_light
from mip.wardrobe import check
from mip.runtime import local,digest
from moss_author_set import entry,read,checked
from moss_author_scores import metrics,pixels
from moss_book_flow import ADAPTER,immutable
from moss_continuity_report import guided
from moss_continuity_publish import child,pack,page
from moss_book_reuse import locate
from moss_complexion_review import edges
from moss_wardrobe_index import Scans
import moss_author_tones as study
import moss_book_paper as balloons


def published(album,record,key):
    file=record['variants'][key]
    path=local(album,Path(unquote(file['path'])))
    check(path.is_file() and digest(path)==file['sha256'])
    return path


def sources(album,job):
    original=read(album/'evidence.json')
    check(original['schema']=='moss-complexion-audit-1')
    check((album/'Сравнить.html').read_text('utf-8')==pack(original['data']))
    doc=original['config']
    scans=Scans(child(job,doc['maps']))
    spec=read(child(job,doc['spec']))
    parent=child(ROOT/'Logs',spec['archive'])
    donor=local(ROOT/'Logs',Path(spec['library'])) if spec.get('library') else None
    check(spec['adapter']==rules.portable(ADAPTER)['adapter'])
    indexed={r['proof']['index']:r for g in original['data']for r in g['pages'] if 'truth' not in r['variants']}
    seen=set()
    for block in spec['groups']:
        for item in block['pages']:
            book,name,files,proof=page(job,parent,item,donor)
            i=proof['index']
            record=indexed[i]
            check(record['proof']['original']==proof and record['name']==name and record['book']==book
                  and proof['adapter']==spec['adapter'] and proof['source']==scans.rows[i]['sha256']
                  and i not in seen)
            seen.add(i)
            run=child(job,item['run'])
            raw,rec,scan,guide,_=guided(job,run,i)
            check(scan==files['scan'] and digest(scan)==digest(published(album,record,'scan')))
            before=published(album,record,'final')
            check(digest(before)==record['proof']['after'] and digest(files['final'])==record['proof']['before'])
            versions=dict(scan=scan)
            check(('raw' in files)==('raw' in record['variants']))
            if 'raw' in files:
                check(digest(files['raw'])==digest(published(album,record,'raw')))
                versions['raw']=files['raw']
            versions.update(model=raw,prior=before)
            yield block['name'],book,name,scans,i,versions,run,rec,guide
    check(seen==set(indexed))


def exclusion(job,run,i,rec,guide,gray,before,raw):
    labels=pixels(checked(guide['mask'],job),'L')
    regions=np.zeros_like(gray)
    if rec.get('constraint'):
        plan=read(run/'setup.json')
        place=locate(job,plan['regions'],i,'regions.json',rec['constraint'])/str(i)
        regions=pixels(checked(read(place/'regions.json')['regions'],place),'L')
    paper,_,signature=balloons.assess(job,guide['scan'],gray,balloons.recipe(),lambda:(job/'STOP').exists())
    changed=np.any(raw!=before,axis=2)
    return (labels>=2)|(regions>0)|(paper>0)|changed,signature


def archive(album,job,profile,dest):
    study_card=rules.portable(ADAPTER)
    model,spec=study.load(profile,study_card)
    cv2.setNumThreads(3)
    dest.mkdir(exist_ok=True)
    record=dict(schema='moss-tone-archive-1',worker=digest(Path(__file__)),profile=entry(profile/'profile.json'),
                source=entry(album/'evidence.json'),paper=balloons.recipe())
    immutable(dest/'setup.json',record)
    pages=[]
    for group,book,name,scans,i,files,run,rec,guide in sources(album,job):
        path=child(dest,str(i))
        check(study_card['source_maps']==scans.signature and scans.rows[i]['sha256'] not in study_card['train'])
        gray=pixels(files['scan'],'L')
        check(np.array_equal(gray,scans.image(i)))
        native=pixels(files['model'],'RGB')
        before=pixels(files['prior'],'RGB')
        protected,paper=exclusion(job,run,i,rec,guide,gray,before,native)
        out,mask,stats=tones.apply(gray,before,*scans.field(i),protected,model)
        check(np.array_equal(moss_light.luma(out),moss_light.luma(before)) and not (mask&protected).any())
        stats['edges']=edges(before,out)
        stats['quality']={k:metrics(gray,x) for k,x in [('before',before),('after',out)]}
        check(stats['quality']['after']['stroke_pct']==stats['quality']['before']['stroke_pct'])
        path.mkdir(exist_ok=True)
        for key,data in [('colour',out),('mask',np.uint8(mask)*255)]:
            p=path/(key+'.png')
            if p.exists():
                check(np.array_equal(pixels(p,'RGB' if key=='colour' else 'L'),data))
            else:
                with p.open('xb') as f:
                    Image.fromarray(data).save(f,format='PNG',compress_level=4)
        versions={k:entry(v)for k,v in files.items()}
        versions['final']=entry(path/'colour.png')
        row=dict(index=i,source=scans.rows[i]['sha256'],book=book,group=group,name=name,paper=paper,
                 versions=versions,stats=stats,mask=entry(path/'mask.png'))
        immutable(path/'proof.json',row)
        pages.append(row)
        print(book,name,stats['pixels'],stats['edges'],[x['chroma']for x in stats['quality'].values()],flush=True)
    immutable(dest/'report.json',dict(recipe=record,pages=pages))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('album','job','profile','dest'):
        cli.add_argument(key,type=Path)
    opts=cli.parse_args()
    archive(local(ROOT/'Result',opts.album),*(local(ROOT/'Logs',p)for p in (opts.job,opts.profile,opts.dest)))
