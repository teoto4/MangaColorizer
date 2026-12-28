"""Freeze book-local character proposals and native RGB guidance for a pure MOSS run."""
import argparse
import os
from pathlib import Path
import sys
import time

os.environ['OPENBLAS_NUM_THREADS']='4'
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
import cv2
from mip import wardrobe as w,cloth_colour as col,cloth_memory as cm,cloth_cast as cc,fusion_people as fp
from mip.runtime import local,digest
from mip import cloth_limbs as limbs
from moss_author_set import read,write,entry,checked,freeze_candidates
from moss_wardrobe_index import Owners,Scans

VERSION='moss-cloth-plan-2'


def freeze_gallery(source,study):
    """Use only the training subset of the pinned study, with source hashes verified."""
    data=read(study/'set.json')
    train={row['source']['file']:row['source'] for row in data['pairs'] if row['group']=='train'}
    excluded={r['source']['sha256'] for r in data['pairs'] if r['group']!='train'}
    w.check(not excluded.intersection(t['sha256'] for t in train.values()))
    samples=[]
    hashes=[]
    for name,file in train.items():
        w.check(name.startswith('input/'))
        i=source.ids[name[6:]]
        w.check(source.rows[i]['sha256']==file['sha256'])
        with Image.open(checked(file,ROOT/'input')) as pic:
            rgb=np.array(pic.convert('RGB'))
            w.check(list(pic.size)==source.rows[i]['size'])
        samples.append(col.sample(rgb,source.field(i)[1]))
        hashes.append(file['sha256'])
    return dict(colours=col.palette(samples),train=hashes,study=entry(study/'set.json'))


def cast(source,owners,book,layered=False):
    """Always use original, unique pages of just one selected volume."""
    seen=set()
    ids=[]
    for i in owners.inputs:
        row=source.rows[i]
        if row['book']==book and row['sha256'] not in seen:
            ids.append(i)
            seen.add(row['sha256'])
    w.check(ids)
    seq=[]
    records={}
    for i in ids:
        meta,owner,emb=owners.load(i)
        seq.append((meta,emb))
        records[i]=cc.inspect(source.image(i),owner,*source.field(i),meta['heads'],layered=layered)
    _,dist,rows=fp.chapter(seq)
    links=cc.anchors(rows,dist)
    if layered:
        links=cc.veto_lookalikes(ids,records,links)
    views=cc.continuity(ids,records,links)
    # Repeated scans have the same appearance but count as only one identity witness.
    by_hash={source.rows[i]['sha256']:values for i,values in views.items()}
    return {i:by_hash[source.rows[i]['sha256']] for i in owners.inputs if source.rows[i]['book']==book}


def save_picture(path,rgb):
    with path.open('xb') as f:
        Image.fromarray(rgb).save(f,format='PNG')
    return entry(path)


def original_candidate(row,study):
    for record in study['candidates']:
        original=record['source']
        if original['file']=='input/'+row['file'] and original['sha256']==row['sha256']:
            return {k:record[k] for k in ('scan','source','proof','raw')}


def pinned_gallery(source,study):
    from mip import cloth_contracts as rules
    spec=rules.portable(study)
    w.check(spec['head']==read(source.home/'plan.json')['model'])
    profile=dict(colours=spec['colours'],train=spec['train'],palette=digest(study/'palette.json'),
                 study=entry(study/'base-study.json'))
    rules.study_match(profile,study,study/'base-study.json')
    return profile


def prepare(home,source,owners,study,indices,screen=False,layered=False,library=None,portable=False,
            standalone=False):
    start=time.monotonic()
    cv2.setNumThreads(3)
    w.check(indices and set(indices)<=set(owners.inputs) and len(indices)==len(set(indices)))
    home.mkdir(exist_ok=True,parents=True)
    metadata=(pinned_gallery if portable else freeze_gallery)(source,study)
    archive=read(checked(metadata['study'],ROOT/'models/moss-author'))
    if standalone:
        w.check(portable and library is None)
        # Study provenance is still verified. Paths in its historical comparison
        # catalogue are not a prerequisite for a fresh book after recovery.
        archive={'candidates':[]}
    if library:
        extra=freeze_candidates(library,{source.rows[i]['book'] for i in indices})
        archive['candidates'].extend(extra)
    lock=dict(schema=VERSION,scans=source.signature,owners=owners.key,profile=metadata,screen=screen,layered=layered,
              code=[digest(Path(m.__file__)) for m in (w,col,cm,cc,fp,limbs,limbs.pose,limbs.pose.fp)],
              pose=limbs.pose.DIGEST,tool=digest(Path(__file__)))
    if library:
        lock['extra']=entry(library/'assembly.json')
    if standalone:
        lock['standalone']=True
    setup=home/'setup.json'
    if setup.exists():
        w.check(read(setup)==lock)
    else:
        write(setup,lock)
    seal=digest(setup)
    books={}
    for i in indices:
        if (home.parent/'STOP').exists() or (home/'STOP').exists():
            return
        row=source.rows[i]
        w.check(row['sha256'] not in metadata['train'])
        book=row['book']
        out=home/str(i)
        if (out/'guide.json').is_file():
            old=read(out/'guide.json')
            w.check(old['setup']==seal and old['source']['sha256']==row['sha256'] and old['index']==i)
            for k in ('hint','scan','mask'):
                checked(old[k],out)
            print('Reuse',i,flush=True)
            continue
        if book not in books:
            books[book]=cast(source,owners,book,layered)
        hypotheses=books[book][i]
        gray=source.image(i)
        meta,owner,_=owners.load(i)
        paths=limbs.arms(ROOT,gray,meta,hypotheses)
        ab,confidence,kind=col.fields(gray,source.field(i)[1],owner,hypotheses,metadata['colours'],paths,screen)
        hint=col.condition(gray,ab,confidence)
        out.mkdir(exist_ok=False)
        scan=save_picture(out/'scan.png',gray)
        candidate=original_candidate(row,archive)
        if candidate:
            with Image.open(checked(candidate['scan'],ROOT/'Logs')) as previous:
                w.check(np.array_equal(np.array(previous),gray))
        coverage={w.LABELS[k]:int(np.sum((kind==k)&(confidence>.05))) for k in range(1,4)}
        record=dict(index=i,setup=seal,source=entry(ROOT/'input'/row['file']),scan=scan,
                    hint=save_picture(out/'hint.png',hint),mask=save_picture(out/'labels.png',kind),
                    figures=hypotheses,arms=paths,coverage=coverage,archive=candidate)
        write(out/'guide.json',record)
        print(i,coverage,'archive' if candidate else 'new',round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('maps',type=Path)
    cli.add_argument('owners',type=Path)
    cli.add_argument('author',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('indices',type=int,nargs='+')
    cli.add_argument('--screen',action='store_true',help='Dotted screen tones can enclose a continuous material')
    cli.add_argument('--layered',action='store_true',help='Do not colour dark jackets and light shirts as one item')
    cli.add_argument('--library',type=Path,help='Additional verified native MOSS comparisons')
    cli.add_argument('--portable',action='store_true',help='Use verified swatches without the training images')
    cli.add_argument('--standalone',action='store_true',help='Do not open comparison runs from the training machine')
    opts=cli.parse_args()
    base=local(ROOT/'Logs',opts.job)
    scans=Scans(local(base,opts.maps))
    people=Owners(scans,local(base,opts.owners))
    prepare(local(base,opts.output),scans,people,local(ROOT/'models/moss-author',opts.author),opts.indices,
            opts.screen,opts.layered,local(ROOT/'Logs',opts.library) if opts.library else None,opts.portable,opts.standalone)
