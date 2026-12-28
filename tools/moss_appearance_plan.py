"""Build same-work palettes from actual train images for exact monochrome control scans."""
import argparse
import os
from pathlib import Path
import sys
os.environ['OPENBLAS_NUM_THREADS']='4'
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
import cv2
from mip.runtime import local,digest
from mip import wardrobe as w,cloth_library as library,cloth_colour as color,cloth_cast as cast
from mip import fusion_people as people
from moss_author_set import checked,read,write
from moss_control_faces import Controls,ControlFaces
from moss_wardrobe_index import Owners,Scans
from moss_cloth_plan import save_picture


def train_fields(controls,source,owners):
    records=[]
    seq=[]
    excluded={r['sha256'] for key in ('validation','test','evaluation') for r in controls.study['split'][key]}
    for record in controls.study['split']['train']:
        w.check(record['sha256'] not in excluded)
        image=checked(record,ROOT/'input')
        index=source.ids[image.relative_to(ROOT/'input').as_posix()]
        row=source.rows[index]
        w.check(record['sha256']==row['sha256'])
        meta,u,t=owners.load(index)
        with Image.open(image) as pic:
            rgb=np.array(pic.convert('RGB'))
        parts=library.portrait(source.image(index),u,*source.field(index),meta['heads'],colour=rgb)
        records.append(dict(book=row['book'],id=row['sha256'],parts=parts))
        seq.append((meta,t))
    return records,seq


def query(source,people_seen,field,i):
    g=source.image(i)
    meta,owner,identity=people_seen.load(i)
    path=field/f'{i}.npz'
    stamp=read(path.with_suffix('.json'))
    w.check(stamp['index']==i and stamp['map']==digest(path) and
            stamp['setup']==digest(field/'setup.json') and stamp['scan']==source.rows[i]['scan'])
    with np.load(path,allow_pickle=False) as data:
        tokens,grid=data['tokens'].astype('f'),data['scores'].astype('f')
    return g,meta,identity,owner,tokens,grid


def prepare(archive,job,opts):
    cv2.setNumThreads(3)
    source=Scans(local(archive,opts.maps))
    owners=Owners(source,local(archive,opts.owners))
    controls=Controls(job)
    faces=ControlFaces(controls,local(job,opts.faces))
    fields=local(job,opts.fields)
    trial=local(job,opts.output)
    spec=read(fields/'setup.json')
    w.check(spec['study']==controls.signature and spec['profile']==read(source.home/'plan.json')['model'])
    training,seq=train_fields(controls,source,owners)
    trial.mkdir(exist_ok=True,parents=True)
    record=dict(schema='moss-palette-study-1',maps=source.signature,study=controls.signature,
                owners=owners.key,faces=faces.key,fields=digest(fields/'setup.json'),tool=digest(Path(__file__)),
                code=[digest(Path(m.__file__)) for m in (color,library,cast,people)])
    setup=trial/'setup.json'
    if setup.exists():
        w.check(read(setup)==record)
    else:
        write(setup,record)
    for i in opts.indices:
        out=trial/str(i)
        if (out/'guide.json').exists():
            doc=read(out/'guide.json')
            w.check(doc['index']==i and doc['setup']==digest(setup))
            checked(doc['hint'],out)
            checked(doc['registered'],out)
            continue
        row=controls.rows[i]
        g,meta,identity,owner,tokens,grid=query(controls,faces,fields,i)
        _,distances,heads=people.chapter(seq+[(meta,identity)])
        parts=library.portrait(g,owner,tokens,grid,meta['heads'])
        book=Path(row['source']['file']).parent.relative_to('input').as_posix()
        current=dict(book=book,id=row['source']['sha256'],parts=parts)
        proposal=library.link(training,current,distances,heads)
        hint,mask,colours=library.make_guides(g,grid,tokens,owner,meta['heads'],proposal)
        out.mkdir(exist_ok=False)
        doc=dict(index=i,setup=digest(setup),scan=row['scan'],hint=save_picture(out/'hint.png',hint),
                 registered=save_picture(out/'labels.png',mask),colours=colours)
        write(out/'guide.json',doc)
        print(i,[(c['material'],c['ab'],len(c['supporting']),c['pixels']) for c in colours],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','maps','owners','job','fields','faces','output'):
        cli.add_argument(name,type=Path)
    cli.add_argument('indices',nargs='+',type=int)
    args=cli.parse_args()
    prepare(local(ROOT/'Logs',args.archive),local(ROOT/'Logs',args.job),args)
