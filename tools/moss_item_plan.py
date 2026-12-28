"""Read the panel and page without a face. Retrieve only supported colours from the same training book."""
from pathlib import Path
import argparse
import os
import sys
os.environ['OPENBLAS_NUM_THREADS']='4'
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
import cv2
from PIL import Image
from mip import cloth_objects as items,cloth_memory as cm,cloth_cast as cast,cloth_colour as color
from mip import portrait_judge as judge,press_stream_sam as sam,fusion_people as people
from mip.wardrobe import check
from mip.runtime import local,digest
from moss_author_set import checked,read,write
from moss_wardrobe_index import Owners,Scans
from moss_control_faces import Controls,ControlFaces
from moss_appearance_plan import train_fields,query
from moss_cloth_plan import save_picture
import moss_item_read as reader


def observation(home,key,image,prompt,seal):
    def missing(*_):
        raise ValueError('Missing local reader observation')
    return reader.request(home,key,image,prompt,missing,seal)['answer']


def donors(bank,seq):
    _,distances,heads=people.chapter(seq)
    links=cast.anchors(heads,distances)
    rows=[]
    for i,rec in enumerate(bank):
        for (person,k),part in rec['parts'].items():
            track=links.get((i,person),{}).get('track')
            rows.append((rec['id'],person,track,k,part))
    return rows


def cue(item,shot,detector,samples):
    g,tokens,grid,gray,scene,votes,offset=shot
    x,y,width,height=offset
    full=cv2.resize(votes,gray.shape[::-1])[y:y+height,x:x+width]
    local_grid=cv2.resize(grid,g.shape[::-1])
    segmented,evidence=items.segment(detector,g,item,full,local_grid)
    if segmented is None:
        return None,evidence
    region,small=segmented
    context=np.zeros_like(gray,dtype=bool)
    context[y:y+height,x:x+width]=region
    views=[items.vector(tokens,region),items.vector(scene,context)]
    record=items.palette(item['material'],views,float(np.median(g[region])),samples)
    if not record:
        return None,evidence
    record.update(loose=True,key=1,pixels=int(region.sum()),sam_iou=evidence['sam_iou'])
    # Guide the model, not the output PNG. No hue proposal for an unidentified metal.
    amount=np.zeros(g.shape,'f')
    amount[region]=.55 if record['material']=='cloth' else .50
    ab=np.zeros((*g.shape,2),'f')
    ab[region]=record['ab']
    amount*=np.clip((g.astype('f')-37)/44.,0,1)
    hint=color.condition(g,ab,amount)
    return (hint,region.astype('uint8'),small.astype('uint8'),record),evidence


def prepare(archive,job,opts):
    cv2.setNumThreads(3)
    source=Scans(local(archive,opts.maps))
    owners=Owners(source,local(archive,opts.owners))
    ctrl=Controls(job)
    faces=ControlFaces(ctrl,local(job,opts.faces))
    fields=local(job,opts.fields)
    observations=local(job,opts.reads)
    target=local(job,opts.output)
    plan=read(fields/'setup.json')
    spec=read(observations/'setup.json')
    signature=digest(observations/'setup.json')
    check(plan['study']==ctrl.signature==spec['study'] and plan['profile']==read(source.home/'plan.json')['model']
          and spec['worker']==judge.files(ROOT)[2] and spec['program']==digest(Path(reader.__file__))
          and spec['maps']==source.signature)
    detector=sam.Detector(ROOT)
    detector._open()
    bank,seq=train_fields(ctrl,source,owners)
    samples=donors(bank,seq)
    target.mkdir(exist_ok=True,parents=True)
    metadata=dict(schema=items.VERSION,maps=source.signature,study=ctrl.signature,
                  noncolour=signature,weights=detector.model.version(),
                  owners=owners.key,faces=faces.key,fields=digest(fields/'setup.json'),tool=digest(Path(__file__)),
                  code=[digest(Path(m.__file__)) for m in (color,items,cm,sam,cast,people)])
    setup=target/'setup.json'
    if setup.exists():
        check(read(setup)==metadata)
    else:
        write(setup,metadata)
    for i in opts.indices:
        out=target/str(i)
        row=ctrl.rows[i]
        name=checked(row['source'],ROOT/'input').relative_to(ROOT/'input').as_posix()
        page=source.ids[name]
        entry=source.rows[page]
        check(entry['sha256']==row['source']['sha256'] and
              all(obs['book']==entry['book'] and obs['id']!=entry['sha256'] for obs in bank))
        g,meta,identity,owner,tokens,grid=query(ctrl,faces,fields,i)
        gray=source.image(page)
        context=Image.fromarray(gray)
        crop=Image.fromarray(g)
        requests=[(str(i)+'-a',crop,reader.CROP),(str(i)+'-b',crop,reader.SECOND),
                  ('page-'+str(page),context,reader.SCENE)]
        inputs=[observation(observations,*r,signature) for r in requests]
        keys=[digest(observations/(r[0]+'.json')) for r in requests]
        if (out/'guide.json').exists():
            doc=read(out/'guide.json')
            check(doc['index']==i and doc['setup']==digest(setup) and doc['evidence']==keys)
            for k in ('hint','registered','protected'):
                checked(doc[k],out)
            print('Reuse',i)
            continue
        item=items.proposal(*inputs)
        selected=None
        notes=dict(heads=len(meta['heads']))
        if item and not meta['heads']:
            shot=(g,tokens,grid,gray,*source.field(page),row['crop'])
            selected,stats=cue(item,shot,detector,samples)
            notes.update(stats)
        colours=[]
        if selected:
            hint,mask,special,record=selected
            colours.append(record)
        else:
            hint=cv2.cvtColor(g,cv2.COLOR_GRAY2RGB)
            mask=special=np.zeros_like(g)
        out.mkdir(exist_ok=False)
        doc=dict(index=i,setup=digest(setup),scan=row['scan'],evidence=keys,proposal=item,quality=notes,
                 hint=save_picture(out/'hint.png',hint),protected=save_picture(out/'detail.png',special),
                 registered=save_picture(out/'labels.png',mask),colours=colours)
        write(out/'guide.json',doc)
        print(i,[(c['material'],c['ab'],len(c['supporting']),c['pixels']) for c in colours],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','maps','owners','job','fields','faces','reads','output'):
        cli.add_argument(name,type=Path)
    cli.add_argument('indices',nargs='+',type=int)
    args=cli.parse_args()
    prepare(local(ROOT/'Logs',args.archive),local(ROOT/'Logs',args.job),args)
