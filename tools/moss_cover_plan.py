"""Conservative book-local bridge from a colour frontispiece and its original grayscale twin."""
import argparse
from pathlib import Path
import sys
import os
os.environ['OPENBLAS_NUM_THREADS']='4'
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
import cv2
from mip.runtime import local,digest
from mip.wardrobe import check
from mip import cloth_cover as cover,cloth_colour as col,cloth_cast as cast,fusion_people as fp
from mip import cloth_limbs as limbs
from moss_author_set import entry,checked,read,write
from moss_cloth_plan import save_picture
from moss_wardrobe_index import Owners,Scans


def reference(source,owners,book,excluded):
    seen=set()
    ids=[]
    seq=[]
    for i in owners.inputs:
        row=source.rows[i]
        if row['book']==book and row['sha256'] not in seen:
            seen.add(row['sha256'])
            ids.append(i)
            record,_,emb=owners.load(i)
            seq.append((record,emb))
    check(len(ids)>=3 and not seen.intersection(excluded))
    _,dist,rows=fp.chapter(seq)
    links=cast.anchors(rows,dist)
    for a,i in enumerate(ids[:3]):
        g=source.image(i)
        with Image.open(local(ROOT/'input',Path(source.rows[i]['file']))) as pic:
            rgb=np.asarray(pic.convert('RGB'))
        if cover.colour_fraction(rgb)<.12:
            continue
        ta,sa=source.field(i)
        for b,j in enumerate(ids[:6]):
            if b==a:
                continue
            twin=source.image(j)
            tb,sb=source.field(j)
            relative=cover.likeness(g,twin,ta,tb)
            if not relative:
                continue
            with Image.open(local(ROOT/'input',Path(source.rows[j]['file']))) as pic:
                if cover.colour_fraction(np.asarray(pic.convert('RGB')))>.004:
                    continue
            match=cover.resolve((a,b),rows,dist,links)
            if not match:
                continue
            per=owners.load(j)[1]
            tones=cover.swatches(rgb,sa,sb,per,match['person'])
            vec=cover.cloth_vector(sb,tb,per,match['person'],twin)
            if not tones or vec is None:
                continue
            first=entry(ROOT/'input'/source.rows[i]['file'])
            copy=entry(ROOT/'input'/source.rows[j]['file'])
            check(first['sha256']==source.rows[i]['sha256'] and copy['sha256']==source.rows[j]['sha256'])
            return dict(match,book=book,cover=first,twin=copy,match=relative,tones=tones),vec
    return None,None


def excluded_pages(profile):
    study=read(checked(profile['profile']['study'],ROOT/'models/moss-author'))
    forbidden={entry['sha256'] for key in ('train','validation','test') for entry in study['split'][key]}
    check(set(profile['profile']['train'])<=forbidden)
    return forbidden


def cover_material(g,labels,owners,source,i,spec,profile,donor):
    """Re-open measurement of layered clothing only when that owner's cover provides colours."""
    group={int(p):dict(state) for p,state in spec['figures'].items()
           if (state.get('track')==donor['track'] and state.get('defer')=='layered'
               and state['mode']=='cloth' and len({r[0] for r in state['support']})>=2)}
    if not group or 'cloth' not in donor['tones']:
        return labels,[]
    meta,assignment,_=owners.load(i)
    for arm in group.values():
        arm['garment_proposal']=arm['tone']
    guards=limbs.arms(ROOT,g,meta,group)
    # Keep only verified material locations. Never use the provisional tint.
    _,_,kind=col.fields(g,source.field(i)[1],assignment,group,profile['profile']['colours'],
                        guards,profile.get('screen',False))
    result=labels.copy()
    result[(kind==3)&(labels==0)]=3
    return result,guards


def project(g,labels,base,assign,row,match,donor,field):
    tokens,grid=field
    score={}
    for person,arm in row['figures'].items():
        if arm.get('track')!=match['track']:
            continue
        vector=cover.cloth_vector(grid,tokens,assign,int(person),g)
        if vector is not None:
            score[int(person)]=round(float(donor@vector),6)
    regions=cover.visible_palette(g,assign,labels,row['figures'],match,score,cover.black_interiors(g,grid))
    keys=np.zeros_like(g)
    ab=np.zeros(g.shape+(2,),np.float32)
    amount=np.zeros(g.shape,np.float32)
    targets=[]
    for mask,person,name,tone in regions:
        key=len(targets)+1
        check(key<255 and not np.any(keys[mask]))
        keys[mask]=key
        ab[mask]=tone
        amount[mask]=dict(cloth=.27,lining=.20,hair=.21,dark_hair=0.)[name]
        targets.append(dict(key=key,track=match['track'],person=person,material=name,ab=tone,
                            pixels=int(mask.sum())))
    if not targets:
        return None
    corrected=col.condition(g,ab,amount)
    hint=np.where((keys>0)[...,None],corrected,base)
    check(np.array_equal(hint[g<24],base[g<24]))
    return hint,keys,targets,score


def stamp(home,config):
    home.mkdir(exist_ok=True,parents=True)
    file=home/'setup.json'
    if file.exists():
        check(read(file)==config)
    else:
        write(file,config)
    return digest(file)


def build(job,args):
    cv2.setNumThreads(3)
    guides=local(job,args.guides)
    source=Scans(local(job,args.maps))
    people=Owners(source,local(job,args.owners))
    profile=read(guides/'setup.json')
    check(profile['scans']==source.signature and people.key==profile['owners'])
    books={source.rows[i]['book'] for i in args.indices}
    check(len(books)==1 and set(args.indices)<=set(people.inputs))
    book=next(iter(books))
    donor,vec=reference(source,people,book,excluded_pages(profile))
    if not donor:
        print('No independently recognised cover. Keep the existing route.')
        return
    out=local(job,args.hints)
    masked=local(job,args.controls)
    old=digest(guides/'setup.json')
    shared=dict(schema=cover.VERSION,reference=donor,previous=old,owners=people.key,
                code=[digest(Path(m.__file__)) for m in (cover,cast,col,fp,limbs,col.cm)],
                pose=limbs.pose.DIGEST,tool=digest(Path(__file__)))
    setup=stamp(out,dict(shared,scans=source.signature,profile=profile['profile']))
    proof=stamp(masked,dict(shared,guide=setup))
    for i in args.indices:
        base=guides/str(i)
        spec=read(base/'guide.json')
        check(spec['index']==i and spec['source']['sha256']==source.rows[i]['sha256'] and
              old==spec['setup'] and spec['source']['sha256'] not in
              (donor['cover']['sha256'],donor['twin']['sha256']))
        checked(spec['source'],ROOT/'input')
        path=out/str(i)
        conditions=masked/str(i)
        lock=digest(base/'guide.json')
        if (conditions/'regions.json').is_file():
            frozen=read(conditions/'regions.json')
            record=read(path/'guide.json')
            check(frozen['spec']==proof and frozen['input']==digest(path/'guide.json')
                  and record['setup']==setup and record['prior']==lock)
            checked(frozen['regions'],conditions)
            for k in ('scan','hint','mask'):
                checked(record[k],path)
            print('Reuse',i)
            continue
        scan=np.array(Image.open(checked(spec['scan'],base)))
        labels=np.array(Image.open(checked(spec['mask'],base)))
        base_hint=np.array(Image.open(checked(spec['hint'],base)))
        check(np.array_equal(scan,source.image(i)))
        labels,extra=cover_material(scan,labels,people,source,i,spec,profile,donor)
        result=project(scan,labels,base_hint,people.load(i)[1],spec,donor,vec,source.field(i))
        if not result:
            print('No sufficient wardrobe match',i)
            continue
        hint,keys,targets,score=result
        path.mkdir(exist_ok=False)
        doc=dict(spec,prior=lock,setup=setup,cover_guards=extra,scan=save_picture(path/'scan.png',scan),
                 hint=save_picture(path/'hint.png',hint),mask=save_picture(path/'labels.png',labels))
        write(path/'guide.json',doc)
        conditions.mkdir(exist_ok=False)
        write(conditions/'regions.json',dict(index=i,input=digest(path/'guide.json'),spec=proof,
              similarities=score,regions=save_picture(conditions/'regions.png',keys),targets=targets))
        print(i,[(r['material'],r['person'],r['pixels'],r['ab']) for r in targets])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('job','maps','owners','guides','hints','controls'):
        cli.add_argument(name,type=Path)
    cli.add_argument('indices',nargs='+',type=int)
    args=cli.parse_args()
    build(local(ROOT/'Logs',args.job),args)
