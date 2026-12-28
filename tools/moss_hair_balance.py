"""Measure and reconcile hair colour across verified pure-MOSS portraits in one work."""
import argparse
import os
from pathlib import Path
import sys
os.environ['OPENBLAS_NUM_THREADS']='4'
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
import cv2
from mip import cloth_hair as hair,fusion_people as fp,partial_hair,cloth_colour
from mip.runtime import digest,local,Registry
from mip.wardrobe import check
from moss_author_set import entry,checked,read,write
from moss_author_scores import pixels
from moss_cloth_plan import save_picture
from moss_continuity_report import guided
from moss_wardrobe_index import Scans,Owners


def chapter(source,people,indices):
    check(len(set(indices))==len(indices) and set(indices)<=set(people.inputs) and len(indices)>1)
    names={source.rows[i]['book'] for i in indices}
    check(len(names)==1)
    seen=set()
    ids=[]
    seq=[]
    signatures=[]
    for i in people.inputs:
        record=source.rows[i]
        if record['book'] not in names or record['sha256'] in seen:
            continue
        seen.add(record['sha256'])
        meta,_,features=people.load(i)
        seq.append((meta,features))
        ids.append(i)
        signatures.append(entry(people.home/f'{i:04d}.json'))
    check(set(indices)<=set(ids))
    _,dists,rows=fp.chapter(seq)
    if dists is None:
        check(len(rows)<2)
        dists=np.zeros((4,len(rows),len(rows)),'f')
    return ids,seq,rows,dists,signatures


def evidence(fields,index,shas,heads):
    path=fields/f'{index:04d}.json'
    row=read(path)
    maps=path.with_suffix('.npz')
    check(row['setup']==shas and row['index']==index and row['result']==digest(maps))
    expected={j for j,h in enumerate(heads) if h['score']>=.45 and
              min(h['head'][2]-h['head'][0],h['head'][3]-h['head'][1])>=48}
    check(len(expected)==len(row['rows']) and {r['local'] for r in row['rows']}==expected)
    with np.load(maps,allow_pickle=False) as data:
        check(set(data.files)=={str(i) for i in expected})
        for item in row['rows']:
            h=heads[item['local']]
            check(h['head']==item['head'] and h['figure']==item['figure'])
            labels=data[str(item['local'])]
            check(labels.dtype==np.uint8 and labels.max()<=11)
            yield item,labels


def observe(source,i,rgb,heads,where,fields,stamp,rows,accumulated):
    gray=source.image(i)
    check(gray.shape==rgb.shape[:2] and len(heads)==len(where))
    tokens,scores=source.field(i)
    grid=cv2.resize(scores,gray.shape[::-1])
    nearby=[h['head'] for h in heads]
    for item,labels in evidence(fields,i,stamp,heads):
        j=where[item['local']]
        head=item['head']
        box=item['rect']
        check(box==partial_hair.crop_box(head,gray.shape))
        parsed=hair.hairs(gray,grid,head,box,labels,nearby)
        if parsed is None:
            continue
        mask,core=parsed
        measured=hair.sample(rgb,core)
        # Match only original-scan features. RGB may refine the paint boundary later.
        vector=hair.strand_vector(tokens,mask)
        aligned=hair.balance.aligned(gray,rgb,mask)
        if measured:
            region=hair.detail(gray,rgb,mask,core,head,box,labels,nearby,measured)
            paint=hair.strand_lock(gray,rgb,core,region,head,box,labels,measured)
        else:
            paint=mask
        x,y,v,w=box
        check(j not in accumulated)
        accumulated[j]=dict(head=rows[j],index=i,source=hair.gray_profile(gray,core),
            aligned=aligned,vector=vector,lab=measured,rect=box,mask=paint[y:w,x:v].copy(),
            core=core[y:w,x:v].copy())


def paint(rgb,i,subjects,goals):
    chosen={j:r for j,r in subjects.items() if r['index']==i}
    safe=hair.exclusive(chosen.values(),rgb.shape[:2])
    which=np.zeros(safe.shape,np.uint16)
    out=rgb.copy()
    stats=[]
    for j,r in chosen.items():
        note=dict(portrait=j,head=r['head'],before=r['lab'],alignment=r['aligned'],
                  gray=r['source'],eligible=hair.candidate(r),pixels=0)
        stats.append(note)
        if j not in goals:
            continue
        x,y,v,w=r['rect']
        area=np.s_[y:w,x:v]
        mask=r['mask']&safe[area]
        changed,amount=hair.harmonise(rgb[area],mask,r['lab'],goals[j])
        active=np.any(changed!=rgb[area],axis=2)
        check((not (active&~mask).any()) and active.sum()==amount['pixels'] and
              not which[area][active].any() and j+1<=np.iinfo('uint16').max)
        out[area][active]=changed[active]
        which[area][active]=j+1
        note.update(amount,after=hair.sample(changed,r['core']),proposed=goals[j],
                    subscriber=j not in goals[j]['samples'])
    changed=which>0
    check(np.array_equal(changed,np.any(out!=rgb,axis=2)))
    delta=0.
    if changed.any():
        labs=[hair.linear_lab(a[changed].reshape(-1,1,3))[:,0] for a in (rgb,out)]
        delta=float(np.abs(labs[0][:,0]-labs[1][:,0]).max())
        check(delta<=.541)
    return out,which,dict(heads=stats,pixels=int(changed.sum()),max_light=round(delta,5))


def run(job,source,people,fields,plans,trial,out,indices):
    cv2.setNumThreads(3)
    ids,seq,rows,dists,faces=chapter(source,people,indices)
    spec=read(fields/'setup.json')
    weight=Registry(ROOT).resolve('materials')
    weight.verify()
    scan_plan=read(plans/'setup.json')
    check(spec['schema']=='moss-portrait-fields-1' and spec['masks']==weight.version()
          and spec['scans']==source.signature==scan_plan['scans']
          and spec['owners']==people.key==scan_plan['owners']
          and spec['parser']==digest(Path(partial_hair.__file__))
          and read(trial/'setup.json')['guide']==digest(plans/'setup.json'))
    stamp=digest(fields/'setup.json')
    subjects={}
    records=[]
    stop=lambda:(job/'STOP').exists() or (out/'STOP').exists()
    for i in indices:
        if stop():
            return
        path,meta,gray,guide,native=guided(job,trial,i)
        check(source.rows[i]['sha256']==meta['source'] and
              guide['source']['file']=='input/'+source.rows[i]['file'] and
              native['size']==source.rows[i]['size'])
        where=[j for j,r in enumerate(rows) if ids[r['page']]==i]
        observe(source,i,pixels(path,'RGB'),seq[ids.index(i)][0]['heads'],where,fields,stamp,rows,subjects)
        records.append(dict(index=i,source=guide['source'],scan=entry(gray),raw=entry(path),
                            receipt=entry(path.parent/'accepted.json'),fields=entry(fields/f'{i:04d}.json'),
                            features=entry(source.home/f'{i:04d}.json')))
    groups,edges=hair.groups(rows,dists,subjects)
    followers=hair.followers(groups,rows,dists,subjects)
    palette=[hair.palette(g,subjects) for g in groups]
    goals={j:colour for g,colour in zip(groups,palette) if colour for j in g}
    goals.update({j:palette[i] for j,i in followers.items() if palette[i]})
    setting=dict(schema=hair.VERSION,scans=source.signature,owners=people.key,fields=stamp,
        guides=digest(plans/'setup.json'),trial=entry(trial/'setup.json'),faces=faces,inputs=records,
        groups=groups,palettes=palette,edges=[dict(a=a,b=b,**e) for (a,b),e in edges.items()],
        followers=[dict(portrait=j,group=g) for j,g in followers.items()],tool=digest(Path(__file__)),
        code=[digest(Path(m.__file__)) for m in (hair,hair.cm,hair.balance,fp,fp.pc,cloth_colour)])
    out.mkdir(exist_ok=True,parents=True)
    spec=out/'setup.json'
    if spec.is_file():
        check(read(spec)==setting)
    else:
        write(spec,setting)
    print('Independent groups',groups,'one-way',followers,flush=True)
    for record in records:
        if stop():
            return
        i=record['index']
        folder=out/str(i)
        proof=folder/'ready.json'
        file=checked(record['raw'],trial)
        if proof.is_file():
            known=read(proof)
            check(known['index']==i and known['setup']==digest(spec) and known['input']==record['raw']
                  and known['scan']==record['scan'])
            checked(known['labels'],folder)
            check(checked(known['result'],folder if known['new'] else trial)==
                  (folder/'colour.png' if known['new'] else file))
            continue
        image,labels,notes=paint(pixels(file,'RGB'),i,subjects,goals)
        folder.mkdir(exist_ok=False)
        active=bool(notes['pixels'])
        output=save_picture(folder/'colour.png',image) if active else entry(file)
        write(proof,dict(index=i,setup=digest(spec),input=record['raw'],scan=record['scan'],new=active,
                         result=output,labels=save_picture(folder/'changes.png',labels),notes=notes))
        print(i,notes['pixels'],'max change L*',notes['max_light'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('job','maps','people','fields','plans','trial','output'):
        cli.add_argument(name,type=Path)
    cli.add_argument('indices',nargs='+',type=int)
    args=cli.parse_args()
    base=local(ROOT/'Logs',args.job)
    sc=Scans(local(base,args.maps))
    owners=Owners(sc,local(base,args.people))
    run(base,sc,owners,*(local(base,d) for d in (args.fields,args.plans,args.trial,args.output)),args.indices)
