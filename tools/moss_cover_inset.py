"""Verify a bright inset against a page or its neighbours and the book's own cover."""
import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import sys
import uuid
os.environ['OPENBLAS_NUM_THREADS']='4'
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
import cv2
import semantic
from mip import partial_hair,cloth_relight as light,cloth_cast as cast,cloth_hair as hair,cloth_colour
from mip.runtime import local,digest,Registry,local_gpu_job
from mip.wardrobe import check
import moss_cover_plan as covers
import moss_hair_balance as hb
from moss_author_set import entry,checked,read,write
from moss_author_scores import pixels
from moss_cloth_plan import save_picture
from moss_continuity_report import guided
from moss_wardrobe_index import Scans,Owners


def describe(gray,row,votes,subjects):
    x,y,r,b=row['rect']
    l,t,u,a=row['head']['head']
    chips=light.descriptors(gray[t:a,l:u],votes[:,t-y:a-y,l-x:u-x])
    views=semantic.identity_features(chips)
    n=len(views)
    # Compare each variant to *unmodified* head features. There is only one book in this bank.
    check(n==3 and subjects.ndim==2 and views.shape[1]==subjects.shape[1])
    d=semantic.session('distance').run(None,{'input':np.concatenate([views,subjects],0).astype('f')})[0]
    return d[:n,n:]


def refine(net,gray,rgb,box,head,stop):
    x,y,r,b=box
    l,t,u,a=head
    h,w=a-t,u-l
    fields=np.zeros((2,2,b-y,r-x),'uint8')
    for k,s in enumerate((.18,.66)):
        left=max(0,l-round(s*w))
        top=max(0,t-round(s*h))
        right=min(gray.shape[1],u+round(s*w))
        bottom=min(gray.shape[0],a+round(s*h))
        check(x<=left<right<=r and y<=top<bottom<=b)
        local=np.s_[top:bottom,left:right]
        for j,view in enumerate((cv2.GaussianBlur(gray[local],(0,0),1),rgb[local])):
            if stop():
                raise InterruptedError('Portrait check stopped')
            fields[j,k,top-y:bottom-y,left-x:right-x]=semantic.segment(net,view)
    return fields


def paint(sc,i,owners,rgb,records,links,rows,dists,bank,reference,exclusions,curve,parses,net,stop,
          cover,portrait):
    here={k:r for k,r in records.items() if r['index']==i}
    occupancy=np.zeros(rgb.shape[:2],np.uint16)
    for r in here.values():
        l,t,u,a=r['rect']
        occupancy[t:a,l:u]+=r['mask']
    gray=sc.image(i)
    output=rgb.copy()
    changes=np.zeros(gray.shape,np.uint16)
    notes=[]
    fields={}
    track=reference['track']
    for j,r in here.items():
        anchor=light.witness(j,here,links,track)
        if not anchor:
            anchor=light.neighbours(j,r,rows,links,track,dists,cover)
        if not anchor:
            continue
        note=dict(portrait=j,witness=anchor,pixels=0,reason='missing tone')
        notes.append(note)
        if not r['lab'] or np.linalg.norm(np.array(r['lab']['ab'])-np.array(reference['tones']['hair']['ab']))<13:
            continue
        x,y,u,a=r['rect']
        area=np.s_[y:a,x:u]
        alignment=light.structure(gray[area],rgb[area],r['mask'])
        note.update(registration=alignment,reason='registration')
        if alignment<.925:
            continue
        dist=describe(gray,r,parses[j],bank)
        fields[f'dist_{j}']=dist
        identity=light.decide(j,anchor.get('anchor'),track,rows,links,dists[:,j,:],dist,exclusions,
                              adjacent=anchor.get('adjacent'),portrait=portrait)
        note.update(identity=identity,reason='identity')
        if not identity:
            continue
        screen,colour=refine(net(),gray,rgb,r['rect'],r['head']['head'],stop)
        fields[f'smooth_{j}']=screen
        fields[f'check_{j}']=colour
        grid=cv2.resize(sc.field(i)[1],gray.shape[::-1])[area]
        owner=cv2.resize(owners.load(i)[1],gray.shape[::-1],interpolation=cv2.INTER_NEAREST_EXACT)[area]
        mask=light.strands(r,owner,grid,parses[j],screen,colour)
        mask=light.edge_strands(gray[area],rgb[area],mask,owner,grid,parses[j],screen,colour,
                                r['head']['figure'],r['rect'],gray.shape)
        mask=light.fringe(gray[area],rgb[area],mask,owner,parses[j],screen,colour,
                          r['head']['figure'],r['rect'],r['head']['head'])
        mask&=(occupancy[area]==r['mask'])
        for k,rival in enumerate(rows):
            if k!=j and rival['page']==rows[j]['page']:
                l,t,v,w=rival['head']
                if max(t,y)<min(a,w) and max(l,x)<min(v,u):
                    mask[max(t-y,0):min(a,w)-y,max(l-x,0):min(v,u)-x]=False
        note.update(support=int(mask.sum()),reason='coverage')
        if np.count_nonzero(r['core']&mask)<.70*r['core'].sum() or (changes[area][mask]>0).any():
            continue
        changed,info=light.colour(rgb[area],mask,curve)
        moved=np.any(changed!=rgb[area],axis=2)
        check(not (moved&~mask).any() and int(moved.sum())==info['pixels'] and j+1<=65535)
        output[area][moved]=changed[moved]
        changes[area][moved]=j+1
        note.update(reason='applied')
        note.update(info)
    check(np.array_equal(changes>0,np.any(output!=rgb,axis=2)))
    return output,changes,notes,fields


def run(job,sc,people,fields,plans,trial,out,indices,gpu=False):
    cv2.setNumThreads(3)
    check(indices and len(set(indices))==len(indices))
    spec=read(fields/'setup.json')
    weight=Registry(ROOT).resolve('materials')
    weight.verify()
    scan_plan=read(plans/'setup.json')
    check(spec['schema']=='moss-portrait-fields-1' and spec['masks']==weight.version()
          and spec['scans']==sc.signature==scan_plan['scans']
          and spec['owners']==people.key==scan_plan['owners']
          and spec['parser']==digest(Path(partial_hair.__file__)) and spec['net']==digest(Path(semantic.__file__))
          and read(trial/'setup.json')['guide']==digest(plans/'setup.json'))
    book=sc.rows[indices[0]]['book']
    ref,_=covers.reference(sc,people,book,covers.excluded_pages(scan_plan))
    check(ref and 'hair' in ref['tones'] and (ref==scan_plan.get('reference') or
          (scan_plan.get('standalone') and 'reference' not in scan_plan)))
    select=[]
    for key in ('cover','twin'):
        path=checked(ref[key],ROOT/'input')
        select.append(next(i for i in people.inputs if sc.rows[i]['book']==book
                         and sc.rows[i]['sha256']==ref[key]['sha256'] and sc.rows[i]['file']==path.relative_to(ROOT/'input').as_posix()))
    cover,twin=select
    ids,seq,rows,dists,faces=hb.chapter(sc,people,[cover,twin,*indices])
    links=cast.anchors(rows,dists)
    features=np.concatenate([f[:,0] for _,f in seq if len(f)],axis=0)
    check(len(features)==len(rows))
    exclude={ids.index(cover),ids.index(twin)}
    stamp=digest(fields/'setup.json')
    stop=lambda:(job/'STOP').exists() or (out/'STOP').exists()
    provider='DmlExecutionProvider' if gpu else 'CPUExecutionProvider'
    detector=None
    def load():
        nonlocal detector
        if detector is None:
            detector=semantic.session('skin',gpu)
            check(detector.get_providers()[0]==provider)
        return detector
    def subjects(i,rgb):
        positions=[j for j,h in enumerate(rows) if ids[h['page']]==i]
        heads=seq[ids.index(i)][0]['heads']
        records={}
        hb.observe(sc,i,rgb,heads,positions,fields,stamp,rows,records)
        return records,positions,heads
    reference=pixels(checked(ref['cover'],ROOT/'input'),'RGB')
    seen,_,_=subjects(cover,reference)
    if len(seen)!=1:
        print('No unambiguous colour portrait')
        return
    sheet=next(iter(seen.values()))
    portrait=next(iter(seen))
    x,y,r,b=sheet['rect']
    curve=light.cover_curve(reference[y:b,x:r],sheet['core'],ref['tones']['hair']['ab'])
    if not curve:
        print('Insufficient swatches for a cover curve')
        return
    setting=dict(schema=light.VERSION,scans=sc.signature,owners=people.key,fields=stamp,
        guides=digest(plans/'setup.json'),trial=entry(trial/'setup.json'),faces=faces,reference=ref,
        cover_fields=entry(fields/f'{cover:04d}.json'),curve=curve,backend=provider,tool=digest(Path(__file__)),
        code=[digest(Path(m.__file__)) for m in (light,cast,hair,hb,covers,semantic,partial_hair,cloth_colour)])
    out.mkdir(exist_ok=True)
    spec=out/'setup.json'
    if spec.is_file():
        check(read(spec)==setting)
    else:
        write(spec,setting)
    for i in indices:
        if stop():
            return
        path,meta,gray,guide,native=guided(job,trial,i)
        check(sc.rows[i]['sha256']==meta['source'] and guide['source']['file']=='input/'+sc.rows[i]['file'] and
              native['size']==sc.rows[i]['size'] and np.array_equal(pixels(gray,'L'),sc.image(i)))
        target=out/str(i)
        lock=target/'ready.json'
        image=pixels(path,'RGB')
        records,positions,heads=subjects(i,image)
        source=entry(fields/f'{i:04d}.json')
        if lock.is_file():
            known=read(lock)
            check(known['index']==i and known['setup']==digest(spec) and known['input']==entry(path)
                  and known['scan']==entry(gray) and known['fields']==source)
            checked(known['labels'],target)
            checked(known['tests'],target)
            checked(known['result'],target if known['new'] else trial)
            print('Reuse',i)
            continue
        check(not target.exists())
        parsed={positions[k['local']]:p for k,p in hb.evidence(fields,i,stamp,heads)}
        colour,labels,notes,tests=paint(sc,i,people,image,records,links,rows,dists,features,ref,
                                      exclude,curve,parsed,load,stop,sheet,portrait)
        write_result(target,i,spec,path,gray,source,colour,labels,notes,tests)


def write_result(target,i,spec,path,gray,source,colour,labels,notes,tests):
    stage=target.parent/('.partial-'+uuid.uuid4().hex)
    stage.mkdir(exist_ok=False)
    active=bool(labels.any())
    def kept(name):
        return dict(file=(target/name).relative_to(ROOT).as_posix(),sha256=digest(stage/name))
    with (stage/'tests.npz').open('xb') as f:
        np.savez_compressed(f,**tests)
    save_picture(stage/'changes.png',labels)
    if active:
        save_picture(stage/'colour.png',colour)
    write(stage/'ready.json',dict(index=i,setup=digest(spec),input=entry(path),scan=entry(gray),new=active,
          fields=source,tests=kept('tests.npz'),labels=kept('changes.png'),notes=notes,
          result=kept('colour.png') if active else entry(path)))
    check(not target.exists())
    stage.rename(target)
    print(i,int((labels>0).sum()),[r['reason'] for r in notes],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('job','maps','people','fields','plans','trial','output'):
        cli.add_argument(name,type=Path)
    cli.add_argument('indices',nargs='+',type=int)
    cli.add_argument('--gpu',action='store_true')
    args=cli.parse_args()
    base=local(ROOT/'Logs',args.job)
    sc=Scans(local(base,args.maps))
    owners=Owners(sc,local(base,args.people))
    with local_gpu_job(ROOT) if args.gpu else nullcontext():
        run(base,sc,owners,*(local(base,d) for d in (args.fields,args.plans,args.trial,args.output)),args.indices,args.gpu)
