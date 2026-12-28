"""Gate upper garment hints before sampling using only the actual drawing and matched region IDs."""
import argparse
import os
from pathlib import Path
import sys

os.environ['OPENBLAS_NUM_THREADS']='4'
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
import cv2
from mip import cloth_torso as ts,cloth_colour as color,wardrobe
from mip.wardrobe import check
from mip.runtime import local,digest
from moss_author_set import entry,checked,read,write
from moss_author_scores import pixels
from moss_wardrobe_index import Owners,Scans
from moss_cloth_plan import save_picture
from moss_cover_plan import stamp


def arrange(gray,hint,labels,owner,figures,marked,records,cover,get_pose):
    """Regions can be removed or subdivided but can never expand the garment."""
    check(gray.shape==labels.shape==marked.shape==owner.shape and hint.shape==gray.shape+(3,)
          and labels.dtype==marked.dtype==gray.dtype==hint.dtype==np.uint8)
    check(len({r['key'] for r in records})==len(records) and len(records)<255)
    check(set(np.unique(marked))-{0}=={r['key'] for r in records} and not np.any(labels>3))
    people={}
    def kind(r):
        return r.get('material','cloth')
    for obs in records:
        person=obs['person']
        field=marked==obs['key']
        check(kind(obs) in ('hair','dark_hair','cloth','lining') and 0<person<=len(figures)
              and 0<obs['key']<255 and obs['pixels']==int(field.sum()) and np.all(owner[field]==person))
        if kind(obs) in ('cloth','lining'):
            check(np.all(labels[field]==3))
            people.setdefault(person,[]).append(obs)
    veto=np.zeros_like(gray,bool)
    middle=np.zeros_like(gray,bool)
    notes=[]
    for person,items in people.items():
        local=(owner==person)&(labels==3)
        if int(local.sum())<1100:
            continue
        rect=figures[person-1]['rect']
        poses=get_pose(person,rect)
        basis=ts.axis(rect,poses)
        block,note=ts.restrict(gray,local,basis)
        veto|=block
        inner=0
        if cover and any(kind(t)=='cloth' for t in items):
            core=ts.lining(gray,local&~block,basis,cover['tones'])
            # Never create new sampler islands. Relabel an existing region only.
            validated=np.isin(marked,[t['key'] for t in items if kind(t)=='cloth'])
            core&=validated
            if int(core.sum())>=1200:
                inner=int(core.sum())
                middle|=core
        notes.append(dict(person=person,axis=basis,measurement=note,lining=inner))
    corrected,tags=ts.filter_hints(gray,hint,labels,veto)
    output=np.zeros_like(marked)
    changes=[]
    def add(mask,obs):
        if not mask.any():
            return
        n=len(changes)+1
        check(n<255 and not output[mask].any())
        output[mask]=n
        changes.append(dict(obs,key=n,pixels=int(mask.sum())))
    for r in records:
        group=(marked==r['key'])&~veto
        add(group&~middle,r)
        active=group&middle
        if active.any():
            lining=cover['tones']['lining']['ab']
            add(active,dict(r,material='lining',ab=lining))
            corrected[active]=color.condition(gray[active,None],np.broadcast_to(
                np.float32(lining),(int(active.sum()),1,2)),np.full((int(active.sum()),1),.2,'f'))[:,0]
    check(not (veto&middle).any() and np.array_equal(output>0,(marked>0)&~veto)
          and np.array_equal(corrected[~(veto|middle)],hint[~(veto|middle)])
          and np.array_equal(corrected[gray<24],hint[gray<24]))
    return corrected,tags,output,changes,veto,middle,notes


def run(job,opts):
    cv2.setNumThreads(3)
    source=Scans(local(job,opts.maps))
    people=Owners(source,local(job,opts.owners))
    guides,controls,out,boxes=[local(job,n) for n in (opts.guides,opts.controls,opts.updated,opts.regions)]
    check(len({guides,controls,out,boxes})==4 and set(opts.indices)<=set(people.inputs)
          and len(set(opts.indices))==len(opts.indices))
    profile=read(guides/'setup.json')
    old=read(controls/'setup.json')
    origin=digest(guides/'setup.json')
    shared=digest(controls/'setup.json')
    check(profile['scans']==source.signature and people.key==profile['owners']==old['owners']
          and old['guide']==origin and old.get('reference')==profile.get('reference'))
    colour=profile.get('reference')
    if colour:
        for part in ('cover','twin'):
            checked(colour[part],ROOT/'input')
    edits=dict(version=ts.VERSION,guide=origin,controls=shared,pose=ts.pose.DIGEST,
               tool=digest(Path(__file__)),code=[digest(Path(m.__file__)) for m in
               (ts,ts.pose,ts.views,ts.cm,color)])
    new=stamp(out,dict(profile,extent=edits))
    adjusted=stamp(boxes,dict(old,guide=new,extent=edits))
    net=None
    stop=lambda:(job/'STOP').exists() or (out/'STOP').exists()
    for i in opts.indices:
        if stop():
            return
        src,ref,folder,regions=[p/str(i) for p in (guides,controls,out,boxes)]
        old_image=read(src/'guide.json')
        record=read(ref/'regions.json')
        check(old_image['index']==record['index']==i and old_image['setup']==origin and
              old_image['source']['sha256']==source.rows[i]['sha256'] and
              old_image['source']['file']=='input/'+source.rows[i]['file'] and
              record['spec']==shared and record['input']==digest(src/'guide.json'))
        checked(old_image['source'],ROOT/'input')
        scan=pixels(checked(old_image['scan'],src),'L')
        check(np.array_equal(scan,source.image(i)))
        labels=pixels(checked(old_image['mask'],src),'L')
        hint=pixels(checked(old_image['hint'],src),'RGB')
        marked=pixels(checked(record['regions'],ref),'L')
        receipt=digest(ref/'regions.json')
        if (regions/'regions.json').is_file():
            frozen=read(regions/'regions.json')
            image=read(folder/'guide.json')
            check(image['setup']==new and image['index']==i and image['source']==old_image['source'] and
                  image['extent']['previous']==record['input'] and frozen['spec']==adjusted and
                  frozen['input']==digest(folder/'guide.json') and frozen['before']==receipt)
            checked(frozen['regions'],regions)
            for k in ('hint','mask','scan'):
                checked(image[k],folder)
            for k in ('poses','veto','lining'):
                checked(image['extent'][k],folder)
            print(i,'Reuse',flush=True)
            continue
        meta,people_grid,_=people.load(i)
        owner=cv2.resize(people_grid,scan.shape[::-1],interpolation=cv2.INTER_NEAREST_EXACT)
        observations={}
        def get_pose(person,rect):
            nonlocal net
            if net is None:
                net=ts.load(ROOT)
            array=ts.estimate(net,scan,rect,stop)
            observations[str(person)]=array
            return array
        info=arrange(scan,hint,labels,owner,meta['figures'],marked,record['targets'],colour,get_pose)
        result,tags,mask,targets,veto,inner,notes=info
        folder.mkdir(exist_ok=False)
        path=folder/'poses.npz'
        with path.open('xb') as f:
            np.savez_compressed(f,**observations)
        touched=int(np.any(hint!=result,axis=2).sum())
        extent=dict(previous=record['input'],observations=notes,poses=entry(path),affected=touched,
                    veto=save_picture(folder/'veto.png',veto.astype('uint8')),
                    lining=save_picture(folder/'lining.png',inner.astype('uint8')))
        coverage={wardrobe.LABELS[k]:int(np.count_nonzero((tags==k)&np.any(result!=scan[:,:,None],axis=2)))
                  for k in (1,2,3)}
        image=dict(old_image,setup=new,extent=extent,scan=save_picture(folder/'scan.png',scan),
                   mask=save_picture(folder/'labels.png',tags),hint=save_picture(folder/'hint.png',result),
                   coverage=coverage)
        write(folder/'guide.json',image)
        regions.mkdir(exist_ok=False)
        kept=save_picture(regions/'regions.png',mask)
        write(regions/'regions.json',dict(record,spec=adjusted,input=digest(folder/'guide.json'),
              regions=kept,targets=targets,before=receipt))
        print(i,'removed',int(veto.sum()),'inner',int(inner.sum()),'targets',len(targets),'hints',touched,
              'controls',int(np.count_nonzero((mask>0)!=(marked>0))),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('job','maps','owners','guides','controls','updated','regions'):
        cli.add_argument(name,type=Path)
    cli.add_argument('indices',nargs='+',type=int)
    args=cli.parse_args()
    run(local(ROOT/'Logs',args.job),args)
