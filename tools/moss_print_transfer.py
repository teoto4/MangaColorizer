"""Transfer and evaluate a print-only palette on a fixed rendering in the same study."""
from pathlib import Path
import argparse
import os
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
os.environ['OPENBLAS_NUM_THREADS']='4'
import cv2
import numpy as np
from PIL import Image
from mip import cloth_pigment as pg,cloth_colour,cloth_tones,cloth_raster,moss_light
from mip.runtime import local,digest
from mip.wardrobe import check
from moss_author_set import entry,checked,read,write
from moss_author_scores import pixels,metrics,verified
from moss_complexion_review import edges


def evidence(job,spec,i):
    row=spec['pairs'][i]
    split=row['group']
    place=job/('prints-'+split)
    fields=read(place/f'{i}.json')
    policy=fields['spec']
    record=row['target'] if split=='train' else row['scan']
    check(fields['index']==i and fields['source']==record and fields['mode']==split and
          policy['data']==digest(job/'set.json') and
          policy['worker']==digest(ROOT/'tools/moss_print_features.py') and
          policy['engine']==digest(ROOT/'tools/moss_cloth_maps.py'))
    checked(policy['profile'],ROOT/'models')
    file=checked(fields['output'],place)
    with np.load(file,allow_pickle=False) as arrays:
        return arrays['tokens'].astype('f'),arrays['scores'].astype('f'),policy


def library(job,spec):
    check(spec['schema']=='moss-print-pairs-1')
    training={r['sha256']:[]for r in spec['split']['train']}
    separate={r['sha256']for name in ('validation','test')for r in spec['split'][name]}
    check(not separate.intersection(training))
    policy=None
    for i,rec in enumerate(spec['pairs']):
        if rec['group']!='train':
            continue
        tokens,scores,rule=evidence(job,spec,i)
        check(policy is None or rule==policy)
        policy=rule
        obs=pg.observe(pixels(checked(rec['target'],job/'pairs'),'RGB'),tokens,scores)
        training[rec['source']['sha256']].append(obs)
    # One vote per print, even though each supplied two non-overlapping views.
    samples=[]
    for group in training.values():
        check(len(group)==2)
        samples.append(tuple(np.concatenate(v) for v in zip(*[x[:3]for x in group]))+
                       (np.mean([x[3]for x in group],axis=0),))
    return pg.assemble(samples),policy


def transfer(gray,image,tokens,scores,model,method):
    check(image.shape==gray.shape+(3,))
    field=pg.neighbours(model,tokens)
    dark=(gray<24)|(gray>=244)
    if method=='print':
        return pg.grade(gray,image,image,scores,field,model['curves'],dark,np.zeros(gray.shape,'f'))[0]
    check(method in ('match','balanced'))
    lab=cloth_colour.linear_lab(image)
    l,a,b=cv2.split(lab)
    active=(~dark)&(l>10)&(l<96)
    if not active.any():
        return image.copy()
    samples,_,_=pg.interpolate(field,l,active)
    current=lab[active,1:]
    # Use both the spread across reference pages and the print chroma.
    # A scattered vote must not force a new hue onto an object.
    shift=samples[:,:2]-current
    d=np.linalg.norm(shift,axis=1)
    trust=pg.unit(samples[:,3]*1.3)
    change=shift*(.65*trust*np.minimum(1,19/np.maximum(d,.1)))[:,None]
    if method=='balanced':
        # Preserve the hue correction, but keep the vividness of a confident MOSS pigment.
        original=np.linalg.norm(current,axis=1)
        candidate=current+change
        length=np.linalg.norm(candidate,axis=1)
        reliable=pg.unit((samples[:,2]-3)/8)
        floor=original*(.83+.14*reliable)
        floor=np.minimum(floor,original*.78+samples[:,2]*.32)
        floor=np.minimum(floor,np.maximum(original*.79,6.5))
        floor=np.maximum(floor,np.minimum(original,6.))
        restore=np.maximum(floor-length,0)
        # Below the neutral threshold there is no reliable direction in the average.
        safe=pg.unit((length-2)/4)
        axis=candidate*(safe/np.maximum(length,.1))[:,None]
        axis+=current*((1-safe)/np.maximum(original,.1))[:,None]
        change+=axis*restore[:,None]
    effect=np.zeros_like(lab[:,:,1:])
    effect[active]=change
    smooth=cv2.GaussianBlur(effect,(0,0),1.2)
    strength=pg.unit(cv2.distanceTransform(np.uint8(active),cv2.DIST_L2,3)/4)
    out=image.copy()
    target=current+smooth[active]*strength[active,None]
    out[active]=cloth_raster._project(image[active],target)
    return cloth_tones.seams(image,out)[0]


def run(job,render,method):
    cv2.setNumThreads(3)
    spec=read(job/'set.json')
    directory=local(job/'render',render)
    setup=read(directory/'setup.json')
    check(setup['data']==digest(job/'set.json') and setup['group'] in ('validation','test'))
    model,policy=library(job,spec)
    dest=local(directory,Path(method))
    dest.mkdir(exist_ok=False)
    result=[]
    for i in setup['indices']:
        rec=spec['pairs'][i]
        check(rec['group']==setup['group'])
        src,receipt=verified(directory,i,rec['scan'])
        raw=pixels(src,'RGB')
        gray=pixels(checked(rec['scan'],job/'pairs'),'L')
        t,s,rule=evidence(job,spec,i)
        check(rule==policy)
        out=transfer(gray,raw,t,s,model,method)
        check(np.array_equal(moss_light.luma(raw),moss_light.luma(out)) and edges(raw,out)==0)
        file=dest/(str(i)+'.png')
        with file.open('xb') as f:
            Image.fromarray(out).save(f,format='PNG')
        result.append(dict(index=i,input=entry(src),final=entry(file)))
    # All predictions are saved before we reveal any held-out colours.
    for row in result:
        rec=spec['pairs'][row['index']]
        gray=pixels(checked(rec['scan'],job/'pairs'),'L')
        truth=pixels(checked(rec['target'],job/'pairs'),'RGB')
        row['stats']=metrics(gray,pixels(checked(row['final'],dest),'RGB'),truth)
    scores={key:round(float(np.mean([r['stats'][key]for r in result])),5)
            for key in ('stroke_pct','ab_error','de76','chroma_error','output_chroma','truth_chroma','missed_pct')}
    write(dest/'scores.json',dict(version=entry(Path(__file__)),algorithm=entry(Path(pg.__file__)),method=method,
        visual=policy,renderer=entry(directory/'setup.json'),outputs=result,means=scores))
    print(method,scores,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('render',type=Path)
    cli.add_argument('method',choices=('print','match','balanced'))
    args=cli.parse_args()
    run(local(ROOT/'Logs',args.job),args.render,args.method)
