"""Create larger native MOSS training views. Keep earlier holdouts byte-identical."""
import argparse
from pathlib import Path
import sys
import shutil
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
import cv2
from mip import cloth_colour as col,wardrobe as w
from mip.runtime import local,digest
import moss_author_set as base
from moss_author_set import entry,checked,read,write
from moss_cloth_audit import Scans

VERSION='moss-context-samples-1'


def colour_hints(gray,rgb,kind,seed):
    """Sparse, weak, low-pass hints learned from training images only, with dropout.

    No edge, brightness or exact RGB from a target can be passed as a hint. In
    validation and test we use only the already frozen monochrome inputs.
    """
    check=gray.shape==kind.shape and gray.shape==rgb.shape[:2]
    w.check(check)
    rng=np.random.default_rng(seed)
    h,width=gray.shape
    L,a,b=cv2.split(col.linear_lab(rgb))
    valid=(L>18)&(L<96)
    seen=np.zeros_like(gray,'f')
    hints=np.zeros((*gray.shape,2),'f')
    scale=int(rng.choice([59,91,127]))
    size=(round(width/scale),round(h/scale))
    for k in rng.permutation([1,2,3]):
        mask=(kind==k)&valid
        if mask.sum()<.004*gray.size or (k!=3 and rng.random()<.13):
            continue
        def pool(x):
            return cv2.resize(x.astype('f'),size,interpolation=cv2.INTER_AREA)
        count=pool(mask)
        pool_ab=np.stack([pool(c*mask) for c in (a,b)],-1)/np.maximum(count[:,:,None],.04)
        pool_ab+=rng.normal(0,1.4,size=(1,1,2))
        value=cv2.resize(pool_ab,(width,h))
        r=float(rng.uniform(.16,.42) if k==3 else rng.uniform(.10,.29))
        dropout=(rng.random(count.shape)>.13).astype('f')
        confidence=cv2.resize(np.clip((count-.055)/.38,0,1)*dropout,(width,h))
        hints[mask]=value[mask].clip(-23,23)
        seen[mask]=r*confidence[mask]
    seen*=np.clip((gray.astype('f')-40)/54,0,1)
    return col.condition(gray,hints,seen)


def candidates(shape,width,height):
    w1,h1=shape
    w.check(w1<=width and h1<=height and w1%16==0 and h1%16==0)
    return [(round((width-w1)*x),round((height-h1)*y),w1,h1)
            for x in (.04,.28,.5,.75,.96) for y in (.02,.21,.42,.6,.81,.98)]


def box_slice(box):
    x,y,a,b=box
    return np.s_[y:y+b,x:x+a]


def views(label):
    """Preserve scene context, expose contrasting materials, avoid near-duplicate crops."""
    h,width=label.shape
    taken=[]
    for shape,focus in [((768,768),3),((800,720),2),((640,912),1),((704,832),0),((944,624),3)]:
        def score(box):
            l,t,x,y=box
            ratio=np.bincount(label[box_slice(box)].flatten(),minlength=4)/float(x*y)
            rare=ratio[focus] if focus else min(ratio[1],ratio[2]+ratio[3])*1.5
            busy=.42*np.sqrt(min(ratio[1],ratio[3]))+.14*np.sqrt(ratio[2])
            overlap=max((max(0,min(l+x,i+a)-max(l,i))*max(0,min(t+y,j+b)-max(j,t))/
                         min(a*b,x*y) for i,j,a,b in taken),default=0.)
            return float(.48*np.sqrt(rare)+busy-.66*overlap**2)
        box=max(candidates(shape,width,h),key=score)
        taken.append(box)
    return taken


def targets(rgb):
    lab=col.linear_lab(rgb)
    h,wid=lab.shape[:2]
    w.check(h%16==0 and wid%16==0)
    return np.ascontiguousarray(lab.reshape(h//16,16,wid//16,16,3).mean(axis=(1,3)).transpose(2,0,1))


def weight_map(rgb,kind):
    """Reduce imbalance without letting a handful of mislabeled pixels dominate a step."""
    h,width=kind.shape
    risk=np.ones((h,width),'f')
    risk[kind==3]=1.64
    risk[kind==2]=1.22
    risk[(kind==0)&(np.ptp(rgb,axis=-1)<5)]=.8
    return risk.reshape(h//16,16,width//16,16).mean(axis=(1,3))


def training(root,scans,meta,seed):
    modes=('screen','paper','gray','ink','screen')
    pairs=[]
    matrices={}
    for i,rec in enumerate(meta['split']['train']):
        file=checked(rec,ROOT/'input')
        index=scans.ids[file.relative_to(ROOT/'input').as_posix()]
        w.check(scans.rows[index]['sha256']==rec['sha256'])
        with Image.open(file) as im:
            rgb=np.asarray(im.convert('RGB'))
        g=scans.image(index)
        w.check(g.shape==rgb.shape[:2])
        labels,_=col.cm.choose(col.components(g,scans.field(index)[1])[0],.125)
        for j,box in enumerate(views(labels)):
            n=len(pairs)
            out=root/'pairs'/f'train-{i:02d}-{j}'
            out.mkdir(parents=True,exist_ok=False)
            area=box_slice(box)
            target=rgb[area].copy()
            kind=labels[area]
            mode=modes[(j+2*i)%5]
            gray=base.grayscale(target,mode)
            use=(j+i)%5 not in (1,3)
            code=seed+i*17+j
            image=colour_hints(gray,target,kind,code) if use else gray
            Image.fromarray(image).save(out/'scan.png')
            Image.fromarray(target).save(out/'colour.png')
            matrices[f'w{n}']=weight_map(target,kind)
            matrices[str(n)]=targets(target)
            pairs.append(dict(group='train',page=i,source=rec,crop=list(box),mode=mode,cue=use,seed=code,
                              scan=entry(out/'scan.png'),target=entry(out/'colour.png'),
                              fractions=[round(float((kind==k).mean()),4) for k in range(4)]))
        if not i or (i+1)%4==0:
            print('Training views',len(pairs),flush=True)
    return pairs,matrices


def prepare(root,scans,parent,author,seed):
    start=time.monotonic()
    cv2.setNumThreads(3)
    study=parent/'set.json'
    w.check(digest(study)==digest(author/'set.json'))
    meta=read(study)
    base.check_split(meta['split'])
    root.mkdir(exist_ok=False,parents=True)
    pairs,labels=training(root,scans,meta,seed)
    for old,row in enumerate(meta['pairs']):
        group=row['group']
        if group=='train':
            continue
        w.check(group in ('validation','test') and row['source'] in meta['split'][group])
        # Exact byte copies, no new synthesis or reference sampling on controls.
        out=root/'pairs'/f'control-{old}'
        out.mkdir(exist_ok=False)
        new=dict(row,prior=old,cue=False)
        for key in ('scan','target'):
            path=checked(row[key],parent)
            shutil.copyfile(path,out/path.name)
            new[key]=entry(out/path.name)
            w.check(new[key]['sha256']==row[key]['sha256'])
        if group=='validation':
            with Image.open(out/'colour.png') as im:
                labels[str(len(pairs))]=targets(np.asarray(im.convert('RGB')))
        pairs.append(new)
    with (root/'target.npz').open('xb') as f:
        np.savez_compressed(f,**labels)
    proof=dict(version=VERSION,parent=entry(study),pinned=entry(author/'author.json'),scans=scans.signature,
               code=[digest(Path(__file__)),digest(Path(base.__file__)),digest(Path(col.__file__))],
               seed=seed,matrix=entry(root/'target.npz'),split=meta['split'],pairs=pairs)
    write(root/'set.json',proof)
    print('Locked',len(pairs),'pairs',len(meta['split']['train']),'training pages',
          round(time.monotonic()-start,1),'s',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('name',type=Path)
    cli.add_argument('maps',type=Path)
    cli.add_argument('parent',type=Path)
    cli.add_argument('author',type=Path)
    cli.add_argument('--seed',type=int,default=80137)
    opts=cli.parse_args()
    prepare(local(ROOT/'Logs',opts.name),Scans(local(ROOT/'Logs',opts.maps)),
            local(ROOT/'Logs',opts.parent),local(ROOT/'models/moss-author',opts.author),opts.seed)
