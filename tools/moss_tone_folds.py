"""Four folds by training print, using only existing latent observations. This tests the readout, not the LoRA."""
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
from mip.runtime import digest,local
from mip import cloth_colour as colour,cloth_tones as tones,cloth_contracts
from mip.wardrobe import check
from moss_author_set import entry,read,checked
from moss_book_flow import ADAPTER,immutable
from moss_wardrobe_index import Scans
import moss_author_tones as fit


def predict(field,grid,light):
    """Match the cheap diagnostic's every-fifth-pixel grid. Do not construct a production mask here."""
    check(len(grid)<32767 and grid.shape==(len(light),1,2))
    knots=np.float32(tones.LEVELS)
    value=np.stack([cv2.remap(field[:,:,j],grid,None,cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)[:,0]for j in range(len(knots))],axis=1)
    seg=np.clip(np.searchsorted(knots,light)-1,0,len(knots)-2)
    t=np.clip((light-knots[seg])/(knots[seg+1]-knots[seg]),0,1)[:,None]
    low=value[np.arange(len(seg)),seg]
    return low+t*(value[np.arange(len(seg)),seg+1]-low)


def sample(crop,rgb,truth,gray,tokens,size,model):
    x,y,w,h=crop
    check(rgb.shape==truth.shape==(h,w,3) and gray.shape==(h,w))
    stride=np.s_[2::5,2::5]
    original=colour.linear_lab(rgb[stride]).reshape(-1,3)
    target=colour.linear_lab(truth[stride]).reshape(-1,3)
    gray=gray[stride]
    height,width=tokens.shape[:2]
    ys,xs=np.indices(gray.shape,dtype='f')*5+2
    grid=np.stack([(xs+x+.5)*width/size[0]-.5,(ys+y+.5)*height/size[1]-.5],axis=2).reshape(-1,1,2)
    field=tones.maps(model,tokens)
    before=original[:,1:]
    after=tones.hues(before,predict(field,grid,original[:,0]))
    keep=((gray.ravel()>34)&(original[:,0]>15)&(original[:,0]<97)&(target[:,0]>10)&(target[:,0]<96))
    check(keep.any())
    norm=lambda m:float(np.linalg.norm(m[keep],axis=1).mean())
    return dict(pixels=int(keep.sum()),before=norm(before-target[:,1:]),after=norm(after-target[:,1:]),
                chroma=[norm(a)for a in (before,after,target[:,1:])])


def benchmark(job,maps,observed,states,output):
    cv2.setNumThreads(3)
    scans=Scans(maps)
    card=cloth_contracts.portable(ADAPTER)
    data=read(job/'set.json')
    config=read(observed/'setup.json')
    check(digest(job/'set.json')==card['source']==config['study'] and
          config['source']==digest(states/'setup.json') and config['adapter']['sha256']==card['adapter']
          and config['schema']=='moss-teacher-decode-1'
          and config['method']==digest(ROOT/'tools/moss_teacher_decode.py'))
    bank,inputs=fit.examples(ADAPTER,scans)
    ids=config['ids']
    lookup={data['pairs'][i]['source']['sha256']:i for i in ids}
    check(len(lookup)==len(ids) and set(lookup)==set(bank))
    rows=[]
    for fold in range(4):
        train={code:example for j,(code,example) in enumerate(bank.items())if j%4!=fold}
        model=tones.fit(list(train.values()))
        for code,i in lookup.items():
            if code in train:
                continue
            row=data['pairs'][i]
            previous=read(states/f'{i}.json')
            spec=read(observed/f'{i}.json')
            raw=observed/f'{i}.png'
            check(row['group']=='train' and spec['setup']==digest(observed/'setup.json') and
                  previous['setup']==config['source'] and spec['state']==previous['state']==digest(states/f'{i}.safetensors')
                  and spec['source']==previous['source']==code and spec['index']==previous['index']==i
                  and row['crop']==spec['crop'] and spec['raw']==digest(raw))
            path=checked(row['source'],ROOT/'input')
            number=scans.ids[path.relative_to(ROOT/'input').as_posix()]
            with Image.open(raw)as a,Image.open(checked(row['scan'],job))as g,Image.open(checked(row['target'],job))as b:
                rgb=np.asarray(a.convert('RGB'))
                gray=np.asarray(g.convert('L'))
                truth=np.asarray(b.convert('RGB'))
            with Image.open(path)as src:
                x,y,w,h=spec['crop']
                check(np.array_equal(truth,np.array(src.convert('RGB').crop((x,y,x+w,y+h)))))
                scores=sample(spec['crop'],rgb,truth,gray,scans.field(number)[0],src.size,model)
            rows.append(dict(fold=fold,index=i,proof=entry(observed/f'{i}.json'),scores=scores))
    check(sorted(r['index']for r in rows)==sorted(ids))
    avg=np.mean([[r['scores']['before'],r['scores']['after'],*r['scores']['chroma']]for r in rows],axis=0)
    note=dict(schema='moss-tone-folds-1',subset='training-only-raw-before-guards',
              code=[digest(p) for p in (Path(__file__),Path(tones.__file__),Path(fit.__file__))],
              observations=entry(observed/'setup.json'),training=inputs,rows=rows,means=avg.tolist(),
              improved=sum(r['scores']['after']<r['scores']['before'] for r in rows))
    immutable(output,note)
    print(note['improved'],'/',len(rows),avg.round(4))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('job','maps','observed','states','output'):
        cli.add_argument(key,type=Path)
    opt=cli.parse_args()
    base=local(ROOT/'Logs',opt.job)
    benchmark(base,local(ROOT/'Logs',opt.maps),local(base,opt.observed),
              local(base,opt.states),local(ROOT/'Logs',opt.output))
