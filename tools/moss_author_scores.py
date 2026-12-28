"""Paired, pixel-grid evaluation of stored MOSS inference. No registration or auto correction."""
from pathlib import Path
import argparse
import sys
import json
import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import digest,local
from mip.moss_light import line_check
from moss_author_set import checked,read


def require(test):
    if not test:
        raise ValueError('Unmatched page, size or study receipt')


def pixels(path,mode):
    with Image.open(path) as im:
        require(im.mode==mode)
        return np.array(im)


def lab(rgb):
    return cv2.cvtColor(rgb.astype('f')*(1/255),cv2.COLOR_RGB2LAB)


def average(values):
    return round(float(np.mean(values)),5) if values.size else None


def metrics(gray,output,truth=None):
    """Report coverage and line retention separately. Saturation is not correctness."""
    require(output.shape==(*gray.shape,3))
    original=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
    y=cv2.cvtColor(output,cv2.COLOR_RGB2GRAY)
    n,k=line_check(gray.astype('f'),original,output)
    paper=(gray>246)&(cv2.erode(gray,np.ones((7,7),np.uint8))>242)
    art=(gray>30)&(gray<238)
    colour=lab(output)
    c=np.linalg.norm(colour[:,:,1:],axis=-1)
    src_edges=cv2.Canny(cv2.GaussianBlur(gray,(5,5),1),45,105)>0
    out_edges=cv2.Canny(cv2.GaussianBlur(y,(5,5),1),45,105)
    near=cv2.dilate(out_edges,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0
    data=dict(edges=n,retained=k,stroke_pct=round(100*k/max(1,n),4),
              nearby_pct=average(100.*near[src_edges]),chroma=average(c[art]),
              low_chroma_pct=average(100.*(c[art]<5)),paper_tint_pct=average(100.*(c[paper]>10)),
              luma_error=average(np.abs(gray.astype('f')-y)))
    if truth is not None:
        require(truth.shape==output.shape)
        target=lab(truth)
        mask=(target[:,:,0]>12)&(target[:,:,0]<95)
        t=np.linalg.norm(target[:,:,1:],axis=2)
        delta=colour-target
        data.update(de76=average(np.linalg.norm(delta,axis=2)[mask]),
                    ab_error=average(np.linalg.norm(delta[:,:,1:],axis=2)[mask]),
                    chroma_error=average(np.abs(c-t)[mask]),truth_chroma=average(t[mask]),
                    output_chroma=average(c[mask]),light_error=average(np.abs(delta[:,:,0])[mask]),
                    missed_pct=average(100.*(c[t>12]<5)))
    return data


def verified(folder,i,scan):
    mark=read(folder/str(i)/'accepted.json')
    file=folder/str(i)/'raw.png'
    require(mark['index']==i and mark['setup']==digest(folder/'setup.json') and
            mark['scan']==scan['sha256'] and mark['raw']==digest(file))
    return file,mark


def examples(job,after,control=None,partial=False):
    new=local(job/'render',after)
    setup=read(new/'setup.json')
    dataset=read(job/'set.json')
    require(setup['data']==digest(job/'set.json') and setup['proof'])
    full=setup['group'] in ('pages','archive')
    if full:
        selected=dataset['candidates' if setup['group']=='archive' else 'selection']
        require(control is None and setup['indices']==list(range(len(selected))))
    else:
        old=local(job/'render',control)
        old_setup=read(old/'setup.json')
        require(old_setup['data']==setup['data'] and old_setup['group']==setup['group'] and
                old_setup['proof'] is None and old_setup['indices']==setup['indices'])
    for i in setup['indices']:
        if partial and not (new/str(i)/'accepted.json').is_file():
            continue
        if full:
            row=selected[i]
            ref=checked(row['raw'],ROOT/'Logs')
            mark=read(checked(row['proof'],ROOT/'Logs'))
            require(mark['sha256']==row['raw']['sha256'] and mark['source']==row['scan']['sha256'])
            labels=dict(book=row['book'],name=row['name'],frames=row['frames'],score=row['score'])
            target=None
        else:
            row=dataset['pairs'][i]
            require(row['group']==setup['group'])
            ref,_=verified(old,i,row['scan'])
            target=checked(row['target'],job)
            labels=dict(book=setup['group'],name=Path(row['source']['file']).stem,mode=row['mode'])
        scan=checked(row['scan'],ROOT/'Logs')
        trial,receipt=verified(new,i,row['scan'])
        yield i,labels,scan,ref,trial,target,receipt


def score(job,after,control=None,partial=False):
    rows=[]
    for i,labels,scan,ref,trial,target,receipt in examples(job,after,control,partial):
        image=pixels(scan,'L')
        truth=pixels(target,'RGB') if target else None
        before=pixels(ref,'RGB')
        result=pixels(trial,'RGB')
        old=metrics(image,before,truth)
        new=metrics(image,result,truth)
        rows.append(dict(index=i,label=labels,size=list(image.shape[::-1]),before=old,after=new,
                         diff_pct=average(100.*np.any(before!=result,axis=2)),elapsed=receipt['elapsed'],
                         peak=receipt['peak'],preview_sha=digest(ref),adapted_sha=digest(trial)))
    require(len(rows)>0)
    return rows


def summary(rows):
    return {key:[round(float(np.mean([r[name][key] for r in rows])),4) for name in ('before','after')]
            for key in rows[0]['before'] if all(r[a][key] is not None for r in rows for a in ('before','after'))}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('after',type=Path)
    cli.add_argument('--control',type=Path)
    cli.add_argument('--partial',action='store_true')
    opt=cli.parse_args()
    folder=local(ROOT/'Logs',opt.job)
    rows=score(folder,opt.after,opt.control,opt.partial)
    totals=summary(rows)
    print('row | directed stroke % | chroma | Lab ab | DE76 | missed %')
    for r in rows:
        print(r['index'],r['label']['name'],' '.join(
             f"{r['before'][key]:.2f}/{r['after'][key]:.2f}" for key in
             ('stroke_pct','chroma','ab_error','de76','missed_pct') if r['before'].get(key) is not None))
    print(totals)
    if not opt.partial:
        path=local(folder/'render',opt.after)/'scores.json'
        data=dict(rows=rows,means=totals,code=digest(Path(__file__)))
        if path.exists():
            require(read(path)==data)
        else:
            with path.open('x') as out:
                json.dump(data,out,indent=2,allow_nan=False)
