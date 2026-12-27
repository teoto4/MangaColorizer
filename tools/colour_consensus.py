"""One offline panel-level experiment. No generators, learned identities or file-name rules."""
import argparse
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from colour_trial import read,save,check,entry
from score_colour_trial import rgb
from mip import moss_direct
from mip.runtime import local,digest
import layout


def temperature(g, raw, rect):
    """Signed red minus blue on non-paper, non-ink samples. It is not a skin classifier."""
    x,y,r,b=rect
    p=raw[y:b,x:r]
    scan=g[y:b,x:r]
    valid=(scan>48)&(scan<248)
    if int(valid.sum())<256:
        return None
    samples=p[valid].astype(np.int16)
    return float(np.median(samples[:,0]-samples[:,2]))


def opposition(primary, prior, votes):
    if len(votes)<2 or any(x is None or not np.isfinite(x) or abs(x)<12 for x in (primary,prior,*votes)):
        return False
    return primary*prior<0 and all(prior*v>0 for v in votes)


def frame(g, rect):
    """Snap a proposal to four continuous ink edges. Reject open or ambiguous frames."""
    x,y,r,b=rect
    h,w=g.shape
    if not (0<=x<r<=w and 0<=y<b<=h) or min(r-x,b-y)<48:
        return None
    sx,sy=max(5,(r-x)//12),max(5,(b-y)//12)
    ink=g<=32
    def snap(edges, center, reach):
        a,b=max(0,center-reach),min(len(edges),center+reach+1)
        hits=np.flatnonzero(edges[a:b])+a
        if not len(hits) or np.any(np.diff(hits)>1):
            return None
        return int(hits[len(hits)//2])
    horizontal=np.all(ink[:,x+sx:r-sx],axis=1)
    top=snap(horizontal,y,sy)
    bottom=snap(horizontal,b-1,sy)
    if top is None or bottom is None or bottom-top<48:
        return None
    vertical=np.all(ink[top:bottom+1],axis=0)
    left=snap(vertical,x,sx)
    right=snap(vertical,r-1,sx)
    if left is None or right is None or right-left<48:
        return None
    if not np.all(ink[[top,bottom],left:right+1]):
        return None
    return (left,top,right+1,bottom+1)


def substitute(gray, main, other, rect):
    x,y,r,b=rect
    border=np.zeros(gray.shape,bool)
    border[[y,b-1],x:r]=True
    border[y:b,[x,r-1]]=True
    if not np.all(gray[border]<=32) or not np.array_equal(main[border],other[border]):
        raise ValueError('Incompatible ink boundary')
    out=main.copy()
    out[y:b,x:r]=other[y:b,x:r]
    return out


def evaluate(row, dest):
    scan=rgb(row['scan'])[:,:,0].copy()
    methods=row['variants']
    first='native' if 'native' in methods else 'moss'
    keys=list(dict.fromkeys([first,'moss','unet','light']))
    signals={k:cv2.resize(rgb(methods[k]['raw']),scan.shape[::-1],interpolation=cv2.INTER_CUBIC) for k in keys}
    before=rgb(methods[first]['final'])
    prior=rgb(methods['moss']['final'])
    candidate=before.copy()
    affected=np.zeros(scan.shape,bool)
    records=[]
    for rect in row['panels']:
        obs={k:temperature(scan,img,rect) for k,img in signals.items()}
        votes=[obs['unet'],obs['light']]
        alert=opposition(obs[first],obs['moss'],votes) if first!='moss' else False
        rec=dict(area=rect,temperature=obs,opposition=alert)
        records.append(rec)
        if not alert:
            continue
        inner=frame(scan,rect)
        if inner is None:
            continue
        inside={k:temperature(scan,img,inner) for k,img in signals.items()}
        if not opposition(inside[first],inside['moss'],[inside['unet'],inside['light']]):
            continue
        x,y,r,b=inner
        if affected[y:b,x:r].any():
            continue
        candidate=substitute(scan,candidate,prior,inner)
        affected[y:b,x:r]=True
        rec.update(frame=inner,inside=inside)
    diff=np.any(candidate!=before,axis=2)
    check(not np.any(diff & ~affected))
    record=dict(name=row['name'],base=first,regions=records,changed=int(diff.sum()),outside=int((diff & ~affected).sum()))
    if diff.any():
        lock,_=moss_direct.paper(scan,layout.layout(scan),ROOT,lambda:False)
        panels=[dict(id=str(n),rect=box) for n,box in enumerate(row['panels'])]
        record['checks']=moss_direct.audit(scan,cv2.cvtColor(scan,cv2.COLOR_GRAY2RGB),candidate,lock,panels)
        check(all(p['passed'] for p in record['checks']))
        with dest.open('xb') as f:
            Image.fromarray(candidate).save(f,format='PNG')
        record['file']=entry(dest)
    return record


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('scores',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    cv2.setNumThreads(5)
    scores=local(ROOT/'Result',args.scores)
    dest=local(ROOT/'Result',args.output)
    dest.mkdir(parents=True,exist_ok=False)
    report=read(scores)
    check(report['compositor']==digest(Path(moss_direct.__file__)))
    result=[]
    for i,row in enumerate(report['rows'],1):
        res=evaluate(row,dest/f'{i:02}.png')
        print(row['name'],res['changed'],res['outside'],flush=True)
        result.append(res)
    save(dest/'decision.json',dict(scores=digest(scores),code=digest(Path(__file__)),rows=result))


if __name__=='__main__':
    main()
