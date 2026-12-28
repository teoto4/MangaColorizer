"""Detect repeated drawing across a print study's train/holdout boundary, using ink only."""
from pathlib import Path
import argparse
import sys
import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import local,digest
from mip.wardrobe import check
from moss_author_set import entry,checked,read,write

VERSION='moss-print-reuse-1'


def load_gray(spec):
    with Image.open(checked(spec,ROOT/'input'))as im:
        return np.asarray(im.convert('RGB').convert('L'))


def landmarks(gray):
    check(gray.ndim==2 and gray.dtype==np.uint8)
    scale=min(1.,1180/max(gray.shape))
    reduced=cv2.resize(cv2.GaussianBlur(gray,(0,0),1.25),None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    detector=cv2.SIFT_create(nfeatures=2000,contrastThreshold=.013,edgeThreshold=14)
    points,features=detector.detectAndCompute(reduced,None)
    return np.float32([p.pt for p in points]).reshape(-1,2)/scale,features


def mutual(one,other):
    bf=cv2.BFMatcher()
    def nearest(a,b):
        return {m.queryIdx:m.trainIdx for m,n in bf.knnMatch(a,b,k=2)if m.distance<.82*n.distance}
    if one is None or other is None or min(len(one),len(other))<2:
        return []
    back=nearest(other,one)
    return [(i,j)for i,j in nearest(one,other).items()if back.get(j)==i]


def overlap(query,sample,first=None,second=None):
    """Require a single plausible transform, spatial support and matching *signed* local edges."""
    p,a=landmarks(query)if first is None else first
    q,b=landmarks(sample)if second is None else second
    matches=mutual(a,b)
    if len(matches)<10:
        return
    pairs=np.asarray(matches)
    src=p[pairs[:,0]]
    tgt=q[pairs[:,1]]
    transform,mask=cv2.estimateAffinePartial2D(src,tgt,ransacReprojThreshold=4.5,maxIters=3000,confidence=.995)
    if transform is None or not .42<=np.linalg.norm(transform[0,:2])<=2.4:
        return
    selected=src[mask.ravel().astype(bool)]
    if len(selected)<10 or min(np.ptp(selected,axis=0))<max(56,min(query.shape)*.055):
        return
    hull=cv2.convexHull(np.rint(selected).astype('int32'))
    if cv2.contourArea(hull)<.003*query.size:
        return
    region=cv2.fillConvexPoly(np.zeros_like(query),hull,1)>0
    warped=cv2.warpAffine(sample,transform,query.shape[::-1],flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                          borderValue=255)
    def gradient(arr):
        smooth=cv2.GaussianBlur(arr.astype('f'),(0,0),1.3)
        return np.stack((cv2.Sobel(smooth,-1,1,0),cv2.Sobel(smooth,-1,0,1)),axis=2)
    u=gradient(query)
    v=gradient(warped)
    high=np.linalg.norm(u,axis=2)
    edge=region&(high>90)
    matched=edge&(np.linalg.norm(u-v,axis=2)<.55*high)
    fraction=float(matched.sum()/max(1,edge.sum()))
    if fraction<.24 or matched.sum()<650:
        return
    return dict(inliers=len(selected),box=list(cv2.boundingRect(hull)),
                aligned=int(matched.sum()),tested=int(edge.sum()),ratio=round(fraction,5),
                transform=transform.round(6).tolist())


def partition(study):
    train=study['split']['train']
    controls=study['split']['validation']+study['split']['test']
    check(train and controls and len(set(p['sha256']for p in train+controls))==len(train)+len(controls))
    bank=[(s,load_gray(s))for s in train]
    db=[(s,im,landmarks(im))for s,im in bank]
    results=[]
    for spec in controls:
        gray=load_gray(spec)
        current=landmarks(gray)
        reused=[]
        for source,image,keys in db:
            evidence=overlap(gray,image,current,keys)
            if evidence:
                reused.append(dict(source=source,evidence=evidence))
        results.append(dict(query=spec,reused=reused))
    return results


def assess(rows,tests):
    from moss_print_scores import decision
    specs=[x['query']for x in tests]
    check(len(specs)==len(rows)==len(set(s['sha256']for s in specs)) and
          all(sum(r['source']==s for r in rows)==1 for s in specs))
    usable=[r for r in rows if any(r['source']==s['query'] and not s['reused']for s in tests)]
    return dict(remaining=len(usable),scores=decision(usable) if usable else None)


def run(study,dest,report=None):
    cv2.setNumThreads(3)
    check(not dest.exists() and dest.suffix=='.json')
    details=partition(read(study))
    record=dict(schema=VERSION,program=entry(Path(__file__)),opencv=cv2.__version__,
                study=entry(study),results=details)
    if report:
        record.update(report=entry(report),restricted=assess(read(report)['pages'],details))
    write(dest,record)
    print('Suspected overlaps',sum(bool(r['reused'])for r in details),'of',len(details))
    print(dest)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study',type=Path,help='Study manifest relative to Logs')
    cli.add_argument('output',type=Path,help='New JSON relative to Logs')
    cli.add_argument('--report',type=Path,help='Optional whole-print scores file relative to Logs')
    args=cli.parse_args()
    base=ROOT/'Logs'
    run(local(base,args.study),local(base,args.output),local(base,args.report)if args.report else None)
