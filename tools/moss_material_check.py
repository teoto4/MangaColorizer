"""Audit material votes against original-only marks. Does not read generated images."""
import argparse
import os
from pathlib import Path
import sys
import time

os.environ['OPENBLAS_NUM_THREADS']='4'
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from moss_material_fit import read,save,ms,np,w,local,digest,Image
from mip import material_review as review
from mip.runtime import fingerprint


def load_observation(origin,index,row,field,target):
    contract=read(origin/'setup.json')
    w.check(contract['schema']=='moss-material-observations-1' and
            contract['rules']==digest(ROOT/'engine/mip/material_review.py') and
            contract['geometry']==digest(ROOT/'engine/mip/cloth_memory.py') and
            contract['base']==digest(ROOT/'engine/mip/cloth_colour.py') and
            contract['code']==digest(ROOT/'tools/moss_material_observe.py'))
    info=read(field.with_suffix('.json'))
    w.check(info['index']==index and info['map']==digest(field) and info['plan']==contract['archive'])
    contract_id=fingerprint(contract)
    manifest=read(target.with_suffix('.json'))
    w.check(manifest['inputs']==dict(contract=contract_id,source=row['sha256'],index=index,baseline=info['map'])
            and manifest['sha256']==digest(target))
    with np.load(target,allow_pickle=False) as detail:
        votes=detail['detail']
        w.check(votes.shape==ms.grid_size(row['size'])[::-1]+(4,) and np.isfinite(votes).all())
    with np.load(field,allow_pickle=False) as grid:
        return grid['scores'],votes


def evaluate(current,proposed,y):
    return dict(raw=ms.trials(y,current,proposed),guard=ms.trials(y,current,review.protected(current,proposed)),
                policy=review.policy(y,current,proposed))


def audit(origin,records,scans,profile,refs,output):
    info=read(origin/'setup.json')
    w.check(info['profile']==digest(profile/'frozen.json') and
            info['archive']==digest(scans/'plan.json') and not output.exists())
    archive=read(scans/'plan.json')
    frozen=read(profile/'frozen.json')
    plan=read(records)
    w.check(plan['version']==1 and plan['receipt']==digest(origin/'setup.json'))
    cv=review.cv2
    cv.setNumThreads(3)
    start=time.monotonic()
    excluded=set(frozen['keys'])
    for p in refs:
        excluded.update(r['source']['sha256'] for r in read(p)['items'])
    seen=set()
    pages={}
    per_book={}
    for rec in plan['items']:
        i=rec['index']
        w.check(isinstance(i,int) and 0<=i<len(archive['inputs']))
        row=archive['inputs'][i]
        w.check(row['sha256']==rec['sha256'] and row['sha256'] not in excluded
                and row['sha256'] not in seen and rec['id'] not in pages)
        src=local(ROOT/'input',Path(row['file']))
        w.check(digest(src)==row['sha256'])
        with Image.open(src)as img:
            w.check(list(img.size)==row['size'] and getattr(img,'n_frames',1)==1)
            g=np.asarray(img.convert('RGB').convert('L'))
        seen.add(row['sha256'])
        points,_=w.flatten([dict(group='test',marks=rec['marks'])])
        x,y,truth=points[:,1:].T
        w.check(len(set(zip(x,y)))==len(x) and np.all((x>=0)&(x<g.shape[1])&(y>=0)&(y<g.shape[0])))
        a,b=load_observation(origin,i,row,scans/f'{i:04}.npz',origin/f'{i:04}.npz')
        votes,local_votes,_,_=review.preview(g,a,b)
        current=votes[y,x]
        candidate=local_votes[y,x]
        del votes,local_votes
        per_book.setdefault(row['book'],[]).append((current,candidate,truth))
        pages[rec['id']]=evaluate(current,candidate,truth)
    def aggregate(runs):
        return evaluate(*(np.concatenate(column) for column in zip(*runs)))
    books={k:aggregate(v) for k,v in per_book.items()}
    combined=aggregate([v for rows in per_book.values() for v in rows])
    summary=dict(schema=review.VERSION,records=digest(records),program=digest(Path(__file__)),
                 excluded=[digest(p) for p in refs],frozen=info['profile'],
                 seconds=round(time.monotonic()-start,2),summary=combined,books=books,pages=pages)
    save(output,summary)
    for k,item in list(books.items())+[('Overall',combined)]:
        print(k,[(z['correct'],z['swaps'])for z in (item['raw']['baseline'],item['raw']['candidate'],
                                                   item['guard']['candidate'])],item['policy'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    for item in ('observations','records','maps','profile','report'):
        cli.add_argument(item,type=Path)
    cli.add_argument('earlier',nargs='+',type=Path)
    args=cli.parse_args()
    base=local(ROOT/'Logs',args.job)
    audit(local(base,args.observations),local(base,args.records),local(base,args.maps),local(base,args.profile),
          [local(base,p) for p in args.earlier],local(base,args.report))
