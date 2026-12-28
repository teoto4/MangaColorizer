"""Score registered whole-print controls, counting previously unexamined pixels separately."""
from pathlib import Path
import argparse
import os
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
os.environ['OPENBLAS_NUM_THREADS']='4'
import numpy as np
import cv2
from PIL import Image
from mip.runtime import digest,local,fingerprint
from mip import moss_light,cloth_tones,cloth_colour
from mip.wardrobe import check
from moss_author_set import entry,read,checked
from moss_author_scores import metrics,pixels,average
from moss_book_flow import immutable,lock,ADAPTER
from moss_complexion_review import edges
import moss_print_control as control
import moss_book_finish as finish

SCHEMA='moss-author-print-audit-1'
KEYS=('ab_error','de76','output_chroma','truth_chroma','missed_pct','chroma_error','light_error')
MATERIALS=('skin','cloth','hair','eye','blush','metal','other','paper')
LIMITS=dict(minimum_sources=5,maximum_page_regression=.3,minimum_chroma_ratio=.97,
            point_cutoff=2.,maximum_point_regression=8.,minimum_points=12)


def outside(shape,source,study):
    """Blank the UNION of every already exposed crop of this source, irrespective of transform."""
    mask=np.ones(shape,bool)
    h,w=shape
    hits=0
    for row in study['pairs']:
        if row['source']['sha256']!=source['sha256']:
            continue
        check(row['source']==source and row['group'] in ('validation','test'))
        x,y,a,b=row['crop']
        check(0<=x<x+a<=w and 0<=y<y+b<=h)
        mask[y:y+b,x:x+a]=False
        hits+=1
    check(hits and mask.any())
    return mask


def compare(target,lab,outer):
    light=target[:,:,0]
    region=outer&(light>12)&(light<95)
    c=np.linalg.norm(lab[:,:,1:],axis=-1)
    t=np.linalg.norm(target[:,:,1:],axis=-1)
    delta=lab[region]-target[region]
    check(region.any() and (outer&(t>12)).any())
    return dict(pixels=int(region.sum()),ab_error=average(np.linalg.norm(delta[:,1:],axis=1)),
                de76=average(np.linalg.norm(delta,axis=1)),output_chroma=average(c[region]),
                truth_chroma=average(t[region]),missed_pct=average(100.*(c[outer&(t>12)]<5)),
                chroma_error=average(np.abs(c-t)[region]),light_error=average(np.abs(delta[:,0])))


def windows(marks,mask):
    h,w=mask.shape
    seen=set()
    for x,y,kind,label in marks:
        check(kind in MATERIALS and isinstance(label,str) and label.strip() and
              type(x) is int and type(y) is int and 2<=x<w-2 and 2<=y<h-2 and (x,y) not in seen)
        area=np.s_[y-2:y+3,x-2:x+3]
        check(mask[area].all() and all(abs(x-u)>4 or abs(y-v)>4 for u,v in seen))
        seen.add((x,y))
        yield kind,area


def ink(source,old,new):
    check(old.shape==new.shape==source.shape+(3,) and
          np.array_equal(moss_light.luma(old),moss_light.luma(new)))
    return dict(changed=int(np.count_nonzero(np.any(old!=new,axis=2))),seams=edges(old,new))


def one(sample,source,old,new,study,labels,note):
    original=checked(source,ROOT/'input')
    g=pixels(checked(sample['scan'],ROOT/'Logs'),'L')
    with Image.open(original) as pic:
        truth=np.asarray(pic.convert('RGB'))
        check(np.array_equal(g,np.array(pic.convert('RGB').convert('L'))))
    outer=outside(g.shape,source,study)
    a,b=[pixels(checked(e,ROOT/'Logs'),'RGB') for e in (old,new)]
    details=ink(g,a,b)
    check(details['changed']==note['pixels'] and note['version']==cloth_tones.VERSION)
    pts=list(windows(labels,outer))
    truthlab=cloth_colour.linear_lab(truth)
    def probes(img):
        return np.array([np.median(img[r].reshape(25,3),axis=0)for _,r in pts])
    expected=probes(truthlab)
    trace=[]
    evals={}
    for tag,arr in [('raw',pixels(checked(sample['raw'],ROOT/'Logs'),'RGB')),('before',a),('after',b)]:
        check(g.shape==arr.shape[:2])
        lab=cloth_colour.linear_lab(arr)
        evals[tag]=dict(outer=compare(truthlab,lab,outer),full=metrics(g,arr,truth))
        if pts:
            ab=probes(lab)[:,1:]-expected[:,1:]
            trace.append(np.linalg.norm(ab,axis=1))
        del lab
    check(evals['before']['full']['stroke_pct']==evals['after']['full']['stroke_pct'])
    rows=[dict(x=x,y=y,kind=kind,label=label,ab=[round(float(t),4)for t in item])
          for (x,y,kind,label),item in zip(labels,zip(*trace))]
    return dict(name=original.stem,source=source,receipt=sample['record'],raw=sample['raw'],scan=sample['scan'],
                before=old,after=new,checks=details,values=evals,points=rows,peak=sample['peak'],seconds=sample['seconds'])


def decision(results):
    def group(tag,field):
        return np.array([p['values'][tag]['outer'][field] for p in results])
    a,b=[group(t,'ab_error') for t in ('before','after')]
    u,v=[group(t,'output_chroma') for t in ('before','after')]
    target=group('before','truth_chroma')
    pts=[row for r in results for row in r['points']]
    decision=dict(improved_mean=bool(b.mean()<a.mean()),pages_improved=int(np.sum(b<a)),
                  largest_regression=round(max(0.,float(np.max(b-a))),5),
                  ratio=round(float(v.mean()/max(u.mean(),1.e-6)),6),
                  chroma_retained=bool(v.mean()>=LIMITS['minimum_chroma_ratio']*u.mean()),
                  chroma_closer=bool(abs(v.mean()-target.mean())<abs(u.mean()-target.mean())),
                  no_seams=all(x['checks']['seams']==0 for x in results))
    summary={}
    success=False
    for category in ('all',*MATERIALS):
        rows=np.float64([r['ab']for r in pts if category=='all' or r['kind']==category])
        if not len(rows):
            continue
        diff=rows[:,1]-rows[:,2]
        limit=LIMITS['point_cutoff']
        row=summary[category]=dict(count=len(rows),errors=rows.mean(0).round(5).tolist(),
                                   improved=int((diff>limit).sum()),worse=int((diff<-limit).sum()),
                                   max_regression=round(max(0.,float(-diff.min())),4))
        if category=='all':
            success=bool(diff.mean()>0 and row['improved']>row['worse']
                         and row['max_regression']<=LIMITS['maximum_point_regression'])
    decision['points_passed']=success
    decision['passed']=bool(len(results)>=LIMITS['minimum_sources'] and decision['improved_mean'] and
            decision['pages_improved']>=len(results)-1 and decision['largest_regression']<LIMITS['maximum_page_regression']
            and (decision['chroma_retained'] or decision['chroma_closer']) and decision['no_seams'] and success)
    balanced={region:{tag:{k:round(float(np.mean([r['values'][tag][region][k]for r in results])),5)
                            for k in KEYS}for tag in ('raw','before','after')} for region in ('full','outer')}
    return dict(checks=decision,marks=summary,balanced=balanced)


def protocol(profile,marks,plan=None):
    """Freeze the measurements independently of inference. Sealing later is a replay, not preregistration."""
    data=read(ADAPTER/'set.json')
    roster=read(marks)
    fit=read(profile/'profile.json')
    check(roster['schema']=='print-outer-1')
    expected=control.controls(data,control.rules.portable(ADAPTER))[1]
    ids=[p['sha256']for p in roster['pages']]
    check(set(ids)==set(expected) and len(ids)==len(expected))
    for row in roster['pages']:
        origin=expected[row['sha256']]['source']
        path=checked(origin,ROOT/'input')
        with Image.open(path)as im:
            mask=outside((im.height,im.width),origin,data)
        check(path.stem==row['name'] and len(list(windows(row['marks'],mask)))>=LIMITS['minimum_points'])
    if plan:
        check(read(plan)['weights']==fit['sha256'])
    seal=dict(version='moss-print-decision-1',pages=ids,weights=fit['sha256'],selection=digest(ADAPTER/'set.json'),
              marks=digest(marks),limits=LIMITS,scorer=digest(Path(__file__)),profile=digest(profile/'profile.json'),
              earlier_plan=entry(plan) if plan else None)
    return dict(seal,signature=fingerprint(seal))


def observations(folder,profile,spec=None,marks=None):
    """No diffusion or learning. First materialise both sides, then read the reference colours."""
    cv2.setNumThreads(3)
    study=read(ADAPTER/'set.json')
    flow,table,ready=control.trial()
    if spec:
        record=read(spec)
        check(marks and record['version']=='moss-print-decision-1')
        earlier=checked(record['earlier_plan'],ROOT/'Logs') if record['earlier_plan'] else None
        check(record==protocol(profile,marks,earlier))
    labels={}
    if marks:
        book=read(marks)
        check(book['schema']=='print-outer-1' and len(book['pages'])==len(ready))
        labels={r['sha256']:r for r in book['pages']}
        check(set(labels)=={r['source']['sha256']for r in ready.values()})
    with lock(flow.job):
        ids=list(ready)
        flow.author_tones=False
        prior=finish.context(flow,table,ready,ids)
        flow.author_tones=True
        after=finish.context(flow,table,ready,ids,profile)
        notes=flow.tone_notes.copy()
        repeated=finish.context(flow,table,ready,ids,profile)
        check(repeated==after and notes==flow.tone_notes)
        rows=[]
        for i,rec in ready.items():
            src=rec['source']
            card=labels.get(src['sha256'])
            if labels:
                check(card['name']==Path(src['file']).stem and card['marks'])
            points=card['marks'] if card else []
            row=one(rec,src,prior[i],after[i],study,points,notes[i])
            row['group']=flow.rows[i]['group']
            rows.append(row)
            print(row['name'],row['group'],row['checks'],[s['outer']['ab_error'] for s in row['values'].values()],
                  flush=True)
        signature=dict(schema=SCHEMA,tool=digest(Path(__file__)),step=digest(Path(finish.__file__)),
                       method=entry(profile/'profile.json'),selection=entry(flow.job/'book.json'),
                       protocol=entry(spec) if spec else None,observations=entry(marks) if marks else None)
        out=dict(recipe=signature,pages=rows,summary=decision(rows))
        out['groups']={tag:decision([r for r in rows if r['group']==tag])['balanced']
                       for tag in ('validation','test')}
        out['summary']['checks']['registered']=spec is not None
        if not spec:
            out['summary']['checks']['passed']=False
        folder.mkdir(exist_ok=True)
        immutable(folder/'report.json',out)
        print(out['summary']['checks'],out['summary']['marks'].get('all'))
        print(out['summary']['balanced']['outer'])
    return out


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('profile',type=Path)
    cli.add_argument('--protocol',type=Path)
    cli.add_argument('--marks',type=Path)
    cli.add_argument('--freeze',action='store_true',help='Write an immutable evaluation protocol and exit')
    args=cli.parse_args()
    def logs(name):
        return local(ROOT/'Logs',name) if name else None
    if args.freeze:
        check(args.marks is not None)
        immutable(logs(args.folder),protocol(logs(args.profile),logs(args.marks),logs(args.protocol)))
    else:
        observations(logs(args.folder),logs(args.profile),logs(args.protocol),logs(args.marks))
