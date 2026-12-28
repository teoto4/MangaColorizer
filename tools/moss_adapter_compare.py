"""Audit two actual guided adapter runs against the same published colours, without inference."""
import argparse
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import local,digest
from mip.moss_colour_regions import constraints
from moss_author_set import checked,read,write
from moss_author_scores import verified,metrics,summary,pixels,lab,require,average


def settings(a,b):
    require(a['group'] in ('validation','test') and a['indices'] and
            len(set(a['indices']))==len(a['indices']))
    require(all(a[k]==b[k] for k in ('data','group','indices','strength','guide','script','code')))
    require(a['proof']['sha256']!=b['proof']['sha256'])
    require(all(a['controller'][k]==b['controller'][k] for k in ('version','head','axes','rate')))
    # Earlier work-in-progress drivers may predate the first commit. This difference
    # must remain visible even if every recorded output of the guide matches.
    change=[k for k in ('appearance','injection') if a[k]!=b[k]]
    if a['controller']['driver']!=b['controller']['driver']:
        change.append('driver')
    return change


def local_colour(target,pred,mask):
    """Observed error on a *predicted* material footprint. It is not a segmentation score."""
    area=mask & (target[:,:,0]>12) & (target[:,:,0]<95)
    truth,actual=target[area],pred[area]
    ab=np.linalg.norm(actual[:,1:]-truth[:,1:],axis=-1)
    tc=np.linalg.norm(truth[:,1:],axis=-1)
    pc=np.linalg.norm(actual[:,1:],axis=-1)
    return dict(pixels=len(ab),ab=average(ab),large_pct=average(100.*(ab>17)),
                drop_pct=average(100.*(pc[tc>12]<5)),target_chroma=average(tc),
                output_chroma=average(pc))


def evaluate(home,guides,left,right):
    a,b=[read(f/'setup.json')for f in (left,right)]
    drift=settings(a,b)
    study=read(home/'set.json')
    require(a['guide']==digest(guides/'setup.json') and
            a['data']==digest(home/'set.json')==read(guides/'setup.json')['study'])
    train={row['sha256']for row in study['split']['train']}
    rows=[]
    for i in a['indices']:
        control=study['pairs'][i]
        require(control['group']==a['group'] and control['source'] in study['split'][a['group']] and
                control['source']['sha256'] not in train and not control['cue'])
        checked(control['source'],ROOT/'input')
        scan=pixels(checked(control['scan'],home),'L')
        target=pixels(checked(control['target'],home),'RGB')
        folder=local(guides,Path(str(i)))
        guide=read(folder/'guide.json')
        require(guide['setup']==a['guide'] and guide['index']==i and guide['scan']==control['scan'])
        checked(guide['hint'],folder)
        mask=pixels(checked(guide['registered'],folder),'L')
        require(all(train.issuperset(c['supporting'])for c in guide['colours']))
        regs=constraints(scan,mask,guide['colours'])
        ims=[]
        headers=[]
        marks=[]
        for run in (left,right):
            file,mark=verified(run,i,control['scan'])
            header=read(file.with_name('raw.json'))
            require(mark['guide']==digest(folder/'guide.json') and
                    mark['regions']==[r for _,r in regs] and
                    mark['raw']==header['sha256'] and mark['scan']==header['source'])
            ims.append(pixels(file,'RGB'))
            headers.append(header)
            marks.append(mark)
        require(marks[0]['cues']==marks[1]['cues'] and
                all(headers[0][k]==headers[1][k]for k in
                    ('seed','steps','cfg','sampler','manifest','layers','text')))
        left_lab,right_lab=map(lab,ims)
        truth_lab=lab(target)
        regions=[dict(material=c['material'],part=c['part'],key=c['key'],
                      before=local_colour(truth_lab,left_lab,m),
                      after=local_colour(truth_lab,right_lab,m)) for m,c in regs]
        rows.append(dict(index=i,source=control['source']['sha256'],scan=control['scan']['sha256'],
                         before=metrics(scan,ims[0],target),after=metrics(scan,ims[1],target),
                         baseline=marks[0]['raw'],candidate=marks[1]['raw'],regions=regions))
    return dict(script=digest(Path(__file__)),reference=digest(left/'setup.json'),
                experiment=digest(right/'setup.json'),changed_code=drift,details=rows,
                summary=summary(rows))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('study','guides','reference','candidate'):
        cli.add_argument(key,type=Path)
    opt=cli.parse_args()
    base=local(ROOT/'Logs',opt.study)
    dest=local(base/'render',opt.candidate)
    report=evaluate(base,local(base,opt.guides),local(base/'render',opt.reference),dest)
    write(dest/'matched.json',report)
    print('Recorded version differences',report['changed_code'])
    for k in ('de76','ab_error','chroma_error','output_chroma','missed_pct','stroke_pct'):
        print(k,report['summary'][k])
    for row in report['details']:
        print('Control',row['index'],[(r['material'],r['part'],r['before']['ab'],r['after']['ab'])
                                       for r in row['regions']])
