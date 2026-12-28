"""Score new author adaptations on the exact frozen controls, never resample a baseline."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import local,digest
from moss_author_set import checked,read,write
from moss_author_scores import metrics,verified,require,pixels,summary


def compare(job,version,previous,reference):
    old=read(previous/'set.json')
    new=read(job/'set.json')
    require(new['parent']['sha256']==digest(previous/'set.json') and new['split']==old['split'])
    a=read(reference/'setup.json')
    b=read(version/'setup.json')
    require(a['group']==b['group'] and a['group'] in ('test','validation'))
    require(a['data']==digest(previous/'set.json') and b['data']==digest(job/'set.json') and b['proof'])
    parent=[new['pairs'][i]['prior'] for i in b['indices']]
    require(parent==a['indices'] and len(parent)>0)
    reports=[]
    for i,j in zip(parent,b['indices']):
        before=old['pairs'][i]
        after=new['pairs'][j]
        require(before['group']==after['group']==a['group'] and not after['cue'])
        require(all(before[k]==after[k] for k in ('mode','crop','source')))
        require(all(before[k]['sha256']==after[k]['sha256'] for k in ('scan','target')))
        checked(before['source'],ROOT/'input')
        for k in ('scan','target'):
            checked(before[k],previous)
        g=pixels(checked(after['scan'],job),'L')
        t=pixels(checked(after['target'],job),'RGB')
        l,lr=verified(reference,i,before['scan'])
        r,rr=verified(version,j,after['scan'])
        headers=[read(path.with_name('raw.json')) for path in (l,r)]
        for field in ('seed','steps','cfg','sampler','manifest','layers','text'):
            require(headers[0][field]==headers[1][field])
        require([x['sha256'] for x in headers]==[lr['raw'],rr['raw']])
        reports.append(dict(index=j,old_index=i,source=after['source']['sha256'],scan=after['scan']['sha256'],
                            previous=lr['raw'],new=rr['raw'],before=metrics(g,pixels(l,'RGB'),t),
                            after=metrics(g,pixels(r,'RGB'),t),peak=rr['peak'],elapsed=rr['elapsed']))
    return dict(tool=digest(Path(__file__)),earlier=digest(reference/'setup.json'),
                experiment=digest(version/'setup.json'),details=reports,summary=summary(reports))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('trial',type=Path)
    cli.add_argument('previous',type=Path)
    cli.add_argument('reference',type=Path)
    opts=cli.parse_args()
    base=local(ROOT/'Logs',opts.job)
    old=local(ROOT/'Logs',opts.previous)
    new=local(base/'render',opts.trial)
    stats=compare(base,new,old,local(old/'render',opts.reference))
    write(new/'comparison.json',stats)
    for k in ('de76','ab_error','chroma_error','truth_chroma','output_chroma','missed_pct','stroke_pct','nearby_pct'):
        print(k,*stats['summary'][k])
