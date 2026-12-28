"""Keep a measured high-key curve next to a frozen adapter, never in the base model."""
from pathlib import Path
import argparse
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from mip import cloth_highkey as keys,cloth_contracts as rules,portrait_context as heads
from mip.runtime import digest,fingerprint,Registry,local
from mip.wardrobe import check
import semantic
from moss_author_set import read,write

VERSION='moss-author-key-1'


def verify(spec,card):
    payload=dict(spec)
    check(payload.pop('signature')==fingerprint(payload))
    check(spec['schema']==VERSION and spec['adapter']==card['adapter'] and
          spec['study']==card['study'] and spec['train']==fingerprint(sorted(card['train'])) and
          spec['method']==keys.VERSION and spec['role']=='style-observation')
    q=np.float64(spec['levels'])
    t=np.float64(spec['tone'])
    check(q.shape==(5,) and t.shape==(3,) and np.isfinite(t).all() and np.isfinite(q).all() and
          q.min()>10 and q.max()<78 and 4<=q[-1]-q[0]<=35 and np.diff(q).min()>=0 and
          np.linalg.norm(t[1:])<10 and abs(q[2]-t[0])<.01 and 22<t[0]<65)
    check(0<spec['source_count']<=len(card['train']) and spec['min_witnesses']>=4)
    return spec


def condense(evidence,card):
    body=dict(evidence)
    check(body.pop('signature')==fingerprint(body))
    layout=evidence['contract']
    check(layout['schema']==keys.VERSION and layout['adapter']==card['adapter'] and
          layout['palette']==card['head'] and layout['train']==sorted(card['train']))
    heads=evidence['heads']
    for h in heads:
        check(0<=h['page']<len(card['train']) and h['sha256']==card['train'][h['page']])
    found=evidence['result']
    rows=found['examples']
    check(bool(rows))
    count=len({r['source'] for r in rows})
    check(count==found['source_count'])
    support=[]
    for r in rows:
        check(0<=r['index']<len(heads) and all(0<=i<len(heads) for i in r['donors']))
        h=heads[r['index']]
        check(h['page']==r['source'] and h['sample']['role']=='light' and h['sample']['tone']==r['tone']
              and h['sample']['values']==r['values'] and all(heads[i]['sample']['role']=='black' for i in r['donors']))
        donors={heads[i]['sha256'] for i in r['donors']}
        check(h['sha256'] not in donors and len(donors)>=4)
        support.append(len(donors))
    tone=np.median(np.float32([r['tone'] for r in rows]),axis=0)
    levels=np.median([r['values'] for r in rows],axis=0)
    check(tone.tolist()==found['tone'] and levels.tolist()==found['levels'] and
          np.max(np.linalg.norm(np.float32([r['tone'] for r in rows])-tone,axis=1))<=11)
    doc=dict(schema=VERSION,role='style-observation',adapter=card['adapter'],study=card['study'],
             train=fingerprint(sorted(card['train'])),method=keys.VERSION,tone=tone.tolist(),levels=levels.tolist(),
             source_count=count,min_witnesses=min(support),evidence=evidence['signature'],model=fingerprint(layout))
    return verify(dict(doc,signature=fingerprint(doc)),card)


def sibling(adapter):
    return adapter.with_name(adapter.name+'-light.json')


def install(adapter,record):
    doc=read(record)
    card=rules.portable(adapter)
    contract=doc['contract']
    identity=Registry(ROOT).resolve('identification')
    identity.verify()
    from mip import context_backends as back
    target=back.weights(ROOT,('head',),{},pack='portraits')['head']
    check(contract['layout']==digest(target) and contract['script']==digest(ROOT/'tools/moss_author_glow.py')
          and contract['identity']==identity.version() and
          contract['code']==[digest(Path(m.__file__)) for m in (heads,keys,semantic,rules)])
    profile=condense(doc,card)
    dest=sibling(adapter)
    if dest.exists():
        check(read(dest)==profile)
    else:
        write(dest,profile)
    check(verify(read(dest),card)==profile)
    print(dest.name,profile['source_count'],profile['min_witnesses'],profile['signature'])


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('adapter',type=Path)
    args.add_argument('evidence',type=Path)
    p=args.parse_args()
    install(local(ROOT/'models/moss-author',p.adapter),local(ROOT/'Logs',p.evidence))
