"""Calibrate local portrait hatching from the immutable, training-only author split."""
from pathlib import Path
import argparse
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
from mip import cloth_hatching as paint,cloth_contracts as rules
from mip.runtime import digest,fingerprint,local
from mip.wardrobe import check
from moss_author_set import checked,read,write
from moss_wardrobe_index import Owners,Scans
import moss_hair_balance as hb

VERSION='moss-hatching-study-1'


def verify(doc,card):
    payload=dict(doc)
    check(payload.pop('signature')==fingerprint(payload))
    check(doc['schema']==VERSION and doc['role']=='style-observation' and
          all(doc[k]==card[k] for k in ('adapter','source','study','head')) and
          doc['training']==fingerprint(sorted(card['train'])) and
          doc['profile']['pages']==len(set(card['train']))==len(card['train']))
    paint.validate(doc['profile'])
    return doc['profile']


def learn(adapter,scans,people,fields):
    card=rules.portable(adapter)
    split=read(adapter/'set.json')['split']
    check(sorted(card['train'])==sorted(row['sha256'] for row in split['train']))
    blocked={row['sha256'] for k,records in split.items() if k!='train' for row in records}
    check(not blocked.intersection(card['train']))
    recipe=read(fields/'setup.json')
    check(read(scans.home/'plan.json')['model']==card['head'] and recipe['scans']==scans.signature
          and recipe['owners']==people.key and recipe['schema']=='moss-portrait-fields-1')
    evidence=[]
    stamp=digest(fields/'setup.json')
    books=set()
    for rec in split['train']:
        path=checked(rec,ROOT/'input')
        i=scans.ids[path.relative_to(ROOT/'input').as_posix()]
        row=scans.rows[i]
        check(rec['sha256']==row['sha256'] and i in people.inputs)
        books.add(row['book'])
        with Image.open(path) as src:
            check(list(src.size)==row['size'])
            rgb=np.asarray(src.convert('RGB'))
            gray=np.asarray(src.convert('RGB').convert('L'))
        meta,_,_=people.load(i)
        masks=hb.evidence(fields,i,stamp,meta['heads'])
        palette=paint.observations(gray,rgb,scans.field(i)[1],masks)
        evidence.append(dict(source=rec['sha256'],map=digest(scans.home/f'{i:04d}.npz'),
                             portraits=digest(fields/f'{i:04d}.json'),values=palette))
    check(len(books)==1)
    doc={k:card[k] for k in ('adapter','study','source','head')}
    doc.update(schema=VERSION,role='style-observation',training=fingerprint(sorted(card['train'])),
               recipe=digest(Path(__file__)),method=digest(Path(paint.__file__)),
               evidence=fingerprint(evidence),profile=paint.fit([s['values'] for s in evidence]),
               parser={k:recipe[k]for k in ('parser','net','masks')})
    doc['signature']=fingerprint(doc)
    verify(doc,card)
    return doc,evidence


def sibling(adapter):
    return adapter.with_name(adapter.name+'-hatching.json')


def build(adapter,maps,actors,fields,dest,install):
    card=rules.portable(adapter)
    scans=Scans(maps)
    data,rows=learn(adapter,scans,Owners(scans,actors),fields)
    if dest.exists():
        check(read(dest/'profile.json')==data and read(dest/'observations.json')==rows)
    else:
        dest.mkdir(exist_ok=False)
        write(dest/'observations.json',rows)
        write(dest/'profile.json',data)
    if install:
        file=sibling(adapter)
        if file.exists():
            check(read(file)==data)
        else:
            write(file,data)
        verify(read(file),card)
    print('Hatching',data['profile'],'signature',data['signature'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('adapter','maps','people','portraits','dest'):
        cli.add_argument(key,type=Path)
    cli.add_argument('--install',action='store_true',help='Attach this exact measurement beside the adapter')
    args=cli.parse_args()
    build(local(ROOT/'models/moss-author',args.adapter),
          *(local(ROOT/'Logs',name) for name in (args.maps,args.people,args.portraits,args.dest)),args.install)
