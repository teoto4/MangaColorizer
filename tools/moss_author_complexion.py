"""Build a portable page-balanced colour curve on the pinned training book only."""
from pathlib import Path
import argparse
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
from mip import cloth_complexion as pigment,cloth_contracts as rules
from mip.wardrobe import check
from mip.runtime import digest,fingerprint,local
from moss_author_set import checked,read,write
from moss_cloth_audit import Scans

VERSION='moss-author-complexion-1'


def verify(doc,card):
    payload=dict(doc)
    check(payload.pop('signature')==fingerprint(payload))
    check(doc['schema']==VERSION and doc['role']=='style-observation' and
          all(doc[k]==card[k] for k in ('adapter','source','study','head')) and
          doc['training']==fingerprint(sorted(card['train'])) and
          doc['profile']['sources']==len(set(card['train']))==len(card['train']))
    pigment.validate(doc['profile'])
    return doc['profile']


def learn(adapter,scans):
    """Match records by hash, not by a chapter name or a number in an input path."""
    card=rules.portable(adapter)
    split=read(adapter/'set.json')['split']
    check(sorted(card['train'])==sorted(row['sha256'] for row in split['train']))
    blocked={row['sha256'] for k,records in split.items() if k!='train' for row in records}
    check(not blocked.intersection(card['train']))
    plan=read(scans.home/'plan.json')
    check(plan['model']==card['head'])
    samples=[]
    evidence=[]
    books=set()
    for rec in split['train']:
        path=checked(rec,ROOT/'input')
        i=scans.ids[path.relative_to(ROOT/'input').as_posix()]
        row=scans.rows[i]
        check(rec['sha256']==row['sha256'])
        books.add(row['book'])
        with Image.open(path) as src:
            check(list(src.size)==row['size'])
            rgb=np.asarray(src.convert('RGB'))
        grid=scans.field(i)[1]
        samples.append(pigment.sample(rgb,grid))
        evidence.append(dict(source=rec['sha256'],map=digest(scans.home/f'{i:04d}.npz'),
                             values=samples[-1]))
    check(len(books)==1)
    doc={k:card[k] for k in ('adapter','study','source','head')}
    doc.update(schema=VERSION,role='style-observation',training=fingerprint(sorted(card['train'])),
               recipe=digest(Path(__file__)),method=digest(Path(pigment.__file__)),
               evidence=fingerprint(evidence),profile=pigment.fit(samples))
    doc['signature']=fingerprint(doc)
    verify(doc,card)
    return doc,evidence


def sibling(adapter):
    return adapter.with_name(adapter.name+'-complexion.json')


def build(adapter,maps,dest,install):
    card=rules.portable(adapter)
    data,rows=learn(adapter,Scans(maps))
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
    print('Support',data['profile']['votes'],'signature',data['signature'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('adapter',type=Path)
    cli.add_argument('maps',type=Path)
    cli.add_argument('dest',type=Path)
    cli.add_argument('--install',action='store_true',help='Attach this exact measurement beside the adapter')
    args=cli.parse_args()
    build(local(ROOT/'models/moss-author',args.adapter),local(ROOT/'Logs',args.maps),
          local(ROOT/'Logs',args.dest),args.install)
