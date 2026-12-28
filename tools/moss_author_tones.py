"""Small, optional per-author readout. Fit exactly the encoder and printed pages sealed by the study."""
from pathlib import Path
import argparse
import os
import sys
from uuid import uuid4

os.environ['OPENBLAS_NUM_THREADS']='4'
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
from mip import cloth_contracts as rules, cloth_tones as tones
from mip.runtime import digest,fingerprint,local
from mip.wardrobe import check
from moss_author_set import checked,read,write
from moss_wardrobe_index import Scans

VERSION='moss-author-tone-profile-1'
KEYS=('adapter','study','source','head','source_maps')


def training_set(study,card):
    split=study['split']
    positive=[row['sha256'] for row in split['train']]
    blocked={row['sha256'] for name,rows in split.items() if name!='train' for row in rows}
    check(len(positive)==len(set(positive))>=10 and sorted(positive)==sorted(card['train'])
          and not blocked.intersection(positive))
    return split['train']


def examples(adapter,scans):
    card=rules.portable(adapter)
    split=training_set(read(adapter/'set.json'),card)
    setup=read(scans.home/'plan.json')
    check(setup['model']==card['head'] and card['source_maps']==scans.signature and
          setup['features']==digest(ROOT/'tools/moss_cloth_encode.py'))
    images={}
    observations=[]
    books=set()
    for rec in split:
        path=checked(rec,ROOT/'input')
        index=scans.ids[path.relative_to(ROOT/'input').as_posix()]
        row=scans.rows[index]
        check(rec['sha256']==row['sha256'])
        books.add(row['book'])
        with Image.open(path) as src:
            check(list(src.size)==row['size'] and getattr(src,'n_frames',1)==1)
            rgb=np.asarray(src.convert('RGB'))
        tokens=scans.field(index)[0]
        images[rec['sha256']]=tones.observations(rgb,tokens)
        observations.append(dict(source=rec['sha256'],map=digest(scans.home/f'{index:04d}.npz')))
    check(len(books)==1)
    return images,observations


def sibling(adapter):
    return adapter.with_name(adapter.name+'-tones')


def load(place,card):
    doc=read(local(place,Path('profile.json')))
    data=dict(doc)
    check(data.pop('signature')==fingerprint(data))
    check(doc['schema']==VERSION and doc['role']=='style-observation' and
          all(doc[k]==card[k] for k in KEYS) and doc['train']==fingerprint(sorted(card['train']))
          and doc['pages']==len(card['train'])==len(set(card['train']))>=10 and
          doc['method']==digest(Path(tones.__file__)) and doc['algorithm']==tones.VERSION
          and doc['levels']==list(tones.LEVELS) and doc['recipe']==digest(Path(__file__)))
    asset=local(place,Path('tone.npy'))
    check(asset.is_file() and asset.stat().st_size<160000 and doc['sha256']==digest(asset))
    model=np.load(asset,allow_pickle=False)
    tones.validate(model)
    return model,doc


def save(place,card,observations,model):
    """Atomically publish or explicitly verify an identical previous fit."""
    tones.validate(model)
    check(sorted(r['source']for r in observations)==sorted(card['train']))
    if place.exists():
        known,doc=load(place,card)
        check(doc['evidence']==fingerprint(observations) and np.array_equal(model,known))
        return doc
    stage=place.with_name('.partial-tones-'+uuid4().hex)
    stage.mkdir(exist_ok=False)
    asset=stage/'tone.npy'
    with asset.open('xb') as f:
        np.save(f,model,allow_pickle=False)
    doc={k:card[k]for k in KEYS}
    doc.update(schema=VERSION,role='style-observation',evidence=fingerprint(observations),
               train=fingerprint(sorted(card['train'])),pages=len(observations),
               recipe=digest(Path(__file__)),method=digest(Path(tones.__file__)),
               algorithm=tones.VERSION,levels=list(tones.LEVELS),sha256=digest(asset))
    doc['signature']=fingerprint(doc)
    write(stage/'profile.json',doc)
    check(np.array_equal(model,load(stage,card)[0]) and not place.exists())
    stage.rename(place)
    return doc


def build(adapter,maps,dest,install):
    card=rules.portable(adapter)
    images,records=examples(adapter,Scans(maps))
    model=tones.fit(list(images.values()))
    spec=save(dest,card,records,model)
    if install:
        check(save(sibling(adapter),card,records,model)==spec)
    print('Author tones',spec['pages'],'training pages, weights',spec['sha256'],'installed',install)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('adapter','maps','dest'):
        cli.add_argument(key,type=Path)
    cli.add_argument('--install',action='store_true',help='Keep an identical optional profile with this adapter')
    args=cli.parse_args()
    build(local(ROOT/'models/moss-author',args.adapter),local(ROOT/'Logs',args.maps),
          local(ROOT/'Logs',args.dest),args.install)
