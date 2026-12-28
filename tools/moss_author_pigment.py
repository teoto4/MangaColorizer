"""Derive a reusable local pigment library from the frozen training portion of a print study."""
import argparse
import os
from pathlib import Path
import sys
from uuid import uuid4

os.environ['OPENBLAS_NUM_THREADS']='4'
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
from mip import cloth_contracts as rules, cloth_pigment as pg, cloth_tones as tones, cloth_colour
from mip import cloth_accents as accents, cloth_focus
from mip.runtime import digest,local,fingerprint
from mip.wardrobe import check
from moss_author_set import checked,read,write
from moss_wardrobe_index import Scans
import moss_author_tones as study

VERSION='moss-print-pigment-2'


def sibling(adapter):
    return adapter.with_name(adapter.name+'-pigment-v2-'+digest(Path(pg.__file__))[:10])


def identity(card):
    return dict(schema=VERSION,method=pg.VERSION,pages=len(card['train']),
                inputs=fingerprint(sorted(card['train'])),origin={k:card[k] for k in study.KEYS},
                levels=list(pg.LEVELS),recipe=[digest(Path(m.__file__)) for m in
                                               (pg,tones,cloth_colour,accents,cloth_focus)])


def load(place,card):
    doc=read(local(place,Path('profile.json')))
    spec=dict(doc)
    check(spec.pop('signature')==fingerprint(spec) and doc['library']==identity(card))
    accents.validate(doc['accents'],card)
    asset=local(place,Path('library.npz'))
    check(asset.is_file() and asset.stat().st_size<160*2**20 and doc['sha256']==digest(asset))
    with np.load(asset,allow_pickle=False) as data:
        model={k:data[k]for k in data.files}
    pg.validate(model)
    check(len(model['cuts'])==1+len(card['train']))
    return model,doc


def install(place,model,card,evidence,samples=None):
    samples=[] if samples is None else samples
    accents.validate(samples,card)
    pg.validate(model)
    check(sorted(r['source']for r in evidence)==sorted(card['train']) and
          len(model['cuts'])==1+len(card['train']))
    if place.exists():
        known,doc=load(place,card)
        check(doc['evidence']==fingerprint(evidence) and doc['accents']==samples and
              all(np.array_equal(known[k],v)for k,v in model.items()))
        return doc
    stage=place.with_name('.partial-pigment-'+uuid4().hex)
    stage.mkdir(exist_ok=False)
    with (stage/'library.npz').open('xb') as f:
        np.savez(f,**model)
    doc=dict(library=identity(card),evidence=fingerprint(evidence),accents=samples,sha256=digest(stage/'library.npz'))
    doc['signature']=fingerprint(doc)
    write(stage/'profile.json',doc)
    restored,_=load(stage,card)
    check(all(np.array_equal(restored[k],v)for k,v in model.items()) and not place.exists())
    stage.rename(place)
    return doc


def locate(gray,loc,obs):
    observations=[]
    def track(pair):
        observations.append(pair[1])
        return pair[0]
    proposals=cloth_focus.locate_parts(gray,lambda a,s:track(loc.observe(a,s)),
        lambda a,s:track(obs.observe(a,'protect',s)),
        lambda a,s:track(obs.observe(a,'medium',s)))
    return proposals,observations


def build(adapter,maps,dest,book=None):
    from moss_region_cache import Locations,Observations
    loc=Locations(Path('moss-regions-v1'))
    obs=Observations(Path('moss-regions-v1'))
    scans=Scans(maps)
    card=rules.portable(adapter)
    plan=read(scans.home/'plan.json')
    check(plan['model']==card['head'] and card['source_maps']==scans.signature and
          plan['features']==digest(ROOT/'tools/moss_cloth_encode.py'))
    parts=study.training_set(read(adapter/'set.json'),card)
    evidence=[]
    items=[]
    samples=[]
    for row in parts:
        source=checked(row,ROOT/'input')
        i=scans.ids[source.relative_to(ROOT/'input').as_posix()]
        current=scans.rows[i]
        if book is None:
            book=current['book']
        check(current['book']==book and current['sha256']==row['sha256'])
        with Image.open(source) as im:
            check(list(im.size)==current['size'] and getattr(im,'n_frames',1)==1)
            rgb=np.asarray(im.convert('RGB'))
        tokens,scores=scans.field(i)
        items.append(pg.observe(rgb,tokens,scores))
        rows,receipts=locate(scans.image(i),loc,obs)
        samples.extend(accents.examples(rgb,tokens,rows,row['sha256']))
        evidence.append(dict(source=row['sha256'],map=digest(scans.home/f'{i:04d}.npz'),details=receipts))
    return install(dest,pg.assemble(items),card,evidence,samples)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('adapter',type=Path)
    cli.add_argument('maps',type=Path)
    cli.add_argument('--book',help='Require this particular book in the training split')
    cli.add_argument('--install',action='store_true')
    args=cli.parse_args()
    base=local(ROOT/'models/moss-author',args.adapter)
    source=local(ROOT/'Logs',args.maps)
    dst=sibling(base) if args.install else local(source,Path('pigment'))
    result=build(base,source,dst,args.book)
    print(result['library']['pages'],'prints',result['sha256'],dst)
