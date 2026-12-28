"""Freeze a training-only multiscale readout before running the held-out comparison."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ['OPENBLAS_NUM_THREADS']='4'
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
from mip.runtime import digest,local
from mip import material_scales as ms,wardrobe as w


def read(path):
    return json.loads(path.read_bytes())


def save(path,data):
    with path.open('x',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)


def extract(folders,patch):
    visits=set()
    seen=set()
    source=[]
    rows=[]
    features={view+'_'+layer:[] for view in ms.ARCHIVE_KEYS for layer in ms.LAYER_KEYS}
    backbone=None
    legacy={}
    for folder in folders:
        job=folder.parent
        meta=read(folder/'evidence.json')
        w.check(meta['labels']==digest(job/'annotations.json') and
                meta['script']==digest(ROOT/'tools/moss_material_views.py') and
                meta['encoder']==digest(ROOT/'tools/moss_cloth_encode.py') and
                meta['features']==digest(folder/'points.npz') and
                'detail' in meta['views'])
        if backbone is None:
            backbone=meta['backbone']
        w.check(meta['backbone']==backbone)
        source.append(digest(folder/'evidence.json'))
        data=read(job/'annotations.json')
        items=data['items']
        w.check(data['version']==1)
        for rec in items:
            row=rec['source']
            image=local(ROOT/'input',Path(row['file']))
            w.check(digest(image)==row['sha256'] and rec['id'] not in visits)
            visits.add(rec['id'])
            with Image.open(image) as im:
                import hashlib
                identity=(im.size,hashlib.sha256(im.convert('RGB').convert('L').tobytes()).hexdigest())
                w.check(identity not in seen and list(im.size)==rec['size'])
                seen.add(identity)
        points,_=w.flatten(items)
        previous={}
        if 'whole' not in meta['views']:
            first=job/'dino-2'
            old=read(first/'evidence.json')
            w.check(old['format']=='moss-cloth-scan-v1' and old['encoder']==backbone and
                    old['script']==meta['encoder'] and old['rows']==meta['labels'] and
                    old['features']==digest(first/'points.npz'))
            with np.load(first/'points.npz',allow_pickle=False) as archive:
                previous={'whole_'+key:archive[key] for key in ms.LAYER_KEYS}
            legacy[source[-1]]=digest(first/'evidence.json')
        with np.load(folder/'points.npz',allow_pickle=False) as archive:
            for key,parts in features.items():
                part=previous[key] if key in previous else archive[key]
                w.check(part.shape==(len(points),768) and np.isfinite(part).all())
                parts.append(part)
        rows+=items
    points,groups,mask,amended=ms.reviewed(rows,read(patch))
    data={key:np.concatenate(parts) for key,parts in features.items()}
    head=ms.fit(points,mask,data)
    proof=dict(schema=ms.SCHEMA,recipe=ms.POLICY,backbone=backbone,archives=source,
               python=sys.version.split()[0],numpy=str(np.__version__),legacy_whole=legacy,
               edits=digest(patch),n=int(mask.sum()),tally=np.bincount(points[mask,3]).tolist(),
               keys=[r['source']['sha256'] for r in rows if r['group']=='train'],
               programs={p:digest(ROOT/p)for p in ('tools/moss_material_fit.py','engine/mip/material_scales.py',
                                                     'tools/moss_material_eval.py','tools/moss_material_views.py',
                                                     'engine/mip/wardrobe.py')})
    return head,proof,amended


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('dest',type=Path)
    cli.add_argument('review',type=Path)
    cli.add_argument('observations',type=Path,nargs='+')
    opts=cli.parse_args()
    base=local(ROOT/'Logs',opts.job)
    dest=local(base,opts.dest)
    head,meta,amended=extract([local(base,p) for p in opts.observations],local(base,opts.review))
    dest.mkdir(exist_ok=False,parents=True)
    save(dest/'training-only.json',amended)
    weights=dest/'head.npz'
    with weights.open('xb') as f:
        np.savez(f,**head)
    meta.update(weights=digest(weights),provenance=digest(dest/'training-only.json'))
    save(dest/'frozen.json',meta)
    print(meta['n'],meta['tally'],meta['weights'])


if __name__=='__main__':
    main()
