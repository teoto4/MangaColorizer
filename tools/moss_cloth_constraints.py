"""Freeze a non-overlapping set of repeated garment regions for optional sampler guidance."""
import argparse
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import local,digest
from mip import cloth_colour as col
from mip.wardrobe import check
from moss_author_set import checked,read,write
from moss_wardrobe_index import Owners,Scans
from moss_cloth_plan import save_picture

VERSION='moss-wardrobe-constraint-1'


def freeze(kind,owner,figures,palette):
    """Exclude tiny or low-agreement witnesses. No anonymous or negative clothing seeds."""
    small=col.cloth_tones(palette)[0]
    gray=palette['dark'][0]['ab']
    masks=np.zeros(kind.shape,np.uint8)
    check(kind.ndim==2 and owner.ndim==2)
    per=cv2.resize(owner,kind.shape[::-1],interpolation=cv2.INTER_NEAREST_EXACT)
    entries=[]
    for person,s in figures.items():
        who=int(person)
        if s['mode']!='cloth' or 'garment_proposal' not in s or 'track' not in s:
            continue
        if len({r[0] for r in s['support']})<2 or s['strong']<3:
            continue
        # A proposed garment-colour state is never allowed to enlarge the source material mask.
        field=(kind==3)&(per==who)
        if field.sum()<max(2304,.0032*field.size):
            continue
        colour=s.get('accent',small if s['garment_proposal']>=126 else gray)
        check(np.linalg.norm(colour)<40 and len(entries)<254)
        if np.linalg.norm(colour)<6:
            continue
        key=len(entries)+1
        check(not np.any(masks[field]))
        masks[field]=key
        entries.append(dict(key=key,track=s['track'],person=who,ab=colour,pixels=int(field.sum())))
    return masks,entries


def create(base,opts):
    guide=local(base,opts.guides)
    target=local(base,opts.output)
    source=Scans(local(base,opts.maps))
    owners=Owners(source,local(base,opts.owners))
    plan=read(guide/'setup.json')
    check(plan['scans']==source.signature and plan['owners']==owners.key)
    fmt=dict(schema=VERSION,guide=digest(guide/'setup.json'),owners=owners.key,version=digest(Path(__file__)))
    target.mkdir(exist_ok=True,parents=True)
    spec=target/'setup.json'
    if spec.is_file():
        check(read(spec)==fmt)
    else:
        write(spec,fmt)
    for i in opts.indices:
        inputs=guide/str(i)
        box=target/str(i)
        doc=read(inputs/'guide.json')
        check(doc['index']==i and doc['setup']==fmt['guide'] and
              doc['source']['sha256']==source.rows[i]['sha256'])
        manifest=box/'regions.json'
        signature=digest(inputs/'guide.json')
        if manifest.is_file():
            known=read(manifest)
            check(known['index']==i and known['input']==signature and known['spec']==digest(spec))
            checked(known['regions'],box)
            continue
        with Image.open(checked(doc['mask'],inputs)) as image:
            k=np.array(image)
        masks,regions=freeze(k,owners.load(i)[1],doc['figures'],plan['profile']['colours'])
        box.mkdir(exist_ok=False)
        out=save_picture(box/'regions.png',masks)
        write(manifest,dict(index=i,input=signature,spec=digest(spec),regions=out,targets=regions))
        print(i,[(r['person'],r['pixels'],r['ab']) for r in regions])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('maps',type=Path)
    cli.add_argument('owners',type=Path)
    cli.add_argument('guides',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('indices',nargs='+',type=int)
    args=cli.parse_args()
    create(local(ROOT/'Logs',args.job),args)
