"""Pin a measured derived adapter and its training-only palette for unrelated input folders.

No training scan, cache directory or parent adapter is needed to APPLY the new snapshot.
Use the Studio verifier in addition to this CPU packaging command before first inference.
"""
from pathlib import Path
import argparse
import sys
import shutil
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import local,digest
from mip import cloth_contracts as rules
from mip.wardrobe import check
from moss_author_set import entry,checked,read,write
from moss_cloth_plan import freeze_gallery,pinned_gallery
from moss_wardrobe_index import Scans

VERSION='moss-author-colours-1'


def verify(directory):
    meta=read(directory/'author.json')
    for name,value in meta['evidence'].items():
        check(digest(local(directory,Path(name)))==value)
    spec=rules.portable(directory)
    profile=dict(study=entry(directory/'base-study.json'),palette=digest(directory/'palette.json'),
                 train=spec['train'],colours=spec['colours'])
    training=read(directory/'run.json')
    rules.application(ROOT,dict(profile=profile),directory,training)
    rules.colour_match(directory,directory,Path('decoder'),Path('directions'),training)
    return spec


def put(src,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    with src.open('rb') as f,dest.open('xb') as out:
        shutil.copyfileobj(f,out)
    check(digest(src)==digest(dest))


def publish(sources,adapter,dest):
    check(not dest.exists() and not dest.is_relative_to(adapter))
    card=read(adapter/'author.json')
    check('portable' not in card and card.get('product')=='moss-author-snapshot-1')
    study=read(adapter/'set.json')
    initial=checked(study['pinned'],ROOT/'models/moss-author')
    check(initial.name=='author.json' and
          digest(initial.parent/'set.json')==digest(adapter/'base-study.json')==
          study['parent']['sha256']==card['evidence']['base-study.json'])
    check(read(sources.home/'plan.json')['model']==card['evidence']['material/profile.json'])
    palette=freeze_gallery(sources,initial.parent)
    rules.study_match(palette,adapter,initial.parent/'set.json')
    partial=dest.parent/('.building-'+uuid4().hex)
    partial.mkdir(parents=True,exist_ok=False)
    for name,value in card['evidence'].items():
        old=local(adapter,Path(name))
        check(digest(old)==value and old.suffix.lower() in ('.json','.safetensors','.jsonl','.npz'))
        put(old,local(partial,Path(name)))
    put(initial,partial/'initial.json')
    swatch=dict(adapter=card['proof']['sha256'],source=digest(partial/'set.json'),
                head=digest(partial/'material/profile.json'),study=palette['study']['sha256'],
                train=palette['train'],colours=palette['colours'],source_maps=sources.signature,
                tool=digest(Path(__file__)))
    write(partial/'palette.json',swatch)
    for name in ('initial.json','palette.json'):
        card['evidence'][name]=digest(partial/name)
    write(partial/'author.json',dict(card,portable=VERSION,original=digest(adapter/'author.json')))
    check(verify(partial)==swatch and pinned_gallery(sources,partial)['colours']==palette['colours'])
    check(not dest.exists())
    partial.rename(dest)
    return verify(dest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile',type=Path)
    parser.add_argument('--save',nargs=2,type=Path,metavar=('MAPS','ADAPTER'))
    args=parser.parse_args()
    base=ROOT/'models/moss-author'
    destination=local(base,args.profile)
    if args.save:
        maps,source=args.save
        result=publish(Scans(local(ROOT/'Logs',maps)),local(base,source),destination)
    else:
        result=verify(destination)
    print(destination.name,len(result['train']),'sources',len(result['colours']),'families',result['adapter'])
