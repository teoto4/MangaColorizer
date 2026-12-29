"""Paired SnapRef study. Never imports the colorization or feedback profiles."""
import argparse
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import digest,fingerprint,local,local_gpu_job
from mip import atelier,atelier_store as store,atelier_books as books,atelier_charref as cr
from mip.atelier_charref import require
from atelier_repose import build_job
from atelier_snap_lesson import child
from atelier_charref import requests


def inputs(root,recipe):
    from PIL import Image
    base = books.library(root,recipe)
    jobs = requests(recipe)
    pics = {}
    for key in {j['ref'] for j in jobs}:
        cr.label(key)
        spec = recipe['references'][key]
        cr.picture(base,recipe['book'],spec,recipe['holdout'])
        # SnapRef handles sizing at encode time, preserve the original crop here.
        owner = local(base/'input',Path(recipe['book']))
        source = local(owner,Path(spec['page']))
        with Image.open(source) as im:
            pics[key] = im.crop(spec['box']).convert('RGB')
    lesson = child(root,recipe) if 'child' in recipe else None
    return pics,lesson


def render(root,recipe,name):
    folder = local(root/'Logs/atelier',Path('book-'+cr.label(name)))
    require(not folder.exists(),'Use a new label')
    refs,lesson = inputs(root,recipe)
    jobs = []
    for req in recipe['jobs']:
        p = dict(id=req['id'],seed=req['seed'],size=req['size'],text=req['text'],
                 negative=req.get('negative',''),refs=[req['ref']])
        task = build_job(p,folder,'moss4',refs)
        if lesson:
            task['art_adapter'] = lesson
        jobs.append(task)
    with local_gpu_job(root):
        start = time.monotonic()
        weights = store.verify(root,jobs,{})
        folder.mkdir(exist_ok=False)
        files = {}
        for key,pic in refs.items():
            f = folder/('ref-'+key+'.png')
            pic.save(f)
            files[f.name] = digest(f)
        stamp = dict(recipe=recipe,weights=weights,refs=files,child=lesson,
                     worker=digest(atelier.worker_script(root,jobs)),runner=digest(Path(__file__)))
        store.write(folder/'plan.json',stamp)
        os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
        require(atelier.execute(root,folder,jobs,lambda **kw:None)==0,'Check engine.log')
        require(all(digest(folder/k)==v for k,v in files.items()))
        frames = []
        for j in jobs:
            out = Path(j['output'])
            info = store.read(out.with_suffix('.moss.json'))
            require(info['read_count']>=j['steps']-1 and min(info['slg'])>=j['steps']-1 and digest(out)==info['sha256'])
            if lesson:
                proof = info['illustration']
                require(all(proof[k]==v for k,v in lesson.items()) and proof['layers']==(42-lesson['first'])*2)
            else:
                require('illustration' not in info)
            frames.append(dict(id=out.stem[4:],file=out.name,**info))
        store.write(folder/'result.json',dict(plan=fingerprint(stamp),complete=True,frames=frames,
                    seconds=round(time.monotonic()-start,2)))
    return folder


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recipe',type=Path)
    parser.add_argument('label')
    args = parser.parse_args()
    print(render(ROOT,store.read(local(ROOT/'Logs',args.recipe.resolve())),args.label))
