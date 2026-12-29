"""Validate and present a blinded A/B of two local book runs. No GPU or new renders."""
import argparse
from pathlib import Path
import secrets
import shutil
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import digest,fingerprint,local
from mip import atelier_books as books,atelier_charref as cr
from mip.atelier_charref import require
from atelier_charref import requests
import atelier_showcase


def validated(folder):
    plan = books.read(folder/'plan.json')
    report = books.read(folder/'result.json')
    require(report.get('complete') is True and fingerprint(plan)==report['plan'],
            'Incomplete or inconsistent run')
    jobs = requests(plan['recipe'])
    require(len(report['frames'])==len(jobs))
    child = plan.get('child')
    requested = plan['recipe'].get('child')
    require(bool(child)==bool(requested))
    if child:
        require(all(child[k]==requested[k] for k in ('sha256','step','strength')) and
                Path(child['file']).parent.as_posix()==requested['folder'])
    frames = {}
    for j,f in zip(jobs,report['frames']):
        key = j['id']
        require(f['id']==key and f['file']=='out-'+key+'.png')
        path = local(folder,Path(f['file']))
        require(digest(path)==f['sha256'])
        with Image.open(path) as im:
            require(im.format=='PNG' and list(im.size)==j['size'])
            im.verify()
        if 'steps' in plan:
            require(min(f['slg'])>=plan['steps']-1 and f['reference']['calls'] and f['reference']['shapes'])
        else:
            require(min(f['slg'])>=27 and f['read_count']>=27)
            proof = f.get('illustration')
            require(bool(proof)==bool(child) and
                    (not child or all(proof[k]==v for k,v in child.items())))
            ref = 'ref-'+j['ref']+'.png'
            require(digest(local(folder,Path(ref)))==plan['refs'][ref])
        frames[key] = path
    return plan,frames


def constant(plan):
    fixed = dict(plan,recipe=plan['recipe'].copy())
    fixed.pop('child',None)
    fixed['recipe'].pop('child',None)
    return fixed


def match(first,second):
    require(not first.get('child') and second.get('child'),'Use a baseline followed by a trained run')
    require(constant(first)==constant(second),
            'Both runs must share the same inputs, weights, sampling and worker versions')


def create(root,base,trial,label):
    work = root/'Logs/atelier'
    plans = []
    shots = []
    for name in (base,trial):
        p,images = validated(local(work,Path('book-'+cr.label(name))))
        plans.append(p)
        shots.append(images)
    match(*plans)
    recipe = plans[0]['recipe']
    folder = local(root/'Result/Illustrations',Path('book-ab-'+cr.label(label)))
    require(not folder.exists(),'Use a new label')
    refs = {}
    lib = books.library(root,recipe)
    for k in {j['ref'] for j in recipe['jobs']}:
        spec = recipe['references'][cr.label(k)]
        cr.picture(lib,recipe['book'],spec,recipe['holdout'])
        with Image.open(local(lib/'input',Path(recipe['book'])/spec['page'])) as im:
            refs[k] = im.crop(spec['box']).convert('RGB')
    folder.mkdir(parents=True,exist_ok=False)
    doc = dict(mark='MANGA  /  STUDIO',title='Проверка двух вариантов',
               lead='В каждой строке порядок выбирается заново. Сравните форму лица, пропорции, позу, руки и рисунок. Ответы лежат в Evidence.json рядом с галереей.',
               other=['#','К началу'],sections=[])
    evidence = dict(plans=[fingerprint(p) for p in plans],answers={})
    for i,job in enumerate(recipe['jobs'],1):
        scene = job['id']
        ref = job['ref']
        items = [dict(src='ref-'+ref+'.png',name='Оригинал',caption='Фрагмент книги')]
        anchor = folder/items[0]['src']
        if not anchor.exists():
            refs[ref].save(anchor)
        use = secrets.randbelow(2)
        evidence['answers'][scene] = dict(trained='AB'[1-use],seed=job['seed'])
        for letter,idx in [('A',use),('B',1-use)]:
            file = f'{i}-{letter}.png'
            shutil.copyfile(shots[idx][scene],folder/file)
            items.append(dict(src=file,name='Вариант '+letter,caption='Открыть в полном размере'))
        doc['sections'].append(dict(short=str(i),title=scene,note='Seed '+str(job['seed']),
                                 label='Один и тот же запрос',cols=3,view='plain',items=items))
    return atelier_showcase.write(folder,doc,evidence)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline')
    parser.add_argument('trained')
    parser.add_argument('label')
    args = parser.parse_args()
    print(create(ROOT,args.baseline,args.trained,args.label))
