"""Whole-page evaluation from a portable author's held-out prints.

The production launcher never sends a coloured page to MOSS. This separate,
local experiment supplies only L pixels to all content recognisers and MOSS.
Neither publication nor editing of the original volume is part of this tool.
"""
from pathlib import Path
from uuid import uuid4
import argparse
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import digest,local
from mip import cloth_contracts as rules
from mip.wardrobe import check
import numpy as np
from PIL import Image

VERSION='moss-author-print-control-1'
# Original complete trials. Same inputs and feature worker before the crash-safe writer.
ORIGINAL_BUILDER='6e9182c6716a8aa102c2b9dd7bd909256c016f7a0357734bb3e24e2bb82b4c1f'


def build_spec(rows,profile,version):
    check(version in (digest(Path(__file__)),ORIGINAL_BUILDER))
    return dict(schema='moss-cloth-fields-1',model=digest(profile/'material/profile.json'),
                program=digest(ROOT/'tools/moss_cloth_maps.py'),features=digest(ROOT/'tools/moss_cloth_encode.py'),
                inputs=[r['scan']for r in rows],restricted=VERSION,builder=version)


def publish_field(directory,i,plan,data,save):
    """A file is committed only at the final rename of its receipt."""
    dst=directory/f'{i:04d}.npz'
    receipt=dst.with_suffix('.json')
    check(not receipt.exists() and not receipt.is_symlink() and not dst.is_symlink() and
          dst.resolve().parent==directory.resolve())
    temp=directory/('.partial-'+uuid4().hex)
    with temp.open('xb') as f:
        np.savez(f,**data)
    if dst.exists():
        check(dst.is_file())
        dst.rename(directory/(f'.unfinished-{i:04d}-'+uuid4().hex+'.npz'))
    temp.rename(dst)
    temp=directory/('.partial-'+uuid4().hex+'.json')
    save(temp,dict(index=i,map=digest(dst),plan=plan,shape=data['scores'].shape))
    check(not receipt.exists())
    temp.rename(receipt)


def controls(study,card):
    """No training or unassigned page may become a donor in this separate trial."""
    train={r['sha256'] for r in study['split']['train']}
    check(train==set(card['train']) and train)
    rows={}
    for mode in ('validation','test'):
        check(study['split'][mode])
        for r in study['split'][mode]:
            ident=r['sha256']
            check(ident not in rows and ident not in train and Path(r['file']).parts[0]=='input')
            rows[ident]=dict(source=r,group=mode)
    books={Path(r['source']['file']).parts[1] for r in rows.values()}
    check(len(books)==1)
    return books.pop(),rows


def subset(rows,allowed):
    result=[]
    for row in rows:
        rec=row['scan']
        ident=rec['sha256']
        if ident in allowed:
            check(row['mode']=='preserve' and allowed[ident]['source']['file']=='input/'+rec['file'])
            result.append(dict(scan=rec,mode='print-control',group=allowed[ident]['group']))
    check(len(result)==len(allowed) and {r['scan']['sha256'] for r in result}==set(allowed))
    return result


def gray(row):
    rec=row['scan']
    path=local(ROOT/'input',Path(rec['file']))
    check(row['mode']=='print-control' and digest(path)==rec['sha256'])
    with Image.open(path) as src:
        check(list(src.size)==rec['size'])
        return src.convert('RGB').convert('L')


def fields(job,profile):
    """Studio Python. Same frozen feature worker, explicitly signed evaluation subset."""
    import moss_cloth_maps as maps
    from mip.runtime import local_gpu_job
    recipe=maps.read(job/'book.json')
    book,allowed=controls(maps.read(profile/'set.json'),rules.portable(profile))
    rows=recipe['inputs']
    check(book==recipe['book'] and digest(profile/'author.json')==recipe['author'] and
          rows==subset([dict(scan=s,mode='preserve') for s in maps.plans([Path(book)])],allowed))
    here=job/'fields'
    here.mkdir(exist_ok=True)
    spec=here/'plan.json'
    head=profile/'material'
    builder=maps.read(spec)['builder'] if spec.is_file() else digest(Path(__file__))
    info=build_spec(rows,profile,builder)
    check(info['schema']==maps.SCHEMA and info['program']==digest(Path(maps.__file__)))
    if spec.is_file():
        check(maps.read(spec)==info)
    else:
        tmp=here/('.partial-'+uuid4().hex+'.json')
        maps.save(tmp,info)
        tmp.rename(spec)
    signed=digest(spec)
    with local_gpu_job(ROOT),maps.torch.inference_mode():
        maps.torch.set_num_threads(4)
        weights=maps.load_head(head)
        model=maps.dino_model()
        for i,row in enumerate(rows):
            if (job/'STOP').exists():
                return
            receipt=here/f'{i:04d}.json'
            dest=receipt.with_suffix('.npz')
            if receipt.exists():
                old=maps.read(receipt)
                check(old['plan']==signed and old['map']==digest(dest) and old['index']==i)
                continue
            data=maps.field(model,gray(row),weights)
            check(np.isfinite(data['tokens']).all())
            publish_field(here,i,signed,data,maps.save)


def inspect(job,rows,table):
    from moss_author_set import read,checked
    from mip.cloth_book import child
    from moss_book_flow import routes_match,partition
    check(set(table)==set(range(len(rows))))
    for i,r in table.items():
        check(r['index']==i and r['source']['sha256']==rows[i]['scan']['sha256'])
        check(routes_match(r['fields'],r['controls']))
        check(partition(job,[(r['fields'],r['controls'],[i])],rows)[i]==r)
        folder=child(job,r['fields'])
        cfg=read(folder/'setup.json')
        check(not cfg.get('reference') and cfg['standalone'])
        guide=folder/str(i)/'guide.json'
        obj=read(guide)
        check(digest(guide)==r['guide_sha'] and obj['archive'] is None)
        with Image.open(checked(obj['scan'],guide.parent)) as luma:
            check(luma.mode=='L' and np.array_equal(np.asarray(luma),np.asarray(gray(rows[i]))))


def trial(paint=False,prepare=False,resume=False):
    import moss_book_flow as app
    from moss_author_set import read
    adapter=app.ADAPTER
    study=read(adapter/'set.json')
    book,allowed=controls(study,rules.portable(adapter))
    rows=subset(app.bk.inventory(ROOT/'input',book),allowed)
    flow=app.Flow(book,rows)
    with app.lock(flow.job):
        flow.initialize(resume)
        plan=flow.job/'fields'/'plan.json'
        if not all((plan.parent/f'{i:04d}.json').is_file() for i in range(len(rows))):
            check(prepare or paint)
            flow.run('print_control','--fields',flow.job.name,app.PROFILE,studio=True)
        proof=read(plan)
        check(proof==build_spec(rows,adapter,proof['builder']))
        ids=list(range(len(rows)))
        for i in ids:
            row=read(plan.parent/f'{i:04d}.json')
            check(row['plan']==digest(plan) and row['index']==i and row['map']==digest(plan.parent/f'{i:04d}.npz'))
        if paint or prepare:
            table=flow.prepare(ids)
        else:
            table={i:read(flow.job/'routes'/f'{i}.json') for i in ids}
        inspect(flow.job,rows,table)
        if prepare:
            return
        ready=flow.paint(table) if paint else flow.done(table)
        check(len(ready)==len(table))
        for i,r in ready.items():
            print(rows[i]['scan']['name'],rows[i]['group'],round(r['seconds'],1),r['raw']['sha256'][:12])
        return flow,table,ready


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--resume',action='store_true',help='Continue this trial only after a requested pause')
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument('--fields',nargs=2,type=Path,help=argparse.SUPPRESS)
    mode.add_argument('--prepare',action='store_true',help='Analyse only held-out drawing and verify no cover reference')
    mode.add_argument('--paint',action='store_true',help='Generate missing held-out full pages once. Default is verify-only')
    args=cli.parse_args()
    if args.fields:
        fields(local(ROOT/'Logs',args.fields[0]),local(ROOT/'models/moss-author',args.fields[1]))
    else:
        trial(args.paint,args.prepare,args.resume)
