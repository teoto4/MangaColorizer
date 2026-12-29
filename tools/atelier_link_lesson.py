"""Create a new, checked render recipe pointing at one completed local book lesson."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import local
from mip import atelier_books as books,atelier_charref as cr
from mip.atelier_charref import require
from atelier_charref import requests


def link(root,request,folder,step,strength):
    require('child' not in request,'Use the unmodified baseline request')
    shots = requests(request)
    for name in {j['ref'] for j in shots}:
        cr.label(name)
        cr.picture(books.library(root,request),request['book'],request['references'][name],request['holdout'])
    path = local(root/'Logs/atelier',Path(folder))
    plan = books.read(path/'train.json')
    confirmed = books.completed(path,plan)
    choice = [x for x in confirmed if x['step']==step]
    require(len(choice)==1,'Unknown snapshot')
    child = dict(folder=path.name,step=step,sha256=choice[0]['sha256'],strength=strength)
    result = dict(request,child=child)
    if plan['parent']==cr.PARENT:
        books.validate_child(root,result)
        worker = 'atelier_charref.py'
    else:
        import atelier_snap_lesson
        atelier_snap_lesson.child(root,result)
        worker = 'atelier_snap_compare.py'
    return result,worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('folder',help='adapt-... under Logs/atelier')
    parser.add_argument('output',type=Path)
    parser.add_argument('--step',type=int,required=True)
    parser.add_argument('--strength',type=float,required=True)
    args = parser.parse_args()
    src = local(ROOT/'Logs',args.baseline.resolve())
    dst = local(ROOT/'Logs',args.output.resolve())
    require(dst.suffix=='.json' and not dst.exists())
    recipe,worker = link(ROOT,books.read(src),args.folder,args.step,args.strength)
    with dst.open('x',encoding='utf8') as f:
        json.dump(recipe,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(worker,dst)


if __name__=='__main__':
    main()
