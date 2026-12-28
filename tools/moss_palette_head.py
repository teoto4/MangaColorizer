"""Learn a small frozen chroma decoder on CPU, from a cached training split only."""
import argparse
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from moss_author_train import get_cache,read,save,torch
from mip import moss_colour_head as ch
from mip.runtime import local,digest


def run(job,opts):
    torch.set_num_threads(4)
    start=time.monotonic()
    key=digest(job/'cache/cache.json')
    banks,_=get_cache(job)
    ch.attach(ROOT,job,read(job/'set.json'),banks)
    home=local(job,opts.label)
    doc=ch.store(home,banks,opts.seed,opts.epochs,key)
    doc.update(tool=digest(Path(__file__)),torch=str(torch.__version__))
    save(home/'head.json',doc)
    model=ch.restore(home,doc,key)
    print('Locked',doc['best'],round(doc['validation'],4),'parameters',
          sum(p.numel() for p in model.parameters()),'seconds',round(time.monotonic()-start,1))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study',type=Path)
    cli.add_argument('label',type=Path)
    cli.add_argument('--seed',type=int,default=2392)
    cli.add_argument('--epochs',type=int,default=27)
    args=cli.parse_args()
    run(local(ROOT/'Logs',args.study),args)
