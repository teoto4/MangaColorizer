"""Pin a measured local MOSS adapter outside transient Logs, without any pictures."""
from pathlib import Path
import argparse
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import digest,local,fingerprint
from mip.moss_author import load_lora,require,FORMAT


def read(path):
    return json.loads(path.read_bytes())


def verify(directory):
    meta=read(directory/'author.json')
    proof=meta['proof']
    require(meta['format']==FORMAT and 0<meta['strength']<=1.5,'Invalid author metadata')
    require(fingerprint(read(directory/'run.json'))==proof['run'],'Different training run')
    for name,value in meta['evidence'].items():
        require(digest(local(directory,Path(name)))==value,'Changed evidence '+name)
    return meta,load_lora(local(directory,Path(proof['file'])),proof)


def keep(job,run,render,dest):
    record=read(render/'setup.json')
    proof=record['proof']
    dataset=read(job/'set.json')
    require(record['data']==digest(job/'set.json') and record['group']=='pages','Select the page comparison')
    require(read(run/'selection.json')['run']==proof['run'] and fingerprint(read(run/'run.json'))==proof['run'],
            'Adapter and comparison must use the same training run')
    require(len(dataset['selection'])==len(record['indices'])==5,'Unfinished study')
    for i,source in enumerate(dataset['selection']):
        output=render/str(i)
        receipt=read(output/'accepted.json')
        require(receipt['index']==i and receipt['setup']==digest(render/'setup.json') and
                receipt['raw']==digest(output/'raw.png') and source['scan']['sha256']==receipt['scan'],
                'Incomplete comparison')
    src=local(run,Path(proof['file']))
    load_lora(src,proof)
    dest.mkdir(exist_ok=False,parents=True)
    evidence={}
    for path in (src,run/'run.json',run/'selection.json',run/'history.jsonl',job/'study.json',
                 job/'set.json',render/'setup.json',render/'scores.json'):
        out=local(dest,Path(path.name))
        with path.open('rb') as original,out.open('xb') as copy:
            shutil.copyfileobj(original,copy)
        require(digest(out)==digest(path),'Copy failure')
        evidence[out.name]=digest(out)
    info=dict(format=FORMAT,proof=proof,strength=record['strength'],evidence=evidence)
    with (dest/'author.json').open('x') as out:
        json.dump(info,out,indent=2)
    return verify(dest)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('name',type=Path)
    cli.add_argument('--save',nargs=3,metavar=('JOB','RUN','RENDER'),type=Path)
    args=cli.parse_args()
    folder=local(ROOT/'models/moss-author',args.name)
    if args.save:
        job=local(ROOT/'Logs',args.save[0])
        doc,updates=keep(job,local(job/'training',args.save[1]),local(job/'render',args.save[2]),folder)
    else:
        doc,updates=verify(folder)
    print('Verified author LoRA',folder.name,'projections',len(updates),'strength',doc['strength'],doc['proof']['sha256'])
