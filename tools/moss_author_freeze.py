"""Pin a measured MOSS author extension, latent reader and material head outside transient logs."""
from pathlib import Path
import argparse
import json
import shutil
import sys
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from studio_anima import torch
from mip.runtime import local,digest,fingerprint
from mip import moss_colour_steer as steer,moss_colour_head as ch,cloth_contracts as rules
from mip.moss_author import require,FORMAT,load_lora
from mip.moss_prompts import key_for,read_cache
from moss_author_keep import verify,read

VERSION='moss-author-snapshot-1'


def verify_pack(dest):
    meta,model=verify(dest)
    require(meta['product']==VERSION and len(model)==meta['layers'],'Changed author snapshot')
    study=read(dest/'set.json')
    training=read(dest/'run.json')
    require(digest(dest/'cache/cache.json')==training['cache'] and digest(dest/'set.json')==
            read(dest/'cache/cache.json')['source'],'Mismatched cache record')
    head=Path('decoder')
    axes=Path('directions')
    rules.colour_match(dest,dest,head,axes,training)
    ch.restore(dest/head,read(dest/head/'head.json'),training['cache'])
    steer.restore(dest/axes,read(dest/axes/'proof.json'))
    require(digest(dest/'material/head.npz')==read(dest/'material/profile.json')['weights'],
            'Changed material evidence')
    require(study['parent']['sha256']==digest(dest/'base-study.json')
            and study['split']==read(dest/'base-study.json')['split'],'Different split')
    prompt=read(dest/'cache/cache.json')['text']
    pair=read_cache(dest/'text',prompt['key'],torch)
    require(pair and pair[1]['sha256']==prompt['sha256'],'Changed text cache')
    for test in ('validation','test'):
        results=read(dest/(test+'.json'))
        require(results['summary'] and results['details'] and
                results['experiment']==digest(dest/(test+'-setup.json')),'Changed validation snapshot')
        require(read(dest/(test+'-setup.json'))['proof']==meta['proof'],'Wrong evaluated adapter')
    return meta


def evaluated(job,run,group,proof):
    home=local(job/'render',run)
    setup=read(home/'setup.json')
    summary=read(home/'comparison.json')
    require(setup['data']==digest(job/'set.json') and setup['group']==group and
            setup['proof']==proof and setup['strength']==1. and summary['experiment']==digest(home/'setup.json'),
            'Unmatched study report')
    rows=read(job/'set.json')['pairs']
    require(setup['indices']==[r['index'] for r in summary['details']] and
            len({r['source'] for r in summary['details']})>=2,'Not enough independent source pages')
    for info in summary['details']:
        i=info['index']
        src=home/str(i)
        record=read(src/'accepted.json')
        require(record['setup']==summary['experiment'] and record['index']==i and
                info['new']==record['raw']==digest(src/'raw.png') and rows[i]['group']==group and
                rows[i]['scan']['sha256']==info['scan']==record['scan'] and
                rows[i]['source']['sha256']==info['source'],'Unverified held-out item')
    return home


def collect(job,run,head,axes,material,validation,test):
    train=local(job/'training',run)
    spec=read(train/'run.json')
    score=read(train/'selection.json')
    chosen=score['winner']['proof']
    require(not score['smoke'] and chosen['run']==score['run']==fingerprint(spec),
            'Unfinished training')
    source=read(job/'set.json')
    pin=source['pinned']
    base=local(ROOT/'models/moss-author',ROOT/pin['file'])
    require(base.name=='author.json' and digest(base)==pin['sha256'],'Missing starting profile')
    original,_=verify(base.parent)
    require(spec['initial']==original['proof'] and source['parent']['sha256']==original['evidence']['set.json'],
            'Different starting adapter')
    rules.colour_match(job,job,head,axes,spec)
    files={name:train/name for name in ('run.json','selection.json','history.jsonl')}
    files[chosen['file']]=local(train,Path(chosen['file']))
    files['base-study.json']=base.parent/'set.json'
    files['set.json']=job/'set.json'
    files['cache/cache.json']=job/'cache/cache.json'
    for k in ('validation','test'):
        prior=evaluated(job,validation if k=='validation' else test,k,chosen)
        files[k+'.json']=prior/'comparison.json'
        files[k+'-setup.json']=prior/'setup.json'
    for name in ('head.json','head.safetensors'):
        files['decoder/'+name]=local(job,head)/name
    for name in ('proof.json','axes.safetensors'):
        files['directions/'+name]=local(job,axes)/name
    calibration=read(files['directions/proof.json'])['cache']
    files['calibration.json']=local(ROOT/'Logs',ROOT/calibration['file'])
    for name in ('head.npz','profile.json','validation.json','evaluation.json'):
        files['material/'+name]=material/name
    prompt=read(files['cache/cache.json'])['text']
    require(prompt['key']==key_for(ROOT,torch),'Prompt environment changed')
    for suffix in ('.safetensors','.json'):
        name=prompt['key']+suffix
        files['text/'+name]=local(ROOT/'Logs/moss-prompts',Path(name))
    return files,chosen


def build(dest,files,chosen):
    require(not dest.exists(),'Choose a new profile directory')
    partial=dest.parent/('.partial-'+uuid4().hex)
    partial.mkdir(parents=True,exist_ok=False)
    hashes={}
    for name,file in files.items():
        target=local(partial,Path(name))
        target.parent.mkdir(exist_ok=True,parents=True)
        with file.open('rb') as src,target.open('xb') as out:
            shutil.copyfileobj(src,out)
        hashes[name]=digest(target)
        require(hashes[name]==digest(file),'Incomplete copy')
    count=len(load_lora(partial/chosen['file'],chosen))
    data=dict(format=FORMAT,product=VERSION,proof=chosen,strength=1.,layers=count,
              evidence=hashes,tool=digest(Path(__file__)))
    with (partial/'author.json').open('x') as out:
        json.dump(data,out,indent=2,allow_nan=False)
    verify_pack(partial)
    require(not dest.exists(),'Profile destination already exists')
    partial.rename(dest)
    return verify_pack(dest)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('name',type=Path)
    cli.add_argument('--save',nargs=7,type=Path,metavar=('STUDY','TRAIN','HEAD','AXES','MATERIAL','VALIDATION','TEST'))
    opts=cli.parse_args()
    torch.set_num_threads(4)
    home=local(ROOT/'models/moss-author',opts.name)
    if opts.save:
        job,run,head,axes,masks,validation,test=opts.save
        src=local(ROOT/'Logs',job)
        pack,checkpoint=collect(src,run,head,axes,local(ROOT/'Logs',masks),validation,test)
        receipt=build(home,pack,checkpoint)
    else:
        receipt=verify_pack(home)
    size=sum(local(home,Path(name)).stat().st_size for name in receipt['evidence'])
    print('Verified',home.name,'layers',receipt['layers'],'step',receipt['proof']['step'],
          'size',size,'hash',receipt['proof']['sha256'])
