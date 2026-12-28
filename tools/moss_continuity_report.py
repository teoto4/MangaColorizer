"""Verify guided native results. Measure only fixed scan coordinates, never feed them to MOSS."""
from pathlib import Path
import argparse
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import digest,local
from moss_author_set import entry,checked,read,write
from moss_author_scores import metrics,pixels,verified,require
from moss_author_track import region,dispersion


def guided(job,run,index):
    spec=read(run/'setup.json')
    folder=run/str(index)
    page=read(folder/'accepted.json')
    native=read(folder/'native.json')
    require(page['index']==index and page['setup']==digest(run/'setup.json') and
            page['raw']==digest(folder/'raw.png')==native['sha256'] and
            page['native']==digest(folder/'native.json') and
            native['source']==page['scan'] and native['receipt']['memory']['author_scale']==spec['strength'])
    choices=[d for d in job.iterdir() if d.is_dir() and (d/'setup.json').is_file() and
             digest(d/'setup.json')==spec['guide'] and (d/str(index)/'guide.json').is_file() and
             digest(d/str(index)/'guide.json')==page['guide']]
    require(len(choices)==1)
    directory=choices[0]/str(index)
    card=read(directory/'guide.json')
    src=checked(card['source'],ROOT/'input')
    scan=checked(card['scan'],directory)
    checked(card['hint'],directory)
    require(card['index']==index and card['source']['sha256']==page['source'] and
            card['hint']['sha256']==page['hint'] and card['setup']==spec['guide'])
    if card['archive']:
        require(card['archive']['scan']['sha256']==native['source'])
        scan=checked(card['archive']['scan'],ROOT/'Logs')
    from PIL import Image
    with Image.open(src) as source:
        require(source.size==tuple(native['size']) and
                np.array_equal(np.array(source.convert('RGB').convert('L')),pixels(scan,'L')))
    return folder/'raw.png',page,scan,card,native


def stored(archive,card,native):
    if not card['archive']:
        return {}
    catalogue=read(archive/'set.json')['candidates']
    row=card['archive']
    i=next((i for i,s in enumerate(catalogue) if all(s[k]==v for k,v in row.items())),None)
    proof=read(checked(row['proof'],ROOT/'Logs'))
    require(row['source']==card['source'] and proof['sha256']==row['raw']['sha256'])
    require(all(native[k]==proof[k] for k in ('source','size','padded','weights','padding')))
    require(all(native['receipt'][k]==proof['receipt'][k] for k in
                ('seed','steps','cfg','sampler','manifest','layers')))
    require(all(native['receipt']['text'][k]==proof['receipt']['text'][k] for k in ('key','sha256')))
    values={'raw':checked(row['raw'],ROOT/'Logs')}
    if i is None:
        require(row['source']==card['source'] and row['scan']['sha256']==native['source'])
        return values
    for k in ('native-tone','field-tone'):
        path=archive/'render'/k
        if not (path/str(i)/'accepted.json').exists():
            continue
        info=read(path/'setup.json')
        require(info['data']==digest(archive/'set.json') and info['group'] in ('pages','archive'))
        if info['group']=='pages':
            require(read(archive/'set.json')['selection'][i]==catalogue[i])
        result,mark=verified(path,i,row['scan'])
        previous=read(result.with_name('native.json'))
        require(previous['sha256']==digest(result) and previous['source']==native['source'])
        values['adapter']=result
        break
    return values


def compare(job,run,indices,previous,controls=None):
    marks={}
    if controls:
        frozen=read(previous/'set.json')['selection']
        for target in read(controls)['targets']:
            ref=frozen[target['page']]
            require(ref['name']==target['title'])
            marks[ref['source']['sha256']]=target['centers']
    rows=[]
    for index in indices:
        output,page,scan,card,native=guided(job,run,index)
        gray=pixels(scan,'L')
        readings={}
        paths=stored(previous,card,native)
        for k,path in dict(paths,trial=output).items():
            rgb=pixels(path,'RGB')
            rec=dict(file=entry(path),quality=metrics(gray,rgb))
            if page['source'] in marks:
                rec['track']=region(rgb,marks[page['source']])
            readings[k]=rec
        rows.append(dict(index=index,source=card['source'],scan=entry(scan),size=native['size'],
                         measurements=readings,peak=page['peak'],elapsed=page['elapsed']))
    common=set.intersection(*(set(r['measurements']) for r in rows))
    tracks={}
    for k in sorted(common):
        measured=[r['measurements'][k]['track'] for r in rows if 'track' in r['measurements'][k]]
        if len(measured)>=2:
            tracks[k]=dispersion(measured)
    return dict(tool=digest(Path(__file__)),trial=entry(run/'setup.json'),controls=entry(controls) if controls else None,
                pages=rows,tracks=tracks)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('trial',type=Path)
    cli.add_argument('earlier',type=Path)
    cli.add_argument('report',type=Path)
    cli.add_argument('indices',type=int,nargs='+')
    cli.add_argument('--tracks',type=Path)
    opts=cli.parse_args()
    base=local(ROOT/'Logs',opts.job)
    old=local(ROOT/'Logs',opts.earlier)
    target=local(base,opts.trial)
    require(len(opts.indices)==len(set(opts.indices)))
    result=compare(base,target,opts.indices,old,local(old,opts.tracks) if opts.tracks else None)
    write(local(target,opts.report),result)
    for row in result['pages']:
        print(row['index'],*[k+' '+str([round(v['quality'][m],2) for m in
              ('stroke_pct','chroma','low_chroma_pct')]) for k,v in row['measurements'].items()])
    for k,item in result['tracks'].items():
        print('Track',k,item['mean'],[r['colour'] for r in item['regions']])
