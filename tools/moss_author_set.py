"""Freeze a paired author study and rank existing native scans. No generation here."""
from pathlib import Path
import argparse
import json
import sys
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))
from mip.runtime import digest,local


def read(path):
    return json.loads(path.read_text('utf-8-sig'))


def write(path,record):
    with path.open('x',encoding='utf8') as stream:
        json.dump(record,stream,ensure_ascii=False,indent=2,allow_nan=False)


def entry(path):
    return dict(file=path.relative_to(ROOT).as_posix(),sha256=digest(path))


def checked(spec,base=None):
    path=local(ROOT,Path(spec['file']))
    if (base is not None and not path.is_relative_to(base.resolve())) or digest(path)!=spec['sha256']:
        raise ValueError('Unverified study input '+path.name)
    return path


def freeze_candidates(lib,names):
    plan=read(lib/'assembly.json')
    table=[]
    for row in read(checked(plan['pages'],lib)):
        if row['book'] not in names or row['colour']:
            continue
        key=row['folder']
        if not key.isdecimal():
            raise ValueError('Invalid library key')
        d=lib/'parts'/key
        f=lib/'donors'/key/'ready.json'
        layer=read(f)['layers'] if f.exists() else row['layers']
        if 'raw' not in layer or layer['origin']!='native' or not (d/'published.json').exists():
            continue
        proof=checked(layer['raw'],ROOT/'Logs').parent/'native.json'
        native=read(proof)
        raw={a:layer['raw'][a] for a in ('file','sha256')}
        src=checked(row['source'],ROOT/'input')
        scan=checked(layer['scan'],ROOT/'Logs')
        pub=read(d/'published.json')
        if (native['source']!=layer['scan']['sha256'] or native['size']!=row['size'] or
                native['sha256']!=raw['sha256'] or pub['source']!=row['source'] or
                src.parent.name!=row['book'] or src.stem!=row['name']):
            raise ValueError('Mismatch in archived page')
        counts=dict(heads=0,figures=0)
        if pub['kind'] in ('hybrid','archive'):
            r=read(checked(pub['record'],ROOT/'Logs'))
            obs=plan['reuse'][key]['observation'] if pub['kind']=='archive' else r['proof']['inputs'][r['proof']['index']]
            meta=read(checked(obs,ROOT/'Logs'))['meta']
            counts={field:len(meta[field]) for field in counts}
        gray=np.asarray(Image.open(scan))
        if gray.ndim!=2 or list(gray.shape[::-1])!=row['size']:
            raise ValueError('Original grid required')
        edges=cv2.Canny(cv2.GaussianBlur(gray,(7,7),1.45),30,75)
        detail=np.count_nonzero(edges)/100000
        entropy=-sum(v*np.log2(v) for v in np.histogram(gray,32,(0,256))[0]/gray.size if v)
        score=pub['panels']*1.35+min(counts['heads'],5)*.8+min(counts['figures'],6)*.6+detail*2+entropy
        table.append(dict(key=key,book=row['book'],name=row['name'],score=round(float(score),3),
                     frames=pub['panels'],**counts,details=round(float(detail),4),entropy=round(float(entropy),4),
                     scan=layer['scan'],source=row['source'],raw=raw,size=row['size'],proof=entry(proof)))
    return sorted(table,key=lambda t:-t['score'])


def grayscale(rgb,method):
    """Synthesize aligned references for training only. Never transform a real scan."""
    g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    if method=='gray':
        return g
    x=g.astype('f')/255.
    if method=='paper':
        z=1-(1-x)**1.68
    elif method=='screen':
        y,c=np.indices(g.shape)
        paper=np.clip((x-.08)*1.32,0,1)
        phase=np.cos((y+c)*1.42)*np.cos((y-c)*1.42)
        z=np.round(paper*7)/7+.095*phase*(4*paper*(1-paper))
    elif method=='ink':
        local_mean=cv2.GaussianBlur(x,(0,0),3.2)
        z=1-(1-x)**2.1-.85*np.maximum(0,local_mean-x)
    else:
        raise ValueError('Unknown training reference')
    return np.where((g<30)|(g>246),g,np.rint(z*255).clip(0,255)).astype('uint8')


def boxes(width,height,shape,full):
    w,h=shape
    if w%16 or h%16 or not (320<=w<=width and 320<=h<=height):
        raise ValueError('Invalid training crop dimensions')
    offsets=[(.16,.14),(.84,.84),(.87,.10),(.16,.8)] if full else [(.48,.11),(.56,.85)]
    return [(round((width-w)*u),round((height-h)*v),w,h) for u,v in offsets]


def check_split(buckets):
    seen=set()
    for part in ('train','validation','test'):
        if len(buckets[part])<2:
            raise ValueError('Need separate pages for each split')
        for spec in buckets[part]:
            if spec['sha256'] in seen:
                raise ValueError('Duplicate or leaked source')
            seen.add(spec['sha256'])


def prepare(folder):
    cfg=read(folder/'study.json')
    root=local(ROOT/'input',Path(cfg['colour']))
    lib=local(ROOT/'Logs',Path(cfg['library']))
    candidates=freeze_candidates(lib,cfg['evaluation'])
    if len(candidates)<5:
        raise ValueError('Five existing native references required')
    split={}
    pixels_seen=set()
    for group in ('train','validation','test'):
        split[group]=[]
        for name in cfg[group]:
            path=local(root,Path(name))
            with Image.open(path) as im:
                a=np.asarray(im.convert('RGB'))
            if float((np.ptp(a,axis=2)>12).mean())<.025:
                raise ValueError('Missing colour supervision')
            import hashlib
            code=hashlib.sha256(a.tobytes()).hexdigest()
            if code in pixels_seen:
                raise ValueError('Duplicate RGB source')
            pixels_seen.add(code)
            split[group].append(entry(path))
    split['evaluation']=[r['source'] for r in candidates]
    check_split(split)
    if set(x['sha256'] for x in split['evaluation']) & {x['sha256'] for g in ('train','validation','test') for x in split[g]}:
        raise ValueError('Blind evaluation overlaps training study')
    pairs=[]
    for group in ('train','validation','test'):
        for i,spec in enumerate(split[group]):
            with Image.open(checked(spec,root)) as im:
                rgb=np.asarray(im.convert('RGB'))
            for j,(x,y,w,h) in enumerate(boxes(rgb.shape[1],rgb.shape[0],cfg['shape'],group=='train')):
                version=('gray','paper','screen','ink')[(i+j)%4] if group=='train' else ('gray','screen')[j]
                target=rgb[y:y+h,x:x+w]
                ref=grayscale(target,version)
                dest=folder/'pairs'/('%s-%02d-%d'%(group,i,j))
                dest.mkdir(parents=True,exist_ok=False)
                Image.fromarray(target).save(dest/'colour.png')
                Image.fromarray(ref).save(dest/'scan.png')
                pairs.append(dict(group=group,page=i,source=spec,crop=[x,y,w,h],mode=version,
                                  scan=entry(dest/'scan.png'),target=entry(dest/'colour.png')))
    write(folder/'set.json',dict(version=1,spec=entry(folder/'study.json'),code=entry(Path(__file__)),
          candidates=candidates,selection=candidates[:5],split=split,pairs=pairs))
    print(len(candidates),'native inputs, top',[(x['name'],x['score']) for x in candidates[:5]],
          'pairs',len(pairs),{g:len(v) for g,v in split.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job',type=Path)
    prepare(local(ROOT/'Logs',parser.parse_args().job))
