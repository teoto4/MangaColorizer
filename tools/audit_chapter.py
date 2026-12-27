"""Audit one or two local chapter runs, comparing paired images only on identical originals."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))
import paint
from mip.bridge import printed_area

def read_job(record):
    if (record/'error.txt').is_file():raise ValueError(f'Failed page {record}')
    meta=json.loads((record/'run.json').read_text('utf8'))
    if meta['config']['mode']!='chapter' or meta['fast'] or meta['jpg']:
        raise ValueError(f'Expected a chapter PNG job in {record}')
    for key in ('source','output'):
        path=Path(meta[key])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=meta[key+'_hash']:
            raise ValueError(f'{key} changed for {record}')
    for section in [meta,meta['chapter'],*meta['chapter'].get('details',[]),
                    *meta['chapter'].get('inspection',[]),*meta['chapter'].get('material_checks',[])]:
        keys=[key for key in section if key=='error' or key.endswith('_error') and key!='mean_luma_error']
        if keys:raise ValueError(f'{record}: {keys}')
    with Image.open(meta['output']) as image:
        if image.format!='PNG':raise ValueError('Expected PNG')
        rgb=np.asarray(image.convert('RGB'))
    g=paint.read(Path(meta['source']))
    if rgb.shape!=(*g.shape,3):raise ValueError(f'Unexpected dimensions in {record}')
    mask,released=printed_area(record,meta,g,rgb)
    if released is not None:
        mask=mask & ~released
    if np.any(rgb[mask]!=g[mask,None]) or np.any(rgb[g<=32]!=g[g<=32,None]):
        raise ValueError(f'Original ink or protected areas changed in {record}')
    return meta,rgb,g,mask

def jobs(folder):
    records=sorted([p for p in folder.iterdir() if p.is_dir() and p.name.isdecimal()],key=lambda p:int(p.name))
    if not records or [int(p.name) for p in records]!=list(range(1,len(records)+1)):
        raise ValueError('Expected consecutive numbered job directories')
    return records

def audit(folder,before):
    current=jobs(folder)
    reference=jobs(before) if before else []
    if reference and len(reference)!=len(current):raise ValueError('Different page counts')
    for i,record in enumerate(current):
        data,a,g,mask=read_job(record)
        state=data['chapter']
        row=dict(page=i+1,source=Path(data['source']).name,version=data['version'],
                 seconds=round(data['seconds'],2),protected=int(mask.sum()),
                 ink=int((g<=32).sum()),ink_errors=0,
                 accepted=[x['panel'] for x in state.get('details',[]) if x['accepted']],
                 rejected=[x.get('consistency',{}).get('reject') or 'other'
                           for x in state.get('details',[]) if not x['accepted']],
                 linked=sum('confirmed_by' in v for v in state['hits'].values()))
        if reference:
            other,b,_,_=read_job(reference[i])
            if data['source_hash']!=other['source_hash']:raise ValueError(f'Page order differs at {record}')
            diff=cv2.absdiff(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY),cv2.cvtColor(b,cv2.COLOR_RGB2GRAY))
            row.update(changed=int(np.any(a!=b,axis=2).sum()),luma_difference=round(float(diff.mean()),4))
        yield row

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--before',type=Path)
    args=parser.parse_args()
    print(json.dumps(list(audit(args.folder,args.before)),ensure_ascii=False,indent=2))
