"""Measure local renders against the scan and independent page annotations. No model calls."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import cv2
import numpy as np
from PIL import Image
import paint
import registration
from semantic import area, crop, intersection
from mip.color_panels import iou


def chip(hex_rgb):
    rgb=np.array([[list(bytes.fromhex(hex_rgb.lstrip('#')))]],np.uint8)
    return cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)[0,0,1:].astype(float)-128


def assign(rect,panels):
    return max(range(len(panels)),key=lambda i:intersection(rect,panels[i]))


def matches(truth,estimates):
    pairs=sorted([(iou(a,b),i,j) for i,a in enumerate(truth) for j,b in enumerate(estimates)],reverse=True)
    found=set()
    used=set()
    for score,i,j in pairs:
        if score>=.5 and i not in found and j not in used:
            found.add(i)
            used.add(j)
    return dict(correct=len(found),total=len(truth),detected=len(estimates),
                missed=[i+1 for i in range(len(truth)) if i not in found])


def measure(gray,rgb,case,palette):
    if rgb.shape!=(*gray.shape,3):
        raise ValueError('Geometry changed')
    lum=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    err=cv2.absdiff(gray,lum)
    d=cv2.Laplacian(gray.astype('f')-lum.astype('f'),cv2.CV_32F)
    ink=(gray<=32)&np.any(rgb!=gray[:,:,None],axis=2)
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    panels=[]
    for rect in case['panels']:
        g=crop(gray,rect)
        mask=g>32
        chroma=crop(lab,rect)[:,:,1:][mask].astype('f')-128
        panels.append(dict(geometry=registration.match_score(g,crop(rgb,rect)),
                           detail=float(np.abs(crop(d,rect)).mean()),luma=float(crop(err,rect).mean()),
                           small=g.size<gray.size*.16,
                           chroma=float(np.linalg.norm(chroma,axis=1).mean()) if mask.any() else 0))
    colors=[]
    for sample in case['colors']:
        rect=sample['rect']
        i=assign(rect,case['panels'])
        g=crop(gray,rect)
        mask=(g>42)&(g<248)
        if mask.sum()<.10*g.size:
            mask=g>32
        if not mask.any():
            raise ValueError('Colour mark contains only ink')
        ab=np.median(crop(lab,rect)[:,:,1:][mask],axis=0)-128
        ref=chip(palette[sample['key']])
        colors.append(dict(key=sample['key'],panel=i+1,rect=rect,ab=ab.tolist(),
                           distance=float(np.linalg.norm(ab-ref)),small=area(rect)<.0025*gray.size,
                           light=sample.get('light','')))
    objects=[]
    for item in case.get('objects',[]):
        r=item['rect']
        objects.append(dict(name=item['name'],geometry=registration.match_score(crop(gray,r),crop(rgb,r)),
                            detail=float(np.abs(crop(d,r)).mean()),ink=int(crop(ink,r).sum())))
    return dict(ink=int(ink.sum()),panels=panels,colors=colors,objects=objects,
                text=[float(crop(err,r).mean()) for r in case['text']])


def mean(values):
    seq=list(values)
    return round(float(np.mean(seq)),6) if seq else None


def aggregate(rows):
    panels=[p for a in rows for p in a['panels']]
    colors=[s for a in rows for s in a['colors']]
    text=[v for a in rows for v in a['text']]
    objects=[o for a in rows for o in a['objects']]
    # Compare medians from different panels of the same role/material,
    # same work and same annotated light, never raw samples within one panel.
    grouped=defaultdict(lambda:defaultdict(list))
    for page in rows:
        for s in page['colors']:
            key=(page['work'],s['key'],s['light'])
            grouped[key][page['id'],s['panel']].append(s['ab'])
    pairs=[]
    for table in grouped.values():
        vals=[np.median(points,axis=0) for points in table.values()]
        pairs.extend(float(np.linalg.norm(a-b)) for a,b in zip(vals,vals[1:]))
    return dict(pages=len(rows),panels=len(panels),ink=sum(x['ink'] for x in rows),
                geometry=mean(p['geometry'] for p in panels),luma=mean(p['luma'] for p in panels),
                detail=mean(p['detail'] for p in panels),chroma=mean(p['chroma'] for p in panels),
                small=sum(p['small'] for p in panels),small_detail=mean(p['detail'] for p in panels if p['small']),
                small_geometry=mean(p['geometry'] for p in panels if p['small']),
                colors=len(colors),distance=mean(s['distance'] for s in colors),
                small_swatches=sum(s['small'] for s in colors),
                small_distance=mean(s['distance'] for s in colors if s['small']),
                objects=len(objects),object_geometry=mean(o['geometry'] for o in objects),
                object_detail=mean(o['detail'] for o in objects),
                text=mean(text),text_samples=len(text),pairs=len(pairs),scatter=mean(pairs))


def evaluate(spec):
    result=dict(pages=[],summary={})
    names=list(spec['cases'][0]['renders'])
    for case in spec['cases']:
        src=Path(case['source'])
        if hashlib.sha256(src.read_bytes()).hexdigest()!=case['sha']:
            raise ValueError('Original changed')
        if set(case['renders'])!=set(names):
            raise ValueError('Different candidates for different pages')
        gray=paint.read(src)
        row=dict(id=case['id'],set=case['set'],work=case['work'],modes={},
                 detection={name:matches(case['panels'],boxes) for name,boxes in case['boxes'].items()})
        for name,path in case['renders'].items():
            with Image.open(path) as im:
                rgb=np.array(im.convert('RGB'))
            report=measure(gray,rgb,case,spec['palette'])
            row['modes'][name]=dict(id=case['id'],work=case['work'],**report,
                                    sha=hashlib.sha256(Path(path).read_bytes()).hexdigest())
        result['pages'].append(row)
    for split in ['all',*sorted({p['set'] for p in result['pages']})]:
        rows=[p for p in result['pages'] if split=='all' or p['set']==split]
        result['summary'][split]={name:aggregate([row['modes'][name] for row in rows]) for name in names}
    return result


if __name__=='__main__':
    cv2.setNumThreads(3)
    manifest,dest=map(Path,sys.argv[1:])
    report=evaluate(json.loads(manifest.read_text('utf-8-sig')))
    dest.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(report['summary']['all'],indent=2))
