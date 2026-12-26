"""Paired local audit. Truth coordinates are supplied independently of the two predictions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def read_image(root, relative, mode=None):
    path = (root/relative).resolve()
    path.relative_to(root)
    with Image.open(path) as image:
        return np.array(image.convert(mode) if mode else image)


def vote(labels,point,radius):
    x,y,expected = point
    if not (radius<=x<labels.shape[1]-radius and radius<=y<labels.shape[0]-radius):
        raise ValueError('Sample outside image')
    area = labels[y-radius:y+radius+1,x-radius:x+radius+1]
    return int(np.bincount(area.ravel()).argmax())


def evaluate(root,spec):
    gray = read_image(root,spec['scan'],'L')
    if hashlib.sha256(gray.tobytes()).hexdigest()!=spec['gray_sha256']:
        raise ValueError('Source hash mismatch')
    protected = read_image(root,spec['guard'],'L')>0
    before = read_image(root,spec['precise'],'RGB')
    after = read_image(root,spec['context'],'RGB')
    if any(img.shape[:2]!=gray.shape for img in (protected,before,after)):
        raise ValueError('Source dimensions changed')
    ink = gray<=32
    err = cv2.absdiff(cv2.cvtColor(before,cv2.COLOR_RGB2GRAY),cv2.cvtColor(after,cv2.COLOR_RGB2GRAY))
    counts = Counter(ink_errors=int(np.any(after[ink]!=gray[ink,None],axis=1).sum()),
                     protected_errors=int(np.any(after[protected]!=before[protected],axis=1).sum()),
                     ink=int(ink.sum()),points=len(spec['points']),pairs=len(spec['pairs']))
    report = {}
    for name in ('old','new'):
        labels = read_image(root,spec[name])
        if labels.shape!=gray.shape or labels.dtype!=np.uint8:
            raise ValueError('Expected native resolution, single-channel material IDs')
        labels[~np.isin(labels,[1,3,10])] = 0
        confusion = np.zeros((4,4),int)
        order = [0,1,3,10]
        for x,y,material,include in spec['points']:
            pred = vote(labels,(x,y,material),5)
            confusion[order.index(material),order.index(pred)] += 1
            counts[name+'_hits'] += int(pred==material)
            counts[name+'_reviewed_hits'] += int(include and pred==material)
        counts[name+'_boundary'] = sum(all(vote(labels,p,3)==p[2] for p in pair)
                                        for pair in spec['pairs'])
        report[name+'_confusion'] = confusion.tolist()
    counts['reviewed'] = sum(1 for p in spec['points'] if p[3])
    return dict(counts=dict(counts),luma_max=int(err.max()),luma_mean=float(err.mean()),**report)


def measure(manifest):
    data = json.loads(manifest.read_text('utf-8-sig'))
    totals = {}
    rows = {}
    for spec in data:
        if spec['id'] in rows:
            raise ValueError('Duplicate page ID')
        if any(len(pair)!=2 for pair in spec['pairs']):
            raise ValueError('A boundary requires both sides')
        report = evaluate(manifest.parent.resolve(),spec)
        rows[spec['id']] = report
        totals.setdefault(spec['split'],Counter()).update(report['counts'])
    if not totals:
        raise ValueError('No pages')
    def approved(c):
        return (not c['ink_errors'] and not c['protected_errors'] and c['pairs']>0 and
                c['new_boundary']>=c['old_boundary'] and c['new_hits']>=c['old_hits'])
    return dict(labels=[0,1,3,10],rows=rows,totals=totals,
                minimum_checks_passed='hold' in totals and all(approved(v) for v in totals.values()))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('report',type=Path)
    args = parser.parse_args()
    result = measure(args.manifest)
    with args.report.open('x',encoding='utf8') as fp:
        json.dump(result,fp,indent=2,ensure_ascii=False)
    print(json.dumps(result['totals'],indent=2))
    print('Minimum checks passed:',result['minimum_checks_passed'])
