"""Offline paired audit with source-grid material IDs and hand-traced boundaries.

Use the main Python. The JSON file and PNGs stay outside Git. Each path is
relative to the manifest. See MOSS.md for the schema and limitations.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parent))
from context_metrics import vote
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from mip.moss_light import line_check, luma

CLASSES = (0, 1, 3, 10)


def array(root, ref, mode):
    path = (root/ref['file']).resolve()
    path.relative_to(root)
    with path.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=ref['sha256']:
            raise ValueError('Changed evidence file '+path.name)
        stream.seek(0)
        with Image.open(stream) as im:
            if im.mode!=mode:
                raise ValueError('Unexpected mode for '+path.name)
            return np.array(im)


def sample(mask, samples, boundary, seam):
    labels = np.where(np.isin(mask,CLASSES),mask,0).astype('uint8')
    counts = Counter(points=len(samples),pairs=len(boundary),seams=len(seam))
    matrix = np.zeros((len(CLASSES),len(CLASSES)),int)
    for p in samples:
        pred = vote(labels,p,5)
        matrix[CLASSES.index(p[2]),CLASSES.index(pred)] += 1
        counts['hits'] += int(pred==p[2])
    for key,pairs in [('boundary',boundary),('strict',seam)]:
        for pair in pairs:
            if len(pair)!=2 or pair[0][:2]==pair[1][:2] or pair[0][2]==pair[1][2]:
                raise ValueError('Provide two distinct points from different surfaces')
            flags = [vote(labels,p,3)==p[2] for p in pair]
            counts[key] += int(all(flags))
    return counts,matrix.tolist()


def overlap(a,b):
    common = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area = lambda box:(box[2]-box[0])*(box[3]-box[1])
    return common/(area(a)+area(b)-common)


def match(gt,proposals,threshold):
    hits = []
    left, right = set(), set()
    edges = [(overlap(a,b),i,j) for i,a in enumerate(gt) for j,b in enumerate(proposals)]
    for score,i,j in sorted(edges,reverse=True):
        if score<threshold:
            break
        if i not in left and j not in right:
            hits.append((i,j,round(score,5)))
            left.add(i)
            right.add(j)
    return hits


def validate_points(shape,points):
    height,width = shape
    for p in points:
        if (len(p)!=3 or any(type(v)!=int for v in p) or p[2] not in CLASSES or
                not 0<=p[0]<width or not 0<=p[1]<height):
            raise ValueError('Invalid material point')


def validate_boxes(shape,boxes):
    height,width = shape
    for box in boxes:
        if (len(box)!=4 or any(type(v)!=int for v in box) or not
                (0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height)):
            raise ValueError('Wrong panel coordinates')


def render_stats(gray,before,after,locked):
    ink = gray<=32
    errors = np.any(after!=before,axis=2)
    edges,kept = line_check(gray,before,after)
    return Counter(ink=int(ink.sum()),locked=int(locked.sum()),
                   changed=int(errors.sum()),pixels=gray.size,
                   original_ink_errors=int(np.any(before[ink]!=gray[ink,None],axis=1).sum()),
                   ink_errors=int(np.any(after[ink]!=gray[ink,None],axis=1).sum()),
                   protected_errors=int((locked&errors).sum()),edges=edges,retained=kept,
                   luma_delta_sum=int(np.abs(luma(after)-luma(before)).sum()))


def audit(root,page):
    gray = array(root,page['scan'],'L')
    guard = array(root,page['protect'],'L')!=0
    before,after = [array(root,page[n],'RGB') for n in ('before','after')]
    if (gray.shape!=guard.shape or before.shape!=after.shape or
            before.shape[:2]!=gray.shape or min(gray.shape)<20):
        raise ValueError('Page dimensions changed')
    if not np.all(guard[gray<=32]):
        raise ValueError('Protection layer omits solid ink')
    samples,pairs,seams = [page[n] for n in ('samples','pairs','seams')]
    validate_points(gray.shape,samples+[p for pp in pairs+seams for p in pp])
    validate_boxes(gray.shape,page['panels'])
    counts = render_stats(gray,before,after,guard)
    report = dict()
    for name in ('old','new'):
        record = page[name]
        mask = array(root,record['mask'],'L')
        if mask.shape!=gray.shape:
            raise ValueError('Material IDs must be in source coordinates')
        c,confusion = sample(mask,samples,pairs,seams)
        boxes = record['panels']
        validate_boxes(gray.shape,boxes)
        matches = match(page['panels'],boxes,.5)
        c.update(truth=len(page['panels']),proposals=len(boxes),
                 iou50=len(matches),iou75=len(match(page['panels'],boxes,.75)))
        counts.update({name+'_'+k:v for k,v in c.items()})
        report[name] = dict(confusion=confusion,matches=matches)
    report['counts'] = counts
    return report


def measure(path):
    pages = json.loads(path.read_text('utf-8-sig'))
    if not pages:
        raise ValueError('No pages')
    seen = set()
    totals = {}
    rows = {}
    for page in pages:
        key = page['id']
        source = page['scan']['sha256']
        if key in rows or source in seen:
            raise ValueError('Duplicate case or scan')
        if not page['split']:
            raise ValueError('Declare a split')
        seen.add(source)
        rows[key] = audit(path.parent.resolve(),page)
        totals.setdefault(page['split'],Counter()).update(rows[key]['counts'])
    return dict(order=CLASSES,rows=rows,totals=totals,
                protected_intact=all(not any(c[k] for k in ('ink_errors','protected_errors','original_ink_errors'))
                                     for c in totals.values()))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('manifest',type=Path)
    cli.add_argument('output',type=Path)
    options = cli.parse_args()
    result = measure(options.manifest)
    with options.output.open('x',encoding='utf8') as stream:
        json.dump(result,stream,indent=2,ensure_ascii=False)
    print(json.dumps(result['totals'],indent=2))
    print('Exact ink and protection:',result['protected_intact'])
