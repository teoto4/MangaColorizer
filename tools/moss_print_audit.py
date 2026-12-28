"""Paired colour measures excluding the earlier crop from each full print."""
import argparse
from pathlib import Path
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]
from mip.runtime import local
from mip.wardrobe import check
from moss_author_set import entry, checked, read, write
from moss_author_scores import pixels, average, lab
from moss_print_gallery import table


def unseen(shape, boxes):
    h, w = shape
    area = np.ones(shape, bool)
    for x, y, width, height in boxes:
        check(0 <= x < x+width <= w and 0 <= y < y+height <= h)
        area[y:y+height, x:x+width] = False
    check(area.any() and not area.all())
    return area


def colour_scores(truth, predicted, area):
    check(truth.shape == predicted.shape == area.shape+(3,) and area.dtype == bool)
    target = lab(truth)
    output = lab(predicted)
    middle = area & (target[:,:,0] > 12) & (target[:,:,0] < 95)
    c = np.linalg.norm(target[:,:,1:], axis=2)
    s = np.linalg.norm(output[:,:,1:], axis=2)
    delta = output-target
    return dict(ab_error=average(np.linalg.norm(delta[:,:,1:], axis=2)[middle]),
                de76=average(np.linalg.norm(delta, axis=2)[middle]),
                missed_pct=average(100.*(s[(c>12) & area]<5)), chroma=average(s[middle]),
                truth_chroma=average(c[middle]))


def report(source, extra):
    exp = read(source/'experiment.json')
    plan = read(checked(exp['plan'], ROOT/'Logs'))
    lock = read(checked(plan['study'], ROOT/'Logs'))
    data = read(checked(lock['verified'], ROOT/'Logs'))
    rows = []
    for sample in plan['samples']:
        key = Path(sample['source']['file']).stem
        scores = local(source, Path(key)/'scores.json')
        proof = local(extra, Path(key)/'proof.json')
        raw, precise = read(scores), read(proof)
        check(precise['stamp']['input'] == entry(scores) and sample['source'] == raw['truth'])
        boxes = [r['crop'] for r in data['pairs'] if r['group']=='test' and r['source']==raw['truth']]
        truth = pixels(checked(raw['truth'], ROOT/'Logs'), 'RGB')
        area = unseen(truth.shape[:2], boxes)
        candidates = dict(raw['images'], precise=precise['image'])
        results = {k:colour_scores(truth, pixels(checked(ref, ROOT/'Logs'), 'RGB'), area)
                   for k,ref in candidates.items()}
        rows.append(dict(scores=entry(scores), proof=entry(proof), key=key, excluded=boxes,
                         kept_pct=round(float(area.mean()*100), 4), measures=results))
    check(len(rows) == len(data['split']['test']) and len({r['key'] for r in rows}) == len(rows))
    return dict(script=entry(Path(__file__)), plan=exp['plan'], pages=rows,
                means=table([r['measures'] for r in rows], ['raw','matched','foreign','precise']))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path)
    cli.add_argument('extra', type=Path)
    cli.add_argument('report', type=Path)
    args = cli.parse_args()
    cv2.setNumThreads(3)
    logs = ROOT/'Logs'
    result = report(local(logs,args.source), local(logs,args.extra))
    dest = local(logs,args.report)
    if dest.exists():
        check(read(dest) == result)
    else:
        write(dest, result)
    print(result['means'])
