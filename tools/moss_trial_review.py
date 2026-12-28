"""Paired CPU evidence for native colour trials. Landmark files are local review data only."""
import json
from pathlib import Path
import sys
import argparse

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
import cv2
from mip.runtime import local, digest
from mip.cloth_book import ensure, child
from mip.moss_light import luma
from moss_side_trial import read, save
from moss_author_scores import metrics, lab, pixels
from moss_print_proof import hold_tone


def strict(base, proposed, allowed, protected, candidates):
    """Test unanimity between the three size variants on already scored proposals."""
    ensure(base.dtype == proposed.dtype == np.uint8 and base.shape == proposed.shape == allowed.shape+(3,)
           and protected.shape == allowed.shape and allowed.dtype == protected.dtype == bool, 'Invalid images')
    yes, no = np.zeros_like(allowed), protected.copy()
    for record in candidates:
        x,y,u,v = record['box']
        ensure(0 <= x < u <= yes.shape[1] and 0 <= y < v <= yes.shape[0], 'Box outside grid')
        if record['reason'] != 'supported':
            continue
        target = yes if set(record['voters']) == {'medium','xl','nano'} else no
        target[y:v,x:u] = True
    support = yes & ~no & allowed
    result = base.copy()
    result[support] = proposed[support]
    ensure(np.array_equal(luma(base),luma(result)), 'Strict edit changed luma')
    return result


def spot(m, x, y, radius):
    ensure(type(x) is int and type(y) is int and type(radius) is int and radius >= 0 and
           x >= radius and x+radius < m.shape[1] and y >= radius and y+radius < m.shape[0],
           'Invalid landmark')
    p = m[y-radius:y+radius+1,x-radius:x+radius+1]
    yy,xx = np.ogrid[-radius:radius+1,-radius:radius+1]
    return p[xx*xx+yy*yy <= radius*radius]


def evidence(data, marks):
    """Point hits are neither mask IoU nor instance-level recall."""
    guard = data['protected']
    h,w = guard.shape
    for group in ('visible','avoid','masks'):
        for x,y,n in marks.get(group,[]):
            ensure(type(x) is int and type(y) is int and 0 <= x < w and 0 <= y < h and
                   (group != 'visible' or n in (1,2,3)), 'Invalid point or class')
    checks = {}
    for family in ('nano_scan','medium_scan','xl_scan','nano_raw','medium_raw','xl_raw','vote'):
        planes = {n:data[f'{family}_{n}'] for n in (1,2,3) if f'{family}_{n}' in data}
        limit = 146 if family == 'vote' else 128
        hits = [bool(n in planes and planes[n][y,x] >= limit) for x,y,n in marks.get('visible',[])]
        avoid = [any(part[y,x] >= limit for part in planes.values()) for x,y,_ in marks.get('avoid',[])]
        hidden = [any(part[y,x] >= limit for part in planes.values()) for x,y,_ in marks.get('masks',[])]
        checks[family] = dict(visible=hits, unrelated=avoid, hidden=hidden)
    checks['guard'] = [bool(guard[y,x]) for x,y,_ in marks.get('masks',[])]
    return checks


def audit(gray, control, candidate, samples, block):
    ensure(candidate.shape == control.shape == gray.shape+(3,) and block.shape == gray.shape, 'Invalid alignment')
    stats = metrics(gray,candidate)
    diff = np.any(candidate != control, axis=-1)
    ab = lab(candidate)[:,:,1:]
    groups = {}
    for group in ('skin','hair','masks','detail','avoid','paper','skin2'):
        points = samples.get(group,[])
        if not points:
            continue
        centers = np.array([np.median(spot(ab,*p),axis=0) for p in points])
        spread = np.linalg.norm(centers-np.median(centers,axis=0),axis=1)
        groups[group] = dict(ab=centers.round(3).tolist(),
                             median_c=round(float(np.median(np.linalg.norm(centers,axis=1))),3),
                             mean_distance=round(float(spread.mean()),3),
                             changed=[int(spot(diff,*p).sum()) for p in points])
    ldiff = np.abs(luma(control)-luma(candidate))
    return dict(raw=stats, changed=int(diff.sum()), protected_changes=int((block&diff).sum()),
                max_delta_y=float(ldiff.max()), groups=groups)


def regions(control, proposed, restricted, independent, candidates):
    """Measure disagreement inside the actual edit, with no transfer or decision based on a critic."""
    ensure(control.shape == proposed.shape == restricted.shape == independent.shape and
           control.ndim == 3 and control.shape[-1] == 3, 'Grid mismatch for regions')
    diff = np.any(control != proposed, axis=2)
    remaining = np.any(control != restricted, axis=2)
    ensure(not np.any(remaining & ~diff) and np.array_equal(restricted[remaining], proposed[remaining]),
           'Restricted mask introduced a new edit')
    rows = []
    for rec in candidates:
        if rec['reason'] != 'supported':
            continue
        x,y,u,v = rec['box']
        ensure(0 <= x < u <= diff.shape[1] and 0 <= y < v <= diff.shape[0], 'Outside region')
        area = np.s_[y:v,x:u]
        selected = diff[area]
        n = int(selected.sum())
        if not n:
            continue
        def chroma(image):
            ab = lab(image[area])[:,:,1:][selected]
            return round(float(np.median(np.linalg.norm(ab,axis=1))),3)
        rows.append(dict(box=rec['box'], voters=rec['voters'], modified=n,
                         kept=int(remaining[area].sum()), fan=chroma(control), local=chroma(proposed),
                         strict=chroma(restricted), qwen=chroma(independent)))
    return rows


def ref(path):
    return {'file':path.relative_to(ROOT).as_posix(), 'sha256':digest(path)}


def lookup(record):
    path = local(ROOT,Path(record['file']))
    ensure(path.is_file() and any(path.is_relative_to((ROOT/q).resolve()) for q in ('Logs','Result'))
           and digest(path) == record['sha256'], 'Missing or changed input')
    return path


def paired(files, observer):
    """Prevent same-sized output from another scan or recipe entering the comparison."""
    source = digest(files['gray'])
    first = files['oldraw']
    accepted = first.with_name('accepted.json')
    proof = read(accepted)
    seed = read(first.with_name('native.json'))['receipt']['seed']
    ensure(source == proof['scan'] and proof['raw'] == digest(first) == observer['recipe']['prior']
           and proof['native'] == digest(first.with_name('native.json')), 'Missing prior evidence')
    receipts = {'oldraw':ref(accepted)}
    for tag,file in files.items():
        if tag in ('gray','fan','oldraw','local'):
            continue
        path = file.with_name('trial.json')
        record = read(path)
        cfg = record['recipe']
        ensure(digest(file) == record.get('sha256',record.get('raw')), 'Unverified output')
        if tag == 'seinen':
            native = file.with_name('native.json')
            info = read(native)
            ensure(record['native'] == digest(native) and info['source'] == source and
                   cfg['prior'] == digest(accepted) and cfg['reference'] == proof['hint'] and
                   info['receipt']['seed'] == seed and cfg['extra'] == tag,
                   'Different paired MOSS settings')
        else:
            ensure(cfg['scan'] == source and cfg['source'] == proof['source'] and
                   cfg.get('config',cfg)['seed'] == seed, 'Different scan or seed')
            if tag == 'qwen':
                ensure(cfg.get('model') == 'Qwen-Image-2.1', 'Unexpected independent model')
            else:
                ensure(cfg['hint'] == proof['hint'] and cfg['config']['variant'] == tag.removesuffix('65'),
                       'Wrong XL condition')
        receipts[tag] = ref(path)
    return receipts


def analyze(plan, destination):
    cfg = read(plan)
    marks = read(lookup(cfg['marks']))
    cv2.setNumThreads(3)
    destination.mkdir(parents=True,exist_ok=False)
    report = dict(plan=ref(plan), script=ref(Path(__file__)), pages={})
    for key, spec in cfg['pages'].items():
        folder = child(destination, key)
        folder.mkdir(exist_ok=False)
        files = {tag:lookup(r) for tag,r in spec['inputs'].items()}
        gray = pixels(files['gray'], 'L')
        base = pixels(files['fan'],'RGB')
        trial = read(lookup(spec['observer']))
        receipts = paired(files, trial)
        ensure(trial['recipe']['baseline'] == digest(files['fan']) and trial['recipe']['scan'] == digest(files['gray'])
               and trial['sha256'] == digest(files['local']) and trial['masks'] == spec['masks']['sha256'],
               'Visibility experiment is not paired')
        with np.load(lookup(spec['masks']),allow_pickle=False) as data:
            guard = data['protected']
            observations = evidence(data, marks[key])
            result = strict(base, pixels(files['local'],'RGB'), data['allowed'], guard,
                            trial['report']['candidates'])
        strict_path = folder/'strict.png'
        Image.fromarray(result).save(strict_path)
        files['strict'] = strict_path
        scores = {}
        for tag, path in files.items():
            if tag == 'gray':
                continue
            rgb = pixels(path,'RGB')
            row = audit(gray, base, rgb, marks[key], guard)
            # Same renderer across every colour source. Do not rank line retention after projection.
            aligned = hold_tone(gray, rgb)
            ensure(np.array_equal(luma(aligned),gray), 'Tone change in aligned view')
            image = child(folder,tag+'-aligned.png')
            Image.fromarray(aligned).save(image)
            row.update(raw_file=ref(path), aligned=ref(image))
            scores[tag] = row
            print(key, tag, row['raw']['stroke_pct'], row['raw']['chroma'], flush=True)
        edits = regions(base,pixels(files['local'],'RGB'),result,pixels(files['qwen'],'RGB'),
                        trial['report']['candidates']) if 'qwen' in files else []
        report['pages'][key] = dict(size=list(gray.shape[::-1]), gray=ref(files['gray']),
                                    review=observations, versions=scores, edits=edits, receipts=receipts)
    save(destination/'report.json',report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    analyze(local(ROOT/'Logs',args.plan), local(ROOT/'Logs',args.output))
