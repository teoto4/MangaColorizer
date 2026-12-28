"""Freeze local RGB prints for moss_author_cache/train/render without an existing profile.

The job contains manifest.json and pages/. Optional --selection names a JSON
object with train, validation and test lists of paths relative to pages/.
The lists may only remove pages from the pre-audited split.
"""
import argparse
import hashlib
from itertools import combinations
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]
from mip.runtime import digest, local
import moss_author_set as author
import moss_print_overlap as overlap

PARTS = ('train', 'validation', 'test')
SHAPE = (560, 672)
MODES = ('gray', 'paper', 'screen', 'ink')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def select(job, manifest, selection=None):
    """Keep the original order and ownership of explicitly selected pages."""
    split = manifest['split']
    audit = manifest['overlap']
    count = sum(len(split[a])*len(split[b]) for a, b in combinations(PARTS, 2))
    require(audit['method'] == overlap.VERSION and audit['code'] == author.entry(Path(overlap.__file__))
            and audit['checked'] == count and audit['matches'] == [], 'Missing or failed panel overlap audit')
    if selection is not None:
        require(set(selection) == set(PARTS) and all(isinstance(s, list) for s in selection.values()),
                'Specify train, validation and test lists')
    pages = local(job, Path('pages'))
    rows = {r['source']['file']: r for r in manifest['pages']}
    require(len(rows) == len(manifest['pages']), 'Repeated manifest path')
    chosen = {}
    owners = {}
    for part in PARTS:
        chosen[part] = []
        for source in split[part]:
            row = rows.pop(source['file'], None)
            require(row and row['source'] == source and row['split'] == part, 'Inconsistent manifest split')
            path = local(pages, ROOT/source['file'])
            name = path.relative_to(pages).as_posix()
            require(path.relative_to(ROOT).as_posix() == source['file'], 'Expected a canonical local page')
            if selection is not None and name not in selection[part]:
                continue
            for kind, value in [('work', row['group']), ('archive', row['archive']['sha256'])]:
                key = (kind, value.strip().casefold())
                require(key[1] and owners.setdefault(key, part) == part, f'Cross-split {kind}: {name}')
            chosen[part].append(row)
        if selection is not None:
            require(len(chosen[part]) == len(selection[part]), f'Unknown, repeated or reassigned {part} page')
    require(not rows, 'Unexpected pages outside split')
    author.check_split({p: [r['source'] for r in chosen[p]] for p in PARTS})
    return chosen


def windows(rgb, train):
    """Rank unscaled windows by distributed strokes and midtones. Only train sees chroma."""
    height, width = rgb.shape[:2]
    w, h = SHAPE
    require(width >= w and height >= h, 'Undersized print')
    gray = author.grayscale(rgb, 'gray')
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), 45, 105)
    masks = [(edges > 0, .045), ((gray > 30) & (gray < 238), .65)]
    if train:
        masks.append((np.ptp(rgb, axis=2) > 12, .55))
    # Cap each 4x4 cell's contribution so dense text in one corner cannot win alone.
    xs = np.unique(np.linspace(0, width-w, 7).round().astype(int))
    ys = np.unique(np.linspace(0, height-h, 9).round().astype(int))
    x, y = [a.ravel() for a in np.meshgrid(xs, ys)]
    u = x[:, None, None] + np.arange(5)[None, None, :]*(w//4)
    v = y[:, None, None] + np.arange(5)[None, :, None]*(h//4)
    scores = np.zeros(len(x))
    valid = np.ones(len(x), bool)
    for (mask, cap), floor in zip(masks, (.002, .05, .025)):
        sums = cv2.integral(mask.astype('uint8'))[v, u]
        density = np.diff(np.diff(sums, axis=1), axis=2) / ((w//4)*(h//4))
        valid &= density.mean(axis=(1, 2)) >= floor
        scores += np.minimum(density/cap, 1.).mean(axis=(1, 2))
    ids = np.flatnonzero(valid)
    require(ids.size, 'No detailed window')
    if train:
        pairs = [(i, j) for i, j in combinations(ids, 2) if abs(x[i]-x[j]) >= w or abs(y[i]-y[j]) >= h]
        require(pairs, 'Need two disjoint detailed colour windows')
        picked = max(pairs, key=lambda p: scores[p[0]] + scores[p[1]] + .5*min(scores[p[0]], scores[p[1]]))
    else:
        picked = [max(ids, key=lambda i: (scores[i], -abs(2*x[i]+w-width)-abs(2*y[i]+h-height)))]
    return [[int(x[i]), int(y[i]), w, h] for i in picked]


def prepare(job, selection=None):
    job = local(ROOT/'Logs', job)
    require(job != (ROOT/'Logs').resolve(), 'Use a separate job directory')
    require(not (job/'set.json').exists() and not (job/'pairs').exists(), 'Study already exists')
    manifest = local(job, Path('manifest.json'))
    spec = author.entry(manifest)
    allow = author.entry(local(job, selection)) if selection is not None else None
    chosen = select(job, author.read(manifest), author.read(author.checked(allow, job)) if allow else None)
    split = {part: [r['source'] for r in chosen[part]] for part in PARTS}
    split['evaluation'] = []
    seen = set()
    pairs = []
    # Only publish the set after all PNGs and split checks have succeeded.
    with TemporaryDirectory(dir=job) as tmp:
        staging = Path(tmp)
        for part in PARTS:
            for i, row in enumerate(chosen[part]):
                path = author.checked(row['source'], job/'pages')
                with Image.open(path) as image:
                    require(image.format == 'PNG' and image.mode == 'RGB' and list(image.size) == row['size'],
                            'Changed print geometry or colour mode')
                    rgb = np.asarray(image)
                key = hashlib.sha256(rgb).digest()
                require(key not in seen, 'Duplicate RGB pixels')
                seen.add(key)
                try:
                    boxes = windows(rgb, part == 'train')
                except ValueError as exc:
                    raise ValueError(f'{path.relative_to(job)}: {exc}') from exc
                for j, (x, y, w, h) in enumerate(boxes):
                    target = rgb[y:y+h, x:x+w]
                    mode = MODES[(i+2*j) % len(MODES)] if part == 'train' else 'gray'
                    ref = author.grayscale(target, mode)
                    folder = Path('pairs')/f'{part}-{i:03d}-{j}'
                    (staging/folder).mkdir(parents=True)
                    pair = dict(group=part, page=i, source=row['source'], crop=[x, y, w, h], mode=mode)
                    for field, name, data in [('scan', 'scan.png', ref), ('target', 'colour.png', target)]:
                        file = folder/name
                        Image.fromarray(data).save(staging/file, compress_level=2)
                        pair[field] = dict(file=(job/file).relative_to(ROOT).as_posix(), sha256=digest(staging/file))
                    pairs.append(pair)
        require(spec == author.entry(manifest), 'Manifest changed during preparation')
        study = dict(version=1, schema='moss-print-pairs-1', shape=list(SHAPE), spec=spec, filter=allow,
                     code=author.entry(Path(__file__)), reference=author.entry(Path(author.__file__)),
                     opencv=cv2.__version__, candidates=[], selection=[], split=split, pairs=pairs)
        author.write(staging/'set.json', study)
        (staging/'pairs').rename(job/'pairs')
        (staging/'set.json').rename(job/'set.json')
    return study


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job', type=Path, help='Directory relative to Logs')
    cli.add_argument('--selection', type=Path, help='Explicit subset JSON relative to job')
    args = cli.parse_args()
    cv2.setNumThreads(3)
    result = prepare(args.job, args.selection)
    for part in PARTS:
        indices = [i for i, pair in enumerate(result['pairs']) if pair['group'] == part]
        print(part, len(result['split'][part]), 'pages,', len(indices), 'pairs, indices', indices[0], '..', indices[-1])
