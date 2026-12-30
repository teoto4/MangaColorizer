"""Produce a separate print experiment for a checked story_release page, CPU only."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, __version__ as PILLOW

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'engine'), str(ROOT / 'tools')]

import story_release as release
from mip import ink_restore
from mip.runtime import digest, local


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _image(path, expected, size, mode):
    data = path.read_bytes()
    if _hash(data) != expected:
        raise ValueError(f'Content mismatch for {path.name}')
    with Image.open(io.BytesIO(data)) as im:
        if (im.format != 'PNG' or im.mode != mode or list(im.size) != size or
                im.n_frames != 1 or 'transparency' in im.info or im.getexif().get(274, 1) != 1):
            raise ValueError('Expected the opaque, native release scan and RAW')
        return np.asarray(im)


def _png(pixels):
    stream = io.BytesIO()
    Image.fromarray(pixels).save(stream, format='PNG')
    data = stream.getvalue()
    with Image.open(io.BytesIO(data)) as check:
        if not np.array_equal(pixels, np.asarray(check)):
            raise ValueError('PNG verification failed')
    return data


def mask(shape, lines, bars):
    """Use the scan's text boxes (right/bottom exclusive) and protected quadrangles."""
    if not isinstance(lines, list) or not isinstance(bars, list):
        raise ValueError('Missing protection lists')
    h, w = shape
    result = np.zeros(shape, np.uint8)
    for row in lines:
        x, y, right, bottom = row['box']
        if (not all(type(v) is int for v in (x, y, right, bottom))
                or not (0 <= x < right <= w and 0 <= y < bottom <= h)):
            raise ValueError('Invalid text box')
        result[max(0, y-4):bottom+4, max(0, x-4):right+4] = 1
    for row in bars:
        points = row['p']
        if len(points) != 4 or any(type(a) is not int or type(b) is not int or
                                   not (0 <= a < w and 0 <= b < h) for a, b in points):
            raise ValueError('Invalid protected polygon')
        quad = np.int32(points)
        if not cv2.isContourConvex(quad):
            raise ValueError('Expected a convex protected polygon')
        cv2.fillConvexPoly(result, quad, 1)
    return result.astype(bool)


def _inputs(job, number, guard):
    file = f'{number:03}'
    plan_data = local(job, Path('plan.json')).read_bytes()
    plan = json.loads(plan_data)
    edition = release.read(local(job, Path('edition.json')))
    if (plan['version'] != 'reading-release/1' or edition['plan'] != _hash(plan_data)
            or not 1 <= number <= len(plan['pages']) == len(edition['pages'])):
        raise ValueError('Unknown edition or page')
    source = plan['pages'][number-1]
    raw = edition['pages'][number-1]
    saved = release.read(local(job, Path('proof') / (file+'.json')))
    if (saved != raw or raw['file'] != file+'.png' or
            not (raw['action'] == source['action'] == 'color') or
            not (raw['index'] == source['index'] == guard['n'] == number) or
            not (raw['source'] == source['sha256'] == guard['source']) or
            raw['sha256'] != guard['raw'] or raw['size'] != source['size']):
        raise ValueError('Wrong scan, RAW or protection record')
    scan = _image(local(job, Path('scans') / raw['file']), source['scan'], source['size'], 'L')
    rgb = _image(local(job, Path('Raw') / raw['file']), raw['sha256'], source['size'], 'RGB')
    return scan, rgb, dict(number=number, plan=edition['plan'], size=raw['size'],
                           source=raw['source'], scan=source['scan'], raw=raw['sha256'])


def experiment(job, number, guard_file, output):
    """Create one immutable preview. No modification of a book, scan or RAW."""
    guard_data = guard_file.read_bytes()
    guard = json.loads(guard_data)
    scan, rgb, info = _inputs(job, number, guard)
    protected = mask(scan.shape, guard['lines'], guard['bars'])
    page = ink_restore.restore(scan, rgb, protected)
    tone = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    delta = cv2.absdiff(rgb, page).max(axis=2)
    if np.any(delta[protected | (tone >= ink_restore.LIGHT)]) or np.any(page > rgb):
        raise ValueError('Ink isolation check failed')
    encoded, change = _png(page), _png(delta)
    info.update(version=ink_restore.VERSION, guard=_hash(guard_data),
                code={name: digest(ROOT/name) for name in
                      ('tools/story_ink.py', 'engine/mip/ink_restore.py', 'engine/registration.py')},
                libraries=dict(numpy=np.__version__, opencv=cv2.__version__, pillow=PILLOW),
                page=_hash(encoded), change=_hash(change), changed=int(np.count_nonzero(delta)),
                protected=int(protected.sum()), bright=int((tone >= ink_restore.LIGHT).sum()))
    # Create a new directory per run. Refuse collisions, even with an older experiment.
    output.mkdir(parents=True, exist_ok=False)
    release.exclusive(output/'page.png', encoded)
    release.exclusive(output/'change.png', change)
    release.write(output/'receipt.json', info)
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True, help='Completed job, relative to Logs')
    parser.add_argument('--page', type=int, required=True, help='One-based page in plan.json')
    parser.add_argument('--guard', type=Path, required=True, help='Protection JSON, relative to Logs')
    parser.add_argument('--out', type=Path, required=True, help='New directory relative to Result')
    args = parser.parse_args()
    cv2.setNumThreads(3)
    print(json.dumps(experiment(local(ROOT/'Logs', args.job), args.page,
                                local(ROOT/'Logs', args.guard), local(ROOT/'Result', args.out))))
