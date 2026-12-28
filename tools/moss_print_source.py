"""Audit local ZIP/CBZ prints and freeze only explicitly reviewed full-colour pages.

Run SOURCE JOB to inventory numbered archive members in input/SOURCE. To freeze,
run SOURCE FRESH_JOB --review selection.json with that file in Logs/FRESH_JOB.
The local review lists approved one-based page numbers, archive SHA-256, work
group and split per volume. Group translations and sequels together by hand.
Images are never extracted under names supplied by an archive.
"""
import argparse
import hashlib
import io
import math
from pathlib import Path
import re
import sys
import zipfile

import cv2
import numpy as np
import PIL
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'engine')]
from mip.runtime import local
from moss_author_set import entry, checked, read, write
import moss_print_overlap as panels

VERSION = 'moss-print-source-1'
PARTS = ('train', 'validation', 'test')
IMAGES = {'.png', '.webp', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
NEAR = .75


def natural(name):
    return [int(s) if s.isdecimal() else s.casefold() for s in re.split(r'(\d+)', name)]


def member_bytes(book, member, limit=96 << 20):
    if book.getinfo(member).file_size > limit:
        raise ValueError('Oversized ZIP member')
    return book.read(member)


def decode(payload):
    with Image.open(io.BytesIO(payload)) as im:
        if im.width * im.height > 40_000_000 or getattr(im, 'n_frames', 1) != 1:
            raise ValueError('Expected a single, bounded print')
        if 'A' in im.getbands() or 'transparency' in im.info:
            if im.convert('RGBA').getchannel('A').getextrema()[0] != 255:
                raise ValueError('Transparent print needs manual review')
        return im.convert('RGB')


def describe(image):
    rgb = np.asarray(image)
    r, g, b = cv2.split(rgb)
    chroma = cv2.subtract(cv2.max(cv2.max(r, g), b), cv2.min(cv2.min(r, g), b))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (48, 56), interpolation=cv2.INTER_AREA).astype('f')
    small -= small.mean()
    small /= max(float(np.linalg.norm(small)), .001)
    details = dict(size=list(image.size), rgb_sha256=hashlib.sha256(rgb).hexdigest(),
                   colour_share=round(float((chroma > 12).mean()), 6),
                   white_share=round(float((gray > 246).mean()), 6),
                   luminance_std=round(float(gray.std()), 3))
    return details, small.ravel()


def similar(vectors, names):
    # Candidate screen for changed lettering. Verify selected panels separately.
    a = np.stack(vectors)
    hits = []
    for start in range(0, len(a), 128):
        scores = a[start:start + 128] @ a.T
        for row, col in zip(*np.where(scores >= NEAR)):
            i = start + int(row)
            if i < col:
                hits.append(dict(first=names[i], second=names[col],
                                 correlation=round(min(float(scores[row, col]), 1.), 6)))
    return hits


def tags(book):
    import json
    if 'meta.json' not in book.namelist():
        return {}
    meta = json.loads(member_bytes(book, 'meta.json', 2 << 20).decode('utf-8-sig'))
    if not isinstance(meta, dict) or not isinstance(meta.get('tags'), list):
        return {}
    return {kind: [t['name'] for t in meta['tags'] if isinstance(t, dict)
                   and t.get('type') == kind and isinstance(t.get('name'), str)]
            for kind in ('language', 'group', 'artist')}


def inventory(directory):
    archives = sorted((p for p in directory.iterdir() if p.suffix.lower() in ('.zip', '.cbz')),
                      key=lambda x: natural(x.name))
    if not archives:
        raise ValueError('No print archives')
    volumes, names, vectors = {}, [], []
    for i, path in enumerate(archives):
        path = local(directory, path)
        volume = f'volume{i:02}'
        book_spec = entry(path)
        with zipfile.ZipFile(path) as book:
            members = book.namelist()
            if len(set(members)) != len(members):
                raise ValueError('Duplicate ZIP member name')
            members = sorted((m for m in members if Path(m).suffix.lower() in IMAGES),
                             key=natural)
            if not members:
                raise ValueError('No print members')
            pages = []
            for n, member in enumerate(members, 1):
                payload = member_bytes(book, member)
                with decode(payload) as image:
                    info, vector = describe(image)
                key = f'{volume}/{n:03}'
                pages.append(dict(key=key, number=n, member=member,
                                  member_sha256=hashlib.sha256(payload).hexdigest(), **info))
                names.append(key)
                vectors.append(vector)
            volumes[volume] = dict(archive=book_spec, metadata=tags(book), pages=pages)
    return dict(schema=VERSION, program=entry(Path(__file__)), pillow=PIL.__version__,
                opencv=cv2.__version__, numpy=np.__version__, volumes=volumes,
                threshold=NEAR, similar=similar(vectors, names))


def selected(catalog, review):
    if review.get('approved') is not True:
        raise ValueError('Explicit review required')
    result, groups, keys, pixels, archives = [], {}, set(), set(), set()
    for volume, choice in review['volumes'].items():
        source = catalog['volumes'][volume]
        archive = source['archive']
        if choice['sha256'] != archive['sha256'] or archive['sha256'] in archives:
            raise ValueError('Archive changed or repeated')
        archives.add(archive['sha256'])
        split, group = choice['split'], choice['group']
        if not isinstance(group, str) or not group.strip() or split not in PARTS:
            raise ValueError('Missing work or invalid split')
        if groups.setdefault(group.strip().casefold(), split) != split:
            raise ValueError('Work crosses split')
        for n in choice['pages']:
            if type(n) is not int or not 1 <= n <= len(source['pages']):
                raise ValueError('Invalid page number')
            page = source['pages'][n-1]
            if page['colour_share'] < .025 or page['luminance_std'] < 8:
                raise ValueError('Insufficient colour or detail')
            if page['rgb_sha256'] in pixels:
                raise ValueError('Identical print pixels')
            pixels.add(page['rgb_sha256'])
            keys.add(page['key'])
            result.append(dict(**page, volume=volume, group=group, split=split, archive=archive))
    for hit in catalog['similar']:
        if hit['first'] in keys and hit['second'] in keys:
            raise ValueError('Similar selected compositions: ' + str(hit))
    if any(sum(row['split'] == part for row in result) < 2 for part in PARTS):
        raise ValueError('Need two or more reviewed prints in each split')
    return sorted(result, key=lambda x: (PARTS.index(x['split']), x['volume'], x['number']))


def originals(rows):
    paths = {}
    for row in rows:
        volume = row['volume']
        if volume not in paths:
            paths[volume] = checked(row['archive'], ROOT / 'input')
        with zipfile.ZipFile(paths[volume]) as book:
            payload = member_bytes(book, row['member'])
        if hashlib.sha256(payload).hexdigest() != row['member_sha256']:
            raise ValueError('Changed archive member')
        with decode(payload) as image:
            if list(image.size) != row['size'] or hashlib.sha256(image.tobytes()).hexdigest() != row['rgb_sha256']:
                raise ValueError('Changed print pixels')
            yield image


def check_panels(rows):
    bank = []
    count, matches = 0, []
    for row, image in zip(rows, originals(rows)):
        gray = np.asarray(image.convert('L'))
        features = panels.landmarks(gray)
        for previous, other, landmarks in bank:
            if previous['split'] == row['split']:
                continue
            count += 1
            evidence = panels.overlap(gray, other, features, landmarks)
            if evidence:
                matches.append(dict(first=previous['key'], second=row['key'], evidence=evidence))
        bank.append((row, gray, features))
    return dict(checked=count, matches=matches, code=entry(Path(panels.__file__)),
                method=panels.VERSION, opencv=cv2.__version__)


def export(rows, folder):
    cols, w, h = 7, 164, 230
    sheet = Image.new('RGB', (cols*w, math.ceil(len(rows)/cols)*(h+18)), (24, 29, 39))
    draw = ImageDraw.Draw(sheet)
    colours = dict(train='#50d5b1', validation='#f1de78', test='#f18dab')
    base = folder / 'pages'
    base.mkdir()
    for i, (row, image) in enumerate(zip(rows, originals(rows))):
        dest = base / (row['key'] + '.png')
        dest.parent.mkdir(exist_ok=True)
        with dest.open('xb') as stream:
            image.save(stream, 'PNG', compress_level=2)
        with Image.open(dest) as saved:
            if saved.mode != 'RGB' or saved.size != image.size or saved.tobytes() != image.tobytes():
                raise ValueError('PNG conversion altered original')
        row['source'] = entry(dest)
        x, y = (i % cols)*w, (i // cols)*(h+18)
        image.thumbnail((w-3, h-2))
        sheet.paste(image, (x, y))
        label = f"{row['split']} - {row['volume'][6:]}/{row['number']:03}"
        draw.text((x+3, y+h), label, fill=colours[row['split']])
    contact = folder / 'contact.jpg'
    with contact.open('xb') as stream:
        sheet.save(stream, 'JPEG', quality=90)
    return entry(contact)


def run(directory, folder, review_file=None):
    cv2.setNumThreads(1)
    folder.mkdir(parents=True, exist_ok=True)
    if any((folder / p).exists() for p in ('inventory.json', 'pages', 'contact.jpg', 'manifest.json')):
        raise ValueError('Use a fresh output directory')
    record = inventory(directory)
    report = folder / 'inventory.json'
    write(report, record)
    print(sum(len(v['pages']) for v in record['volumes'].values()), 'prints,',
          len(record['similar']), 'similar pairs', flush=True)
    if review_file is None:
        return
    review = entry(review_file)
    rows = selected(record, read(checked(review, folder)))
    overlap = check_panels(rows)
    if overlap['matches']:
        write(folder / 'rejected.json', overlap)
        raise ValueError('Reused panel across splits')
    contact = export(rows, folder)
    split = {part: [r['source'] for r in rows if r['split'] == part] for part in PARTS}
    write(folder / 'manifest.json', dict(schema=VERSION, program=record['program'],
          inventory=entry(report), review=review, overlap=overlap, pages=rows, split=split, contact=contact))
    print({k:len(v) for k,v in split.items()}, overlap['checked'], 'panel comparisons')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path, help='Directory relative to input')
    cli.add_argument('job', type=Path, help='Fresh folder relative to Logs')
    cli.add_argument('--review', type=Path, help='Reviewed selection relative to job directory')
    args = cli.parse_args()
    job = local(ROOT / 'Logs', args.job)
    run(local(ROOT / 'input', args.source), job, local(job, args.review) if args.review else None)
