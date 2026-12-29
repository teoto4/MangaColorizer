"""Prepare native scans and run only missing pages from an existing, reviewed story book."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]
from mip.runtime import local, digest
from mip.moss_native import full_geometry
from moss_story_report import read, trial


def prepare(root, work, dest):
    archive = read(dest/'Books.json')
    if (archive['notes'] != digest(work/'analysis-input.json')
            or archive['protocol'] != digest(work/'protocol.json')):
        raise ValueError('Changed book notes')
    entries = {}
    for book, data in archive['books'].items():
        folder = local(root/'input', root/data['folder'])
        for line in data['pages']:
            path = local(dest, Path(book)/'Analysis'/'Pages'/(line['page']+'.json'))
            if digest(path) != line['sha256']:
                raise ValueError('Annotation changed')
            page = read(path)
            key = page['key']
            original = local(folder, Path(page['file']))
            if not re.fullmatch(r'[\w-]+', key) or digest(original) != page['sha256'] or key in entries:
                raise ValueError('Ambiguous or modified original')
            scan = local(work, Path(key+'.png'))
            with Image.open(original) as image:
                mono = ImageOps.exif_transpose(image).convert('L')
            full_geometry(*mono.size)
            if not scan.exists():
                with scan.open('xb') as f:
                    mono.save(f, format='PNG')
            with Image.open(scan) as check:
                if (check.mode != 'L' or check.size != mono.size or check.tobytes() != mono.tobytes()
                        or list(check.size) != page['size']):
                    raise ValueError('Mismatched scan')
            entries[key] = dict(palette=page['palette_en'], story=page['scene_en'],
                                scan=digest(scan), file=page['sha256'])
    file = work/'book-run.json'
    if file.exists():
        if read(file) != entries:
            raise ValueError('Refusing to replace another study')
    else:
        with file.open('x', encoding='utf8') as f:
            json.dump(entries, f, ensure_ascii=False, indent=2)
    return entries


def verify(work, key, arm, entry, log):
    from moss_story_probe import instruction
    matches = re.findall(r'^SCENE_PROBE ([a-f0-9]{64})\s*$', log.read_text('utf8', errors='replace'), re.M)
    if len(matches) != 1:
        raise ValueError('Incomplete run. Inspect the log before resuming.')
    text, cfg = instruction(entry, arm)
    with Image.open(work/(key+'.png')) as im:
        size = list(im.size)
    trial(ROOT, matches[0], entry['scan'], dict(text=text, cfg=cfg), size)


def process(work, dest, arm, subset):
    entries = prepare(ROOT, work, dest)
    if subset and (set(subset) - set(entries) or len(subset) != len(set(subset))):
        raise ValueError('Unknown or repeated page')
    todo = subset or list(entries)
    manifest = work/'book-run.json'
    frozen = digest(manifest)
    for n, key in enumerate(todo, 1):
        if (work/'STOP').exists():
            print('Stopped between pages', flush=True)
            return
        if digest(manifest) != frozen or digest(work/(key+'.png')) != entries[key]['scan']:
            raise ValueError('Changed input')
        log = work/(key+'-'+arm+'.log')
        if log.exists():
            verify(work, key, arm, entries[key], log)
            print('Reused', key, arm, flush=True)
            continue
        partial = log.with_name('.'+uuid.uuid4().hex+'.pending')
        print(time.ctime(), n, '/', len(todo), key, arm, partial.name, flush=True)
        cmd = [sys.executable, '-B', '-u', '-X', 'utf8', str(ROOT/'tools/moss_story_probe.py'),
               str(manifest), key, arm]
        with partial.open('xb') as out:
            subprocess.run(cmd, check=True, stdout=out, stderr=subprocess.STDOUT, cwd=ROOT)
        verify(work, key, arm, entries[key], partial)
        if log.exists():
            raise FileExistsError(log)
        partial.rename(log)
    print(time.ctime(), 'Verified', len(todo), arm, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--arm', choices=['A', 'B', 'C', 'D', 'H'])
    cli.add_argument('--pages', nargs='+')
    args = cli.parse_args()
    base = local(ROOT/'Logs', args.work)
    folder = local(ROOT/'Result', args.output)
    if not args.arm:
        print(len(prepare(ROOT, base, folder)), 'scans')
    else:
        process(base, folder, args.arm, args.pages)
