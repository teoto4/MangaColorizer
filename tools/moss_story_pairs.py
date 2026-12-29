"""Local pseudo-label study. Hold out entire scans before choosing native patches."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import uuid

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]
from mip.runtime import local, digest, fingerprint


def split_scans(files):
    split = dict(train=[], validation=[], test=[], evaluation=[])
    observed = set()
    for key, group, file in files:
        if group not in ('train', 'validation', 'test') or not re.fullmatch(r'[\w-]+', key):
            raise ValueError('Bad study ID or group')
        with Image.open(file) as im:
            if im.mode != 'L' or im.format != 'PNG':
                raise ValueError('Expected native monochrome input')
            signature = fingerprint([im.width, im.height, hashlib.sha256(im.tobytes()).hexdigest()])
        if signature in observed:
            raise ValueError('Duplicate pixels within the study')
        observed.add(signature)
        split[group].append(dict(page=key, sha256=digest(file), pixels=signature))
    if not all(split[k] for k in ('train', 'validation', 'test')):
        raise ValueError('Need train, validation and independent test')
    return split


def receipt(folder, source):
    trial, raw = folder/'trial.json', folder/'raw.png'
    data = json.loads(trial.read_bytes())
    recipe = data['recipe']
    if (fingerprint(recipe) != folder.name or recipe['source'] != source
            or recipe.get('adapter') or recipe.get('hint') or digest(raw) != data['sha256']
            or digest(folder/'native.json') != data['native']):
        raise ValueError('Expected unadapted, verified native teacher output')
    return raw, dict(trial=folder.name, sha256=data['sha256'], prompt=recipe['prompt'])


def compile_pairs(root, work, spec, dest):
    if dest.exists():
        raise FileExistsError(dest)
    config = json.loads(spec.read_bytes())
    manifest = json.loads((work/'book-run.json').read_bytes())
    split = split_scans((k, row['group'], local(work, Path(k+'.png'))) for k, row in config.items())
    tmp = dest.with_name('.pairs-'+uuid.uuid4().hex)
    tmp.mkdir()
    entries = []
    teachers = {}
    seen = set()
    for group, records in split.items():
        for source in records:
            key = source['page']
            item = config[key]
            if manifest[key]['scan'] != source['sha256']:
                raise ValueError('Different source scan')
            if group == 'test':
                if item.keys() != {'group'}:
                    raise ValueError('No targets or crops on held-out pages')
                continue
            if not re.fullmatch('[a-f0-9]{64}', item['teacher']) or not item['boxes']:
                raise ValueError('Invalid teacher')
            raw, info = receipt(local(root/'Logs/scene-moss', Path(item['teacher'])), source['sha256'])
            teachers[key] = info
            with Image.open(work/(key+'.png')) as scan, Image.open(raw) as color:
                if scan.size != color.size or color.mode != 'RGB':
                    raise ValueError('Teacher size mismatch')
                for box in item['boxes']:
                    x, y, w = box
                    if (not all(type(n) is int for n in box) or w not in (384, 512)
                            or x < 0 or y < 0 or x+w > scan.width or y+w > scan.height):
                        raise ValueError('Use native squares within the scan')
                    row = dict(group=group, source=source, box=box)
                    for tag, img in [('scan', scan), ('target', color)]:
                        name = f'{len(entries):03}-{tag}.png'
                        patch = img.crop((x, y, x+w, y+w))
                        with (tmp/name).open('xb') as f:
                            patch.save(f, format='PNG')
                        row[tag] = dict(file=(dest/name).relative_to(root).as_posix(), sha256=digest(tmp/name))
                    if row['scan']['sha256'] in seen:
                        raise ValueError('Duplicate patch')
                    seen.add(row['scan']['sha256'])
                    entries.append(row)
    data = dict(version='synthetic-study/1', labels='synthetic MOSS, not artist colours',
                manifest=digest(work/'book-run.json'), spec=digest(spec), split=split, teachers=teachers,
                pairs=entries, code=digest(Path(__file__)))
    with (tmp/'set.json').open('x', encoding='utf8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.rename(dest)
    return len(entries)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work', type=Path)
    cli.add_argument('spec', type=Path)
    cli.add_argument('name', type=Path)
    args = cli.parse_args()
    base = local(ROOT/'Logs', args.work)
    print(compile_pairs(ROOT, base, local(base, args.spec), local(base, args.name)), 'pairs')
