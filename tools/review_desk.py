"""Assemble an offline review from an explicit local selection. No model calls."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from urllib.parse import quote

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_suffix('.html')
PICTURES = {'.png', '.jpg', '.jpeg', '.webp'}
READABLE = PICTURES | {'.html', '.md', '.txt', '.json'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checksum(path):
    h = sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def within(root, name):
    link = Path(name)
    require(not link.drive and not link.root and '..' not in link.parts and ':' not in str(name),
            'Use a relative local path')
    path = (root / link).resolve(strict=True)
    require(path.is_relative_to(root.resolve()) and path.is_file(), 'Outside project or not a file')
    return path


def keyed(rows):
    keys = [row['id'] for row in rows]
    require(keys and all(re.fullmatch(r'[a-z][a-z0-9-]{0,62}', k) and
                         k not in ('constructor', 'prototype') for k in keys)
            and len(set(keys)) == len(keys), 'Empty, invalid or duplicate identifiers')
    return set(keys)


def strings(values):
    return isinstance(values, (tuple, list)) and all(isinstance(s, str) and s.strip() for s in values)


def prepare(root, selection, dest):
    """Check all sources before writing anything, retaining their original relative location."""
    # One original can be reused in many comparisons. Normalize each reference separately.
    data = json.loads(json.dumps(selection, ensure_ascii=False, allow_nan=False))
    inventory = {}

    def record(ref, allowed):
        name = ref.pop('path')
        path = within(root, name)
        require(path.suffix.lower() in allowed, 'Wrong file type ' + name)
        key = path.relative_to(root).as_posix()
        if key not in inventory:
            facts = {'bytes': path.stat().st_size, 'sha256': checksum(path)}
            require(facts['bytes'] > 0, 'Empty file ' + key)
            if path.suffix.lower() in PICTURES:
                with Image.open(path) as src:
                    require(src.format in ('PNG', 'JPEG', 'WEBP') and getattr(src, 'n_frames', 1) == 1,
                            'Unsupported image ' + key)
                    facts['size'] = list(src.size)
                    src.verify()
            inventory[key] = facts
        facts = inventory[key]
        require(ref.pop('sha256', facts['sha256']) == facts['sha256'], 'Hash mismatch ' + key)
        if 'size' in facts:
            ref['size'] = facts['size']
        ref['url'] = quote(Path(os.path.relpath(path, dest)).as_posix(), safe='/')
        return path

    require(re.fullmatch(r'[a-z0-9-]{1,48}', data['edition']) and strings([data['date']]),
            'Invalid review key or date')
    areas = keyed(data['areas'])
    cards = keyed(data['cards'])
    require(areas.isdisjoint({'all', 'quick', 'project'}), 'Reserved section label')
    require(len(data['route']) == len(set(data['route'])) and data['route']
            and set(data['route']) <= cards, 'Unknown or duplicate item in quick review')
    require(set(row['area'] for row in data['cards']) == areas, 'Empty or missing section')
    for section in data['areas']:
        require(strings([section['title'], section['lead'], section['status']]), 'Missing section labels')
    for card in data['cards']:
        require(isinstance(card.get('private'), bool) and
                strings([card[k] for k in ('title', 'tag', 'ask', 'note')]), 'Missing review labels')
        require(card['options'] and strings(card['options']) and
                len(set(card['options'])) == len(card['options']), 'Missing or duplicate options')
        texts = card.get('texts', [])
        require(isinstance(texts, list) and strings([t['name'] for t in texts]) and
                ('texts' not in card or texts), 'Missing transcript labels')
        require((len(card['media']) == 1 if texts else len(card['media']) >= 2)
                and strings([m['name'] for m in card['media']]), 'Missing illustration')
        for image in card['media']:
            record(image, PICTURES)
        if 'pair' in card:
            require(len(set(card['pair'])) == len(card['pair']) == 2 and
                    all(type(i) is int and 0 <= i < len(card['media']) for i in card['pair']),
                    'Invalid starting pair')
        require(isinstance(card.get('aligned', False), bool), 'Invalid alignment flag')
        if card.get('aligned'):
            require(len({tuple(m['size']) for m in card['media']}) == 1,
                    'Do not overlay different canvases')
        for text in texts:
            path = record(text, {'.txt'})
            text['body'] = path.read_bytes().decode('utf-8-sig')
            require(text['body'].strip(), 'Missing transcript')
    for link in data['library']:
        require(link['area'] in areas | {'project'} and strings([link['title'], link['label']]),
                'Unknown library section')
        record(link, READABLE)
    record(data['hero'], PICTURES)
    items = {c['id']: c for c in data['cards']}
    cover = items.get(data['hero']['card'])
    require(cover and not cover['private'] and
            data['hero']['url'] in {m['url'] for m in cover['media']}, 'Missing or private cover')
    if 'strip' in data:
        require(len(data['strip']) == 2, 'Expected two portraits')
        for key, index in data['strip']:
            require(key in cards and not items[key]['private'] and type(index) is int and
                    0 <= index < len(items[key]['media']), 'Missing or private portrait')
    require([r[0] for r in data['plan']] == list(range(1, 11)) and
            all(len(row) == 4 and strings(row[1:]) for row in data['plan']), 'Expected ten project stages')
    data['stats'] = dict(files=len(inventory), answers=sum(len(c.get('texts', [])) for c in data['cards']))
    return data, inventory


def build(root, selection, label):
    root = root.resolve(strict=True)
    require(re.fullmatch(r'Review-[a-zA-Z0-9-]{1,48}', label), 'Use a new Review-... label')
    dest = root / 'Result' / label
    require(not dest.exists() and dest.resolve().is_relative_to(root), 'Choose a new output directory')
    data, inventory = prepare(root, selection, dest)
    html = TEMPLATE.read_text(encoding='utf8')
    require(html.count('{{DESK}}') == 1, 'Invalid template')
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    page = html.replace('{{DESK}}', payload.replace('<', r'\u003c')).encode('utf-8')
    proof = dict(edition=data['edition'], page=sha256(page).hexdigest(),
                 template=checksum(TEMPLATE), compiler=checksum(Path(__file__)),
                 files=inventory, cards=len(data['cards']), route=data['route'])
    dest.mkdir(parents=True, exist_ok=False)
    with (dest/'Inventory.json').open('x', encoding='utf8') as stream:
        json.dump(proof, stream, ensure_ascii=False, indent=2)
    with (dest/'Index.html').open('xb') as stream:
        stream.write(page)
    return dest


def verify(root, label):
    require(re.fullmatch(r'Review-[a-zA-Z0-9-]{1,48}', label), 'Invalid label')
    meta = within(root, 'Result/'+label+'/Inventory.json')
    proof = json.loads(meta.read_bytes())
    require(checksum(within(root, 'Result/'+label+'/Index.html')) == proof['page'], 'Changed viewer')
    for name, info in proof['files'].items():
        require(checksum(within(root, name)) == info['sha256'], 'Changed source ' + name)
    return len(proof['files'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label')
    parser.add_argument('--selection', help='JSON path relative to Logs, omit to verify a built review')
    args = parser.parse_args()
    if args.selection:
        path = within(ROOT/'Logs', args.selection)
        require(path.suffix == '.json', 'Select a local JSON manifest')
        print(build(ROOT, json.loads(path.read_bytes()), args.label)/'Index.html')
    print(verify(ROOT, args.label), 'files verified')
