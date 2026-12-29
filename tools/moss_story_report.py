"""Verify native experiment receipts and build a private offline reading desk."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import uuid
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]
from mip.runtime import digest, fingerprint, local
from moss_story_metrics import measure, continuity
from moss_story_probe import instruction

VERSION = 'story-review/1'
TEMPLATE = Path(__file__).with_suffix('.html')


def read(file):
    return json.loads(file.read_bytes())


def link(base, path):
    return quote(os.path.relpath(path, base).replace('\\', '/'), safe='/-_.~')


def freeze(path, payload):
    """Update only a report that we own. Never overwrite a scan or a model result."""
    if path.exists():
        if path.suffix == '.html':
            if not path.read_text('utf8').startswith('<!doctype html>\n<!-- '+VERSION+' -->'):
                raise FileExistsError(path)
        elif read(path).get('version') != VERSION:
            raise FileExistsError(path)
    tmp = path.with_name('.'+uuid.uuid4().hex)
    with tmp.open('x', encoding='utf8') as file:
        file.write(payload)
    tmp.replace(path)


def trial(root, tag, scan, prompt, source_size, expect_lora=False):
    if not re.fullmatch('[a-f0-9]{64}', tag):
        raise ValueError('Bad result identity')
    directory = local(root/'Logs/scene-moss', Path(tag))
    data = read(directory/'trial.json')
    recipe = data['recipe']
    proof = read(directory/'native.json')
    rec = proof['receipt']
    raw = local(directory, Path('raw.png'))
    cfg = data.get('sampler', {}).get('effective_cfg', rec['cfg'])
    if (fingerprint(recipe) != tag or digest(directory/'native.json') != data['native']
            or recipe['source'] != scan or proof['source'] != scan or proof['size'] != source_size
            or proof['sha256'] != data['sha256'] or digest(raw) != data['sha256']
            or recipe['prompt'] != prompt['text'] or recipe.get('hint') or recipe.get('fan')
            or bool(recipe.get('adapter')) != expect_lora or cfg != prompt['cfg']
            or recipe.get('cfg', cfg) != cfg or rec['seed'] != 7 or rec['steps'] != 30
            or rec['sampler'] != 'er_sde' or (prompt['text'] != 'comic' and rec['text']['key'] != tag)):
        raise ValueError('Inconsistent trial ' + tag)
    with Image.open(raw) as image:
        if image.mode != 'RGB' or list(image.size) != source_size:
            raise ValueError('Wrong result resolution')
    return raw, dict(tag=tag, sha256=data['sha256'], seconds=data['elapsed'], peak=data['peak'],
                     cfg=cfg, seed=rec['seed'], steps=rec['steps'], sampler=rec['sampler'],
                     positive=data.get('sampler', {}).get('positive'), weights=proof['weights'],
                     text=recipe['prompt'], adapter=recipe.get('adapter'), scale=recipe.get('scale'))


def export(raw, target, sha):
    target.parent.mkdir(exist_ok=True, parents=True)
    if not target.exists():
        with target.open('xb') as f:
            f.write(raw.read_bytes())
    if digest(target) != sha:
        raise ValueError('Existing page differs. Export as another edition.')


def build(root, work, dest, chosen=None, reading=False):
    info, plan = read(dest/'Books.json'), read(work/'book-run.json')
    protocol, criteria = read(work/'protocol.json'), read(work/'criteria.json')
    if info['protocol'] != digest(work/'protocol.json') or info['notes'] != digest(work/'analysis-input.json'):
        raise ValueError('Frozen protocol or notes changed')
    report = dict(version=VERSION, protocol=info['protocol'], criteria=criteria, books={},
                  count=0, rendered=0, runs=0, control=list(protocol), source=digest(dest/'Books.json'))
    notes = read(work/'observations.json') if (work/'observations.json').exists() else {}
    holdout = read(work/'holdout.json') if (work/'holdout.json').exists() else {}
    if set(holdout) & set(protocol):
        raise ValueError('Additional holdouts cannot redefine controls')
    report['holdout'] = holdout
    refined = read(work/'refined.json') if (work/'refined.json').exists() else {}
    report['refined'] = refined
    material = read(work/'material.json') if (work/'material.json').exists() else {}
    report['material'] = material
    before = read(work/'before.json') if (work/'before.json').exists() else {}
    report['before'] = before
    picks = read(work/'picks.json') if (work/'picks.json').exists() else {}
    if reading and (not chosen or set(picks) - set(plan)):
        raise ValueError('Specify a default and review only pages in this edition')
    tracks = read(work/'continuity.json') if (work/'continuity.json').exists() else {}
    report['tracks'] = {k: dict(label=t['label'], target=t['target'], expected=len(t['boxes']), rows=[])
                        for k, t in tracks.items()}
    extras = read(work/'extra.json') if (work/'extra.json').exists() else {}
    report['summary'] = notes.get('summary', '')
    report['selection'] = chosen
    tables = {}
    seen = set()
    for book, data in info['books'].items():
        folder = local(root/'input', root/data['folder'])
        analysis = local(dest, Path(book)/'Analysis')
        target = dict(label=data['label'], overview=data['overview'], pages=[],
                      files={k: link(dest, analysis/k) for k in ('Story.md', 'Characters.json',
                                                               'Locations.json', 'Palette.json')})
        reviewed = local(analysis, Path('Story-reviewed.md'))
        if reviewed.is_file():
            target['files'] = {'Пересказ с уточнениями': link(dest, reviewed), **target['files']}
        report['books'][book] = target
        for line in data['pages']:
            source = local(analysis, Path('Pages')/(line['page']+'.json'))
            if digest(source) != line['sha256']:
                raise ValueError('Page notes changed')
            row = read(source)
            key = row['key']
            seen.add(key)
            original = local(folder, Path(row['file']))
            grey = local(work, Path(key+'.png'))
            rec = plan[key]
            if (digest(original) != row['sha256'] or rec['file'] != row['sha256']
                    or digest(grey) != rec['scan'] or rec['palette'] != row['palette_en']
                    or rec['story'] != row['scene_en']):
                raise ValueError('Page changed since compilation')
            with Image.open(original) as a, Image.open(grey) as b:
                if (b.mode != 'L' or list(b.size) != row['size']
                        or ImageOps.exif_transpose(a).convert('L').tobytes() != b.tobytes()):
                    raise ValueError('Original scan and MOSS input differ')
                mono = np.asarray(b)
            versions = {}
            row.update(original=link(dest, original), json=link(dest, source), versions=versions,
                       observation=notes.get(key, ''), book=book)
            arms = {k: k for k in 'ABCDH'}
            if key in before:
                first = before[key]
                if first['scan'] != rec['scan'] or first['source']['sha256'] != row['sha256']:
                    raise ValueError('First prompt source changed')
                message, cfg = instruction(first, 'C')
                row['prompts']['P'] = dict(text=message, cfg=cfg)
                arms['P'] = 'P'
            if key in refined:
                correction = refined[key]
                message, cfg = instruction(correction, 'C')
                row['prompts']['F'] = dict(text=message, cfg=cfg)
                row['observation'] = (row['observation'] + ' ' + correction['note']).strip()
                arms['F'] = 'F'
            if key in material:
                correction = material[key]
                message, cfg = instruction(correction, 'C')
                row['prompts']['G'] = dict(text=message, cfg=cfg)
                row['observation'] = (row['observation'] + ' ' + correction['note']).strip()
                arms['G'] = 'G'
            for variant, arm in extras.get(key, {}).items():
                if variant in arms or not re.fullmatch('[A-Z]{1,3}', variant) or arm not in arms:
                    raise ValueError('Invalid adapter arm')
                arms[variant] = arm
            for variant, arm in arms.items():
                log = work/(key+'-'+variant+'.log')
                if not log.is_file():
                    continue
                found = re.findall(r'^SCENE_PROBE ([a-f0-9]{64})\s*$',
                                   log.read_text('utf8', errors='replace'), re.M)
                if not found:
                    continue
                if len(found) != 1:
                    raise ValueError('Ambiguous result pointer')
                raw, stats = trial(root, found[0], rec['scan'], row['prompts'][arm], row['size'], arm != variant)
                stats.update(file=link(dest, raw), arm=arm, receipt=link(dest, raw.parent/'trial.json'))
                if key in protocol:
                    with Image.open(raw) as img:
                        metrics = measure(mono, np.asarray(img), protocol[key]['regions'], criteria['pairs'][key])
                    stats['metrics'] = metrics
                    tables.setdefault(variant, {})[key] = metrics
                elif key in holdout:
                    check = holdout[key]
                    with Image.open(raw) as img:
                        stats['metrics'] = measure(mono, np.asarray(img), check['regions'], check['groups'])
                elif refined.get(key, {}).get('regions'):
                    with Image.open(raw) as img:
                        stats['metrics'] = measure(mono, np.asarray(img), refined[key]['regions'], [])
                versions[variant] = stats
                if variant == 'C':
                    for track, info in tracks.items():
                        for code, box in info['boxes']:
                            if code != key:
                                continue
                            with Image.open(raw) as image:
                                sample = continuity(mono, np.asarray(image), box, info['target'])
                            sample.update(key=key, box=box)
                            report['tracks'][track]['rows'].append(sample)
                report['runs'] += 1
            if len({v['tag'] for v in versions.values()}) != len(versions):
                raise ValueError('Duplicate comparison')
            if chosen and chosen in versions:
                item = versions[chosen]
                raw = local(root/'Logs/scene-moss', Path(item['tag'])/'raw.png')
                output = local(dest, Path(book)/('MOSS-'+chosen)/(row['page']+'.png'))
                export(raw, output, item['sha256'])
                item['file'] = link(dest, output)
            row['pick'] = picks.get(key, chosen)
            target['pages'].append(row)
            report['count'] += 1
            report['rendered'] += bool(versions)
    if set(plan) != seen or (set(holdout) | set(extras) | set(refined) | set(material) | set(before)) - seen:
        raise ValueError('Orphan captions')
    report['scores'] = {}
    for track in report['tracks'].values():
        if track['rows']:
            points = np.array([s['ab'] for s in track['rows']])
            median = np.median(points, axis=0)
            for sample, offset in zip(track['rows'], np.linalg.norm(points-median, axis=1)):
                sample['from_median'] = round(float(offset), 2)
    for variant, table in tables.items():
        if set(table) != set(protocol):
            continue
        samples = [v for page in table.values() for v in page['regions']]
        report['scores'][variant] = dict(n=len(samples), hits=sum(r['hit'] for r in samples),
            distance=round(float(np.mean([v['distance'] for v in samples])), 2),
            edges=round(float(np.mean([v['edges'] for v in table.values()])), 2))
    if reading:
        publish(report, root, dest)
    blob = json.dumps(report, ensure_ascii=False, allow_nan=False)
    safe = blob.replace('<', r'\u003c').replace('>', r'\u003e').replace('&', r'\u0026')
    html = TEMPLATE.read_text('utf8').replace('/*STUDY_JSON*/', safe)
    freeze(dest/'Study.json', blob)
    freeze(dest/'Index.html', html)
    return {k: report[k] for k in ('count', 'rendered', 'runs', 'scores')}


def publish(report, root, dest):
    """Keep a complete reading copy, independent of temporary logs and the original scans."""
    wanted = []
    for book, data in report['books'].items():
        for page in data['pages']:
            arm = page['pick']
            if arm not in page['versions']:
                raise ValueError('Missing selected result for ' + page['key'])
            item = page['versions'][arm]
            src = local(root/'Logs/scene-moss', Path(item['tag'])/'raw.png')
            name = Path(book)/(page['page'] + '.png')
            wanted.append((page, item, src, name))
    final = local(dest, Path('Читать'))
    stage = final if final.exists() else dest/('.reading-' + uuid.uuid4().hex)
    if stage == final and not (final/'Edition.json').exists():
        raise FileExistsError(final)
    if stage != final:
        stage.mkdir()
    edition = dict(version=VERSION, pages={})
    for page, item, src, name in wanted:
        edition['pages'][page['key']] = dict(file=name.as_posix(), original=page['sha256'],
            arm=page['pick'], sha256=item['sha256'], trial=item['tag'])
        page['reading'] = link(dest, final/name)
    if stage == final and read(final/'Edition.json') != edition:
        raise FileExistsError('Reading edition already published')
    for page, item, src, name in wanted:
        export(src, local(stage, name), item['sha256'])
    if stage != final:
        with (stage/'Edition.json').open('x', encoding='utf8') as file:
            json.dump(edition, file, ensure_ascii=False, indent=2)
        stage.rename(final)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--export', choices=['B', 'C', 'D'])
    cli.add_argument('--reading', action='store_true', help='Publish after every page is present')
    args = cli.parse_args()
    print(build(ROOT, local(ROOT/'Logs', args.work), local(ROOT/'Result', args.output),
                args.export, args.reading))
