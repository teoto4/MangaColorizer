"""Turn an assistant's panel observations into a first MOSS prompt before seeing any RAW."""
import argparse
import json
from pathlib import Path
import re
import sys
import uuid

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]
from mip.runtime import local, digest, fingerprint
from moss_story_probe import instruction

VERSION = 'panel-plan/1'
BRIEF = ROOT/'STORY_ASSISTANT.md'
KINDS = ('body', 'intimate', 'garment', 'fluid', 'prop')
HIDDEN = {'removed', 'occluded', 'unknown', 'offscreen'}
SHIFTS = {'worn', 'raised', 'lowered', 'pulled_aside', 'detached'}
STATES = HIDDEN | SHIFTS | {'visible', 'partial'}
LABELS = {'worn': 'worn', 'raised': 'raised', 'lowered': 'lowered', 'pulled_aside': 'pulled aside',
          'detached': 'off the body, only'}


def wording(value):
    if (not isinstance(value, str) or not value.strip()
            or any(t in value for t in ('<|', '|>', '\0', '\n', '\r'))):
        raise ValueError('Missing or unsafe short text')
    return value.strip()


def render(plan, page, last=None):
    """Use only the objects seen here. Hidden states can invalidate carryover, never add features."""
    owners, swatches = plan['owners'], plan['swatches']
    frames, checks = page['frames'], page['review']
    if not frames or set(checks) != set(KINDS) or any(
            x not in ('visible', 'none', 'uncertain') for x in checks.values()):
        raise ValueError('Complete the five visibility checks')
    state = dict(last or {})
    used, evidence, palette, directions, seen = set(), [], {}, [], set()
    for frame in frames:
        panel = wording(frame['id'])
        if panel in seen:
            raise ValueError('Repeated panel ID')
        seen.add(panel)
        where = wording(frame['where'])
        timeline = wording(frame['timeline'])
        wording(frame['action'])
        touched = set()
        for obj in frame['objects']:
            ref = wording(obj['ref'])
            visible = wording(obj['state'])
            basis = wording(obj['evidence'])
            if ref not in swatches or ref in touched or visible not in STATES:
                raise ValueError('Unknown or repeated object or state in ' + panel)
            touched.add(ref)
            spec = swatches[ref]
            who = spec['owner']
            kind = spec['kind']
            if who not in owners or kind not in KINDS:
                raise ValueError('Unknown owner or material for ' + ref)
            if (visible in SHIFTS | {'removed'}) and kind != 'garment':
                raise ValueError('Clothing state on a non-garment')
            if kind == 'garment' and visible in ('visible', 'partial'):
                raise ValueError('Specify whether the garment is on or off the body')
            name = wording(spec['name'])
            color = wording(spec['tone'])
            owner = wording(owners[who])
            key = timeline, ref
            prior = state.get(key)
            if kind == 'garment' and visible not in ('occluded', 'unknown', 'offscreen'):
                off_body = {'removed', 'detached'}
                if prior and prior != visible and not (prior in off_body and visible in off_body):
                    if not isinstance(obj.get('change'), str) or not obj['change'].strip():
                        raise ValueError('Explain wardrobe transition for ' + ref)
                state[key] = visible
            record = dict(panel=panel, ref=ref, owner=who, state=visible, prior=prior,
                          evidence=basis, transition=obj.get('change'), sent=visible not in HIDDEN)
            evidence.append(record)
            if not record['sent']:
                continue
            at = wording(obj['at'])
            used.add(kind)
            # A disconnected piece of clothing keeps its colour and recorded owner.
            # Avoid attaching it to a person through a possessive in the MOSS instruction.
            subject = name if who == 'scene' or visible == 'detached' else owner + "'s " + name
            # Keep the location with a detached garment even for palette-only comparisons.
            if visible == 'detached' and ref not in palette:
                palette[ref] = where + ', ' + color + ' ' + name + ' only ' + at.rstrip('.') + '.'
            elif visible != 'detached':
                palette[ref] = subject + ' ' + color + '.'
            mode = (LABELS[visible] + ' ') if visible in LABELS else ''
            clause = where + ', ' + subject + ' ' + mode + at.rstrip('.') + '.'
            directions.append(clause)
            record['instruction'] = clause
    if {kind for kind in KINDS if checks[kind] == 'visible'} != used:
        raise ValueError('Visible materials and actual assignments disagree')
    prefix = wording(page['scene'])
    if not palette and used:
        raise ValueError('Missing colour assignment')
    text = dict(palette=' '.join([*palette.values(), 'Preserve ink and text.']),
                story=' '.join([prefix, *directions]))
    instruction(text, 'C')
    return dict(**text, version=VERSION, objects=evidence, checks=checks), state


def compile_plan(plan, pages):
    state, compiled = {}, {}
    for key, page in pages.items():
        compiled[key], state = render(plan, page, state)
    return compiled


def save(file, value):
    with file.open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


def make_brief(folder, output, selection=None):
    if output.exists():
        raise FileExistsError(output)
    files = sorted((local(folder, path) for path in folder.iterdir()
                    if path.is_file() and path.suffix.lower() in {'.png', '.jpeg', '.jpg', '.webp'}),
                   key=lambda p: [(1, int(x)) if x.isdigit() else (0, x.lower())
                                  for x in re.split(r'(\d+)', p.name)])
    if selection:
        chosen = [p for p in files if p.stem in selection]
        if len(chosen) != len(selection) or len(set(selection)) != len(selection):
            raise ValueError('Missing or repeated source')
        files = chosen
    if not files or len(files) != len({p.stem for p in files}):
        raise ValueError('A single folder of scans with unique page IDs is required')
    pending = output.with_name('.brief-' + uuid.uuid4().hex)
    pending.mkdir(parents=True)
    spec = dict(version=VERSION, folder=folder.relative_to(ROOT/'input').as_posix(), guide=digest(BRIEF),
                sources={}, plan=dict(owners={'scene': 'scene'}, swatches={}), pages={})
    for file in files:
        with Image.open(file) as im:
            size = list(ImageOps.exif_transpose(im).size)
        spec['sources'][file.stem] = dict(file=file.name, sha256=digest(file), size=size)
        spec['pages'][file.stem] = dict(scene='', review=dict.fromkeys(KINDS, ''), frames=[
            dict(id='P1', where='', action='', timeline='main', objects=[])])
    save(pending/'draft.json', spec)
    (pending/'Brief.md').write_bytes(BRIEF.read_bytes())
    pending.rename(output)
    return len(files)


def compile_draft(root, file, target):
    data = json.loads(file.read_bytes())
    if (data['version'] != VERSION or list(data['sources']) != list(data['pages'])
            or digest(file.parent/'Brief.md') != data['guide'] or not data['pages']):
        raise ValueError('Changed brief, schema, page count or order')
    folder = local(root/'input', Path(data['folder']))
    rows = compile_plan(data['plan'], data['pages'])
    for key, source in data['sources'].items():
        scan = local(folder, Path(source['file']))
        if scan.stem != key or digest(scan) != source['sha256']:
            raise ValueError('Source changed before compiling')
        rows[key].update(source=source, brief=data['guide'], draft=digest(file),
                         evidence_hash=fingerprint(data['pages'][key]), code=digest(Path(__file__)))
    save(target, rows)
    return len(rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='operation', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('input', type=Path)
    prep.add_argument('work', type=Path)
    prep.add_argument('--pages', nargs='+')
    run = sub.add_parser('compile')
    run.add_argument('work', type=Path)
    args = cli.parse_args()
    base = local(ROOT/'Logs', args.work)
    if args.operation == 'prepare':
        print(make_brief(local(ROOT/'input', args.input), base, args.pages), 'uncoloured pages')
    else:
        print(compile_draft(ROOT, base/'draft.json', base/'directions.json'), 'prompts')
