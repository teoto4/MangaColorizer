"""Turn an assistant's panel observations into a first MOSS prompt before seeing any RAW."""
import argparse
from collections import Counter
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

LEGACY = 'panel-plan/1'
VERSION = 'panel-plan/2'
BRIEF = ROOT/'STORY_ASSISTANT.md'
KINDS = ('body', 'intimate', 'garment', 'fluid', 'prop')
HIDDEN = {'removed', 'occluded', 'unknown', 'offscreen'}
SHIFTS = {'worn', 'raised', 'lowered', 'pulled_aside', 'detached'}
STATES = HIDDEN | SHIFTS | {'visible', 'partial'}
LABELS = {'worn': 'worn', 'raised': 'raised', 'lowered': 'lowered', 'pulled_aside': 'pulled aside',
          'detached': 'off the body, only'}
ZONES = {'upper': ('upper',), 'lower': ('lower',), 'both': ('upper', 'lower'), 'accessory': ()}
OFF_BODY = {'removed', 'detached'}


def wording(value):
    if (not isinstance(value, str) or not value.strip()
            or any(t in value for t in ('<|', '|>', '\0', '\n', '\r'))):
        raise ValueError('Missing or unsafe short text')
    return value.strip()


def wardrobe(obj, spec, timeline, state, panel_zones, version, uncovered=()):
    """Track items separately from confirmed bare areas. Apply area changes at the end of a panel."""
    ref, status = wording(obj['ref']), wording(obj['state'])
    kind, owner = spec['kind'], spec['owner']
    key = timeline, ref
    prior = state.get(key)
    if version == LEGACY:
        if kind == 'garment' and status in SHIFTS | {'removed'}:
            if prior and prior != status and not (prior in OFF_BODY and status in OFF_BODY):
                if not isinstance(obj.get('change'), str) or not obj['change'].strip():
                    raise ValueError('Explain wardrobe transition for ' + ref)
            state[key] = status
        return

    exposed = 'bare' in obj
    if exposed:
        if (kind != 'body' or owner == 'scene' or status not in ('visible', 'partial')
                or obj['bare'] not in ('upper', 'lower', 'both')):
            raise ValueError('Bare area needs a visible body and an identified owner')
        zone = obj['bare']
    elif kind == 'garment':
        zone = spec.get('zone')
        if 'visible_zone' in obj:
            if zone!='both' or obj['visible_zone'] not in ('upper','lower'):
                raise ValueError('Visible area must be a subset of a full outfit')
            zone=obj['visible_zone']
        if zone not in ZONES:
            raise ValueError('Specify upper, lower, both or accessory for ' + ref)
        if status in OFF_BODY:
            # Removing a jacket does not establish that the shirt underneath is gone.
            state[key] = status
            return
        if status in HIDDEN:
            return
        if owner == 'scene':
            raise ValueError('A worn item needs a character ID')
    else:
        return

    regions = [(timeline, owner, part) for part in ZONES[zone]]
    if not exposed and status in {'raised','lowered','pulled_aside'}:
        # A visible edge can be displaced from an explicitly exposed area. This is
        # not evidence that the region is covered again, in either reading order.
        regions=[region for region in regions if region not in uncovered]
    for region in regions:
        if panel_zones.setdefault(region, exposed) != exposed:
            raise ValueError('Bare and clothed in the same panel for ' + owner)
    if not exposed:
        if prior in OFF_BODY or any(state.get(region) == 'bare' for region in regions):
            if (obj.get('return_basis') not in ('story', 'visual')
                    or not isinstance(obj.get('change'), str) or not obj['change'].strip()):
                raise ValueError('Explain wardrobe transition with story or visual evidence for ' + ref)
        state[key] = status


def tone_source(spec):
    """Keep the assistant's cover attribution separate from the proposed colour."""
    if 'cover' not in spec:
        return {'type': 'proposed'}
    cover = spec['cover']
    if (not isinstance(cover, dict) or spec['owner'] == 'scene'
            or cover.get('owner') != spec['owner']):
        raise ValueError('Cover colour needs a matching character')
    return dict(type='cover', owner=spec['owner'], where=wording(cover.get('where')),
                evidence=wording(cover.get('evidence')))


def render(plan, page, last=None, *, version=VERSION, check_length=True):
    """Use only the objects seen here. Hidden states can invalidate carryover, never add features."""
    if version not in (VERSION, LEGACY):
        raise ValueError('Unknown panel plan version')
    owners, swatches = plan['owners'], plan['swatches']
    frames, checks = page['frames'], page['review']
    if not frames or set(checks) != set(KINDS) or any(
            x not in ('visible', 'none', 'uncertain') for x in checks.values()):
        raise ValueError('Complete the five visibility checks')
    state = dict(last or {})
    used, evidence, palette, directions, seen = set(), [], {}, [], set()
    visible_sets = [{wording(o['ref']) for o in frame['objects'] if wording(o['state']) not in HIDDEN}
                    for frame in frames]
    repeats = Counter(ref for refs in visible_sets for ref in refs)
    for frame, visible_refs in zip(frames, visible_sets):
        panel = wording(frame['id'])
        if panel in seen:
            raise ValueError('Repeated panel ID')
        seen.add(panel)
        where = wording(frame['where'])
        timeline = wording(frame['timeline'])
        wording(frame['action'])
        touched, panel_zones = set(), {}
        uncovered=set()
        for item in frame['objects']:
            body=swatches.get(item['ref'],{})
            if (body.get('kind')=='body' and item['state'] in ('visible','partial')
                    and item.get('bare') in ('upper','lower','both')):
                uncovered.update((timeline,body['owner'],part) for part in ZONES[item['bare']])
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
            prior = state.get((timeline, ref))
            wardrobe(obj, spec, timeline, state, panel_zones, version, uncovered)
            record = dict(panel=panel, ref=ref, owner=who, state=visible, prior=prior,
                          evidence=basis, transition=obj.get('change'), sent=visible not in HIDDEN)
            evidence.append(record)
            if not record['sent']:
                continue
            at = wording(obj['at'])
            if version == VERSION:
                record['timeline'] = timeline
                record['tone_source'] = tone_source(spec)
                if 'bare' in obj:
                    record['bare'] = obj['bare']
                if kind == 'garment':
                    record.update(zone=obj.get('visible_zone',spec['zone']), return_basis=obj.get('return_basis'))
                if 'shape' in obj:
                    at = wording(obj['shape']).rstrip('.') + ', ' + at
                if 'boundary_with' in obj:
                    edge = wording(obj['boundary_with'])
                    if edge == ref or edge not in visible_refs or edge not in swatches:
                        raise ValueError('Boundary needs a second visible material in ' + panel)
                    record['boundary_with'] = edge
                    at = at.rstrip('.') + ', distinct from the ' + wording(swatches[edge]['name'])
            used.add(kind)
            # A disconnected piece of clothing keeps its colour and recorded owner.
            # Avoid attaching it to a person through a possessive in the MOSS instruction.
            subject = name if who == 'scene' or visible == 'detached' else owner + "'s " + name
            # Keep the location with a detached garment even for palette-only comparisons.
            if version == VERSION and kind == 'garment':
                # A flashback or a dropped shirt must not set the wardrobe of the entire page.
                scoped = (color + ' ' + name + ' only ' + at.rstrip('.') if visible == 'detached'
                          else subject + ' ' + color)
                palette[panel, ref] = where + ', ' + scoped + '.'
            elif visible == 'detached' and ref not in palette:
                palette[ref] = where + ', ' + color + ' ' + name + ' only ' + at.rstrip('.') + '.'
            elif visible != 'detached':
                palette[ref] = subject + ' ' + color + '.'
            mode = (LABELS[visible] + ' ') if visible in LABELS else ''
            if version == VERSION and 'bare' in obj:
                mode = 'bare '
            if version == VERSION and repeats[ref] > 1 and kind != 'garment':
                mode = color + ' ' + mode
            clause = where + ', ' + subject + ' ' + mode + at.rstrip('.') + '.'
            directions.append(clause)
            record['instruction'] = clause
        for region, exposed in panel_zones.items():
            if exposed:
                state[region] = 'bare'
            else:
                state.pop(region, None)
    if {kind for kind in KINDS if checks[kind] == 'visible'} != used:
        raise ValueError('Visible materials and actual assignments disagree')
    prefix = wording(page['scene'])
    if not palette and used:
        raise ValueError('Missing colour assignment')
    text = dict(palette=' '.join([*palette.values(), 'Preserve ink and text.']),
                story=' '.join([prefix, *directions]))
    if check_length:
        instruction(text, 'C')
    return dict(**text, version=version, objects=evidence, checks=checks), state


def compile_plan(plan, pages, *, version=VERSION):
    state, compiled = {}, {}
    for key, page in pages.items():
        compiled[key], state = render(plan, page, state, version=version)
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
    if (data['version'] not in (LEGACY, VERSION) or list(data['sources']) != list(data['pages'])
            or digest(file.parent/'Brief.md') != data['guide'] or not data['pages']):
        raise ValueError('Changed brief, schema, page count or order')
    folder = local(root/'input', Path(data['folder']))
    rows = compile_plan(data['plan'], data['pages'], version=data['version'])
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
