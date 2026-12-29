"""Compile a local, human-readable story study from authored annotations and originals."""
import argparse
import json
from pathlib import Path
import re
import sys
import uuid

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]
from mip.runtime import digest, local
from moss_story_probe import instruction

VERSION = 'story-book/1'
NOTICE = ('Описание составил ассистент по рисунку и репликам. Названия глав рабочие. '
          'Точные оттенки предложены для эксперимента. Это не подтверждённая палитра автора.')


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('x', encoding='utf8') as file:
        file.write(data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, indent=2))


def parse_book(book, notes, files, overrides):
    if not re.fullmatch(r'[\w-]+', book) or not files or len(files) != len(notes['pages']):
        raise ValueError('Each scan needs exactly one annotation')
    cast = {key: dict(name=name, evidence=evidence, proposed=colors, keyword=keyword, pages=[])
            for key, (name, evidence, colors, keyword) in notes['cast'].items()}
    locations = {key: dict(name=name, proposed=colors, keyword=keyword, pages=[])
                 for key, (name, colors, keyword) in notes['places'].items()}
    profiles = notes.get('material_profiles', {})
    if set(profiles) - set(cast):
        raise ValueError('Material profile needs an existing character')
    for cid, profile in profiles.items():
        cast[cid]['anatomy_palette'] = profile
    details = notes.get('details', {})
    rows = []
    stems = [p.stem for p in files]
    if len(set(stems)) != len(stems):
        raise ValueError('Duplicate page identity')
    if details and set(details) != set(stems):
        raise ValueError('Each detailed page needs observations and a garment state')
    for index, (file, entry) in enumerate(zip(files, notes['pages'])):
        place, ids, synopsis, panels, palette, unknown, action = entry
        if (not isinstance(ids, (str, list)) or ids == '' or len(ids) != len(set(ids))
                or not all((synopsis, panels, palette, unknown))):
            raise ValueError('Missing observation or duplicated role')
        key = book + '-' + file.stem
        detail = details.get(file.stem, {})
        if details and not all(detail.get(k) for k in ('action', 'anatomy', 'garments')):
            raise ValueError('Incomplete body or wardrobe observations')
        loc = locations[place]
        loc['pages'].append(file.stem)
        for cid in ids:
            cast[cid]['pages'].append(file.stem)
        prompt = overrides.get(key, dict(
            palette=' '.join([cast[c]['keyword'] for c in ids] + [loc['keyword'], 'White balloons, black ink.']),
            story=action))
        with Image.open(file) as im:
            size = list(ImageOps.exif_transpose(im).size)
        rows.append(dict(version=VERSION, key=key, page=file.stem, file=file.name,
                         sha256=digest(file), size=size, previous=stems[index-1] if index else None,
                         next=stems[index+1] if index+1 < len(files) else None,
                         location=place, location_name=loc['name'], synopsis=synopsis, panels=panels,
                         detail=detail,
                         characters=[dict(id=cid, name=cast[cid]['name'], proposed=cast[cid]['proposed'],
                                          anatomy_palette=profiles.get(cid, {}))
                                     for cid in ids],
                         palette=palette, environment=loc['proposed'], uncertainty=unknown,
                         color_status='proposed', confirmed_colors=[], notice=NOTICE,
                         palette_en=prompt['palette'], scene_en=prompt['story'],
                         prompts={a: dict(zip(('text', 'cfg'), instruction(prompt, a))) for a in 'ABCDH'},
                         targets=prompt.get('regions', [])))
    return cast, locations, rows


def story(notes, rows):
    lines = ['# ' + notes['label'], '', NOTICE, '', notes['overview'], '']
    for row in rows:
        names = ', '.join(c['name'] for c in row['characters']) or 'Видимых персонажей нет.'
        lines += ['## ' + row['page'] + ' · ' + row['location_name'], '', row['synopsis'], '',
                  row['panels'], '', '**Кто в кадре**  ', names, '', '**План цвета**  ',
                  row['palette'], '', row['environment'], '', '**Ограничения**  ', row['uncertainty'], '']
        if row.get('detail'):
            d = row['detail']
            lines += ['**Действие и взаимодействие**  ', d['action'], '',
                      '**Анатомия и границы**  ', d['anatomy'], '',
                      '**Состояние одежды**  ', d['garments'], '']
    return '\n'.join(lines)


def compile_study(root, inputs, work, dest):
    if dest.exists():
        raise FileExistsError(dest)
    source = local(work, Path('analysis-input.json'))
    protocol = local(work, Path('protocol.json'))
    books, overrides = [json.loads(p.read_bytes()) for p in (source, protocol)]
    archive = dict(version=VERSION, notes=digest(source), protocol=digest(protocol),
                   compiler=digest(Path(__file__)), books={})
    tmp = dest.with_name('.book-' + uuid.uuid4().hex)
    tmp.mkdir(parents=True)
    matched = set()
    for book, notes in books.items():
        matches = [p for p in inputs.iterdir() if p.is_dir() and p.name.split('-')[0] == book]
        if len(matches) != 1:
            raise ValueError('Expected one folder per book')
        folder = local(inputs, matches[0])
        files = [local(folder, p) for p in folder.iterdir()
                 if p.is_file() and p.suffix.lower() in ('.png', '.jpeg', '.jpg', '.webp')]
        files.sort(key=lambda p: [(1, int(x)) if x.isdigit() else (0, x.lower())
                                  for x in re.split(r'(\d+)', p.name)])
        instructions = dict(overrides)
        compiled = local(work, Path('directions')/book/'directions.json')
        if compiled.is_file():
            directions = json.loads(compiled.read_bytes())
            source_hash = {p.stem: digest(p) for p in files}
            for stem, direction in directions.items():
                key = book + '-' + stem
                if key in overrides or stem not in source_hash or direction['source']['sha256'] != source_hash[stem]:
                    raise ValueError('Conflicting or unbound first prompt')
                instructions[key] = direction
            archive.setdefault('directions', {})[book] = digest(compiled)
        cast, loc, rows = parse_book(book, notes, files, instructions)
        target = tmp/book/'Analysis'
        write(target/'Characters.json', cast)
        write(target/'Locations.json', loc)
        write(target/'Story.md', story(notes, rows))
        write(target/'Palette.json', dict(status='proposed', confirmed=[], notice=NOTICE,
              anatomy=notes.get('material_profiles', {}),
              characters={c: t['proposed'] for c, t in cast.items()},
              locations={k: t['proposed'] for k, t in loc.items()},
              pages={r['page']: r['palette'] for r in rows}))
        archive['books'][book] = dict(label=notes['label'], overview=notes['overview'],
                                      folder=folder.relative_to(root).as_posix(), pages=[])
        for row in rows:
            if row['key'] in instructions and row['key'] not in overrides:
                row['direction'] = instructions[row['key']]
            if row['key'] in overrides:
                matched.add(row['key'])
            page = target/'Pages'/(row['page'] + '.json')
            write(page, row)
            archive['books'][book]['pages'].append(dict(page=row['page'], sha256=digest(page)))
    if set(overrides) != matched:
        raise ValueError('Unmatched control page')
    if archive['notes'] != digest(source) or archive['protocol'] != digest(protocol):
        raise ValueError('Annotations changed')
    write(tmp/'Books.json', archive)
    tmp.rename(dest)
    return sum(len(v['pages']) for v in archive['books'].values())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('work', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    print(compile_study(ROOT, local(ROOT/'input', args.input), local(ROOT/'Logs', args.work),
                        local(ROOT/'Result', args.output)), 'pages')
