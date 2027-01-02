"""Export an audited pair to two local Manga Sync folders and one image-only ZIP."""
import hashlib
import io
import json
import os
from pathlib import Path, PureWindowsPath
import re
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import book_pairs as bp
import book_quality as quality
import solace
from book_context import place
from mip.cloth_book import child, ensure
from mip.runtime import digest, fingerprint, local


PROFILE = 'manga-sync.profile.json'
IMAGES = {'.png', '.jpg', '.jpeg', '.webp', '.avif'}


def _ratings(values, count):
    if values is None:
        return {}
    ensure(isinstance(values, dict), 'Нужна карта оценок по номерам страниц.')
    result = {}
    for key, row in values.items():
        ensure(type(key) is int or (type(key) is str and re.fullmatch('[1-9][0-9]*', key)),
               'Номер страницы должен быть целым числом от 1.')
        number = int(key)
        speed = row.get('speed') if isinstance(row, dict) else row
        ensure(1 <= number <= count and number not in result, 'Лишняя или повторная оценка страницы.')
        ensure(type(speed) is int and 0 <= speed <= 20, 'Скорость должна быть целым числом от 0 до 20.')
        result[number] = speed
    return result


def _beat(page, first):
    """Use narrative descriptions only. Never copy a prompt, quote or name into a note."""
    ctx = page['context']
    analysis = ctx.get('analysis', {})
    frames = analysis.get('frames', [])
    summary = ' '.join((ctx.get('synopsis', ''), analysis.get('scene', ''))).strip().lower()
    actions = [frame.get('action', '').strip().lower() for frame in frames]
    text = ' '.join([summary, *actions]).strip()
    if not any(actions):
        text = ' '.join((text, ctx.get('panels', ''), ctx.get('story', ''))).strip().lower()
    # In book_pairs "cover" also marks already-coloured inserts in the middle of a chapter.
    service = r'\b(обложк|оглавлени|послеслови|титульн|рекламн|выходные данные|credits\b|title page|cover page)'
    if (page['cover'] and (first or not text)) or re.search(service, summary or text):
        return 0, 'Обложка или служебная страница.'
    if not text:
        return 0, 'Нет описания страницы.'
    pause = r'\b(пауза\b|замира|останавлива[ею]т|затиха|неподвижн|тишина\b|pause[sd]?\b|standstill\b)'
    if re.search(pause, (actions[-1] if actions else '') or summary or text):
        return 2, 'Затишье в сюжете.'
    if re.search(r'\b(затемнени|переход к|воспоминани|смена сцены|спустя\b|flashback\b|scene change)', text):
        return 2, 'Переход между эпизодами.'
    fast = r'\b(рыв[оек]|погон[яюеи]|стремительн|ускор|резк|кульминац|бурн|всплеск|chase|sprint|sudden|rapid)'
    moving = r'\b(движени|движ[еу]т|беж|прыга|поворот|повторя|ритм|качает|нараста|runs?\b|running|jump|movement)'
    dialogue = r'\b(разговор|диалог|реплик|спрашива|отвеча|говори|объясня|читает|бесед|talk|dialog|conversation)'
    if re.search(fast, text) or re.search(moving, text):
        active = sum(bool(re.search(fast + '|' + moving, action)) for action in actions)
        # A section overview can reinforce a visible event, never initiate it.
        momentum = bool(re.search(fast, ctx.get('overview', '').lower()))
        level = 10 if re.search(fast, text) else 6
        note = 'Стремительное действие.' if level == 10 else 'Действие продолжается.'
        return level + min(2, max(0, active-1)) + momentum, note
    if re.search(dialogue, text):
        return 2, 'Разговор.'
    if re.search(r'\b(молчит|спокойн|тихо\b|отдых|сон\b|задумыва|quiet|calm|silence|resting)', text):
        return 2, 'Спокойная сцена.'
    return 4, 'Ровный темп повествования.'


def _cut(left, right):
    previous = left['context'].get('analysis', {}).get('frames', [])
    following = right['context'].get('analysis', {}).get('frames', [])
    if not previous or not following:
        return False
    a, b = previous[-1], following[0]
    return any(x and y and x.casefold() != y.casefold()
               for x, y in ((a.get('timeline'), b.get('timeline')), (place(a), place(b))))


def page_profile(pages, ratings=None):
    """One deterministic record per page, in inventory order. Editor numbers start at 1."""
    manual = _ratings(ratings, len(pages))
    decisions = [solace.decision(p['context'].get('solace')) for p in pages]
    notes = {'service':'Служебная страница.', 'quiet':'Спокойная сцена.', 'action':'Действие в кадре.'}
    beats = [(d['speed'], notes[d['kind']]) if d else _beat(p, i==0)
             for i,(p,d) in enumerate(zip(pages,decisions))]
    levels = [manual.get(i+1, level) for i, (level, _) in enumerate(beats)]
    cuts = [False] + [_cut(a, b) for a, b in zip(pages, pages[1:])] + [False]
    result = []
    for i, (level, note) in enumerate(beats):
        speed = levels[i]
        decision = decisions[i]
        if i+1 in manual:
            if cuts[i]:
                note = 'Смена места или времени.'
            elif speed and not level:
                note = ''
            choice = 'Темп выбран редактором.' if speed else 'Пауза по решению редактора.'
            note = (note+' '+choice).strip()
        elif decision:
            # The adviser has already accounted for neighbouring frames and cuts.
            # The next page sees the original estimate. Only playback gets
            # the adjustment, once, so a sequence cannot amplify itself.
            result.append(dict(speed=speed,depth=solace.new_depth(decision['depth']),note=note))
            continue
        elif not speed:
            note += ' Пауза.'
        elif cuts[i]:
            speed = min(speed, 3)
            note = 'Смена места или времени. Плавное начало.'
        else:
            # Use just the two neighbours. No smoothing across a pause or a scene change.
            left = levels[i-1] if i and not cuts[i] else speed
            right = levels[i+1] if i+1 < len(pages) and not cuts[i+1] else speed
            change = round(((left or speed) + (right or speed) - 2*speed) / 6)
            speed = max(1, min(13, speed + max(-2, min(2, change))))
            if not left or not right or cuts[i+1]:
                speed = min(speed, 5)
                note += ' Плавный переход.'
            elif speed >= left + 2:
                note += ' Темп нарастает.'
            elif speed + 2 <= left:
                note += ' Темп снижается.'
        if i+1 not in manual and level==2:
            speed=max(2,min(3,speed))
        # A speed-only override retains an independent depth where one is available.
        depth = decision['depth'] if decision and speed else speed*5
        if not decision and i+1 not in manual:
            depth = solace.new_depth(depth)
        result.append(dict(speed=speed, depth=depth, note=note))
    return result


def _verified(base, run, rows):
    ensure(isinstance(run, str) and re.fullmatch('[0-9a-f]{20}', run), 'Укажите номер прогона Quality.')
    pages = bp.catalog(base, verify=True)
    ensure(pages, 'Нет готовых пар.')
    source = pages[0]['scan']
    current = (bp.collection_inventory(source['collection'], source['book'])
               if 'collection' in source else bp.inventory(bp.ROOT/'input', source['book']))
    ensure(rows is None or rows == current, 'Изменился исходный список страниц.')
    ensure(not bp.attention(base, current), 'В книге есть отмеченные пропуски.')
    ensure([p['scan'] for p in pages] == [r['scan'] for r in current],
           'Порядок, состав или контрольные суммы сканов не совпадают с изданием.')
    dest = child(child(base, 'Quality'), run)
    manifest = json.loads(child(dest, 'run.json').read_bytes())
    ensure(manifest.pop('run') == run and fingerprint(manifest)[:20] == run
           and manifest['version'] == quality.VERSION and manifest['book'] == base.name
           and manifest['total'] == len(pages) and not manifest['withheld']
           and manifest['sources'] == [fingerprint(p) for p in pages],
           'Прогон Quality не охватывает эту книгу целиком.')
    receipts, review = [], []
    for number, p in enumerate(pages, 1):
        ctx = p['context']
        ensure(ctx.get('status', 'ok') == ctx.get('analysis', {}).get('status', 'ok') == 'ok',
               f'Нет подтверждённого описания страницы {number}.')
        row = quality.load_page(dest, p)
        ensure(row and row['version'] == quality.VERSION and row['page'] == number,
               f'Нет подтверждённой проверки страницы {number}.')
        status = row['vision']['status']
        ensure(status in ('ok', 'uncertain') or
               (status == 'off' and (p['cover'] or manifest['provider'] is None)),
               f'Пропуск или отказ при проверке страницы {number}.')
        if status == 'uncertain' or any(d['state'] == 'review' for d in row['decisions']):
            review.append(number)
        for view in bp.VIEWS:
            ref = row['receipts'][view]
            width, height = p['scan']['size']
            ensure(ref['outside'] == ref['locked'] == 0 and type(ref['changed']) is int
                   and 0 <= ref['changed'] <= width*height
                   and bool(ref['changed']) == (ref['sha256'] != p[view]),
                   f'Не подтверждены границы исправления {number} · {view}.')
        receipts.append(row['receipts'])
    return pages, dest, receipts, review


def _png(path, expected, size):
    """Keep the original pixel stream. Omit text, EXIF, private chunks and appended bytes."""
    data = path.read_bytes()
    ensure(bp.sha(data) == expected, 'Проверенная страница изменилась во время экспорта.')
    with Image.open(io.BytesIO(data)) as image:
        ensure(image.format == 'PNG' and list(image.size) == size and image.n_frames == 1,
               'Неверный формат или размер страницы.')
        image.verify()
    keep = {b'IHDR', b'PLTE', b'IDAT', b'IEND', b'sRGB', b'gAMA', b'cHRM', b'sBIT', b'tRNS'}
    chunks = [data[:8]]
    offset = 8
    while offset < len(data):
        tag = data[offset+4:offset+8]
        end = offset + 12 + int.from_bytes(data[offset:offset+4], 'big')
        ensure(end <= len(data), 'Неполная страница PNG.')
        if tag in keep:
            chunks.append(data[offset:end])
        if tag == b'IEND':
            cleaned = b''.join(chunks)
            with Image.open(io.BytesIO(cleaned)) as check:
                check.load()
            return cleaned
        offset = end
    raise ValueError('Нет завершения PNG.')


def _existing(directory, expected, files):
    """Keep a user's compatible v2 profile intact, including their notes."""
    if not directory.is_dir():
        raise FileExistsError(directory)
    images = set()
    for entry in directory.iterdir():
        if entry.is_symlink() or entry.is_dir():
            raise FileExistsError(entry)
        if entry.suffix.lower() in IMAGES:
            images.add(entry.name)
    path = child(directory, PROFILE)
    if images != set(files) or not path.is_file():
        raise FileExistsError(directory)
    try:
        profile = json.loads(path.read_text('utf8'))
        pages = profile['pages']
        if (profile['version'] == 2 and profile.get('source') != 'draft'
                and profile['book']['title'] == directory.name
                and profile['book'].get('pageCount', len(files)) == len(files)
                and pages.keys() == expected['pages'].keys()
                and all(type(v['speed']) is int and 0 <= v['speed'] <= 20
                        and ('depth' not in v or (type(v['depth']) is int and 0 <= v['depth'] <= 100))
                        and len(v['note'].encode('utf-16-le')) <= 480 for v in pages.values())):
            return pages
    except (ValueError, KeyError, TypeError, AttributeError):
        pass
    raise FileExistsError(f'В папке уже есть несовместимый профиль. Файл сохранён. {path}')


def _check_zip(path, hashes):
    with ZipFile(path) as archive:
        ensure(archive.namelist() == list(hashes) and not archive.comment,
               'Неверный состав или порядок ZIP.')
        for name, expected in hashes.items():
            with archive.open(name) as stream:
                ensure(hashlib.file_digest(stream, 'sha256').hexdigest() == expected,
                       'Неверная контрольная сумма в ZIP.')


def _root(path):
    root = Path(path)
    resolved = local(root, Path('.'))
    ensure(not resolved.drive.startswith('\\\\'), 'Укажите локальную папку.')
    return resolved


def export_book(base, run, *, library_dir, zip_dir, title=None, ratings=None, rows=None):
    """Validate first, prepare both editions outside the visible library, publish without replacement."""
    base, library, archives = map(_root, (base, library_dir, zip_dir))
    for root, other in ((library, archives), (library, base), (archives, base),
                        (library, bp.ROOT/'input'), (archives, bp.ROOT/'input')):
        ensure(not root.is_relative_to(other) and not other.is_relative_to(root),
               'Исходники, издание, библиотека и ZIP должны находиться в отдельных папках.')
    title = base.name if title is None else title
    ensure(isinstance(title, str) and not title.startswith('.') and not PureWindowsPath(title).is_reserved(),
           'Недопустимое название книги.')
    child(library, title)
    ensure(len((title+' · Original').encode('utf-16-le')) <= 510, 'Слишком длинное название книги.')
    folders = {v: child(library, f'{title} · {v}') for v in bp.VIEWS}
    archive = child(archives, title+'.zip')
    try:
        pages, dest, receipts, review = _verified(base, run, rows)
        beats = page_profile(pages, ratings)
    except (KeyError, TypeError, AttributeError, FileNotFoundError) as exc:
        raise ValueError('Повреждены или неполны исходники и квитанции книги.') from exc
    files = [f'{n:04}.png' for n in range(1, len(pages)+1)]
    profiles, existing, preserved, speeds = {}, set(), [], {}
    for view, folder in folders.items():
        records = {folder.name+'/'+f: beat for f, beat in zip(files, beats)}
        profile = dict(version=2, book=dict(title=folder.name, pageCount=len(files)), pages=records)
        profiles[view] = profile
        actual = records
        if folder.exists():
            existing.add(view)
            actual = _existing(folder, profile, files)
            if actual != records:
                preserved.append(view)
        speeds[view] = [actual[key]['speed'] for key in records]
    library.mkdir(parents=True, exist_ok=True)
    archives.mkdir(parents=True, exist_ok=True)
    hashes = {}
    cleaned = 0
    reused_zip = archive.exists()
    with TemporaryDirectory(dir=library, prefix='.sync-') as lib_tmp, \
            TemporaryDirectory(dir=archives, prefix='.sync-') as zip_tmp:
        staged = Path(zip_tmp)/'book.zip'
        with ZipFile(staged, 'x') as out:
            for view, folder in folders.items():
                work = Path(lib_tmp)/view
                if view not in existing:
                    work.mkdir()
                    (work/PROFILE).write_bytes(bp.serialize(profiles[view]))
                for name, p, ref in zip(files, pages, receipts):
                    source = child(child(dest, view), p['name']+'.png')
                    data = _png(source, ref[view]['sha256'], p['scan']['size'])
                    key = view+'/'+name
                    hashes[key] = bp.sha(data)
                    cleaned += hashes[key] != ref[view]['sha256']
                    if view in existing:
                        if digest(child(folder, name)) != hashes[key]:
                            raise FileExistsError(folder/name)
                    else:
                        (work/name).write_bytes(data)
                        ensure(digest(work/name) == hashes[key], 'Ошибка записи в библиотеку.')
                    info = ZipInfo(key)  # fixed timestamp, no host filenames or file attributes
                    info.create_system = 0
                    out.writestr(info, data)
        _check_zip(staged, hashes)
        checksum = digest(staged)
        ensure(not bp.attention(base) and bp.catalog(base) == pages,
               'Издание изменилось во время подготовки архива.')
        if reused_zip:
            if not archive.is_file() or digest(archive) != checksum:
                raise FileExistsError(archive)
        else:
            os.link(staged, archive)
        for view, folder in folders.items():
            if view not in existing:
                if folder.exists():
                    raise FileExistsError(folder)
                (Path(lib_tmp)/view).rename(folder)
    return dict(title=title, run=run, pages=len(files), folders={v:str(d) for v,d in folders.items()},
                zip=str(archive), sha256=checksum, bytes=archive.stat().st_size,
                speeds=[record['speed'] for record in beats], speeds_by_view=speeds,
                preserved_profiles=preserved, review_pages=review, sanitized_images=cleaned,
                reused=reused_zip and len(existing)==len(folders))
