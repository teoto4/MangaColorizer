"""Incremental automatic MOSS pipeline. No preliminary generators, chapter drafts or Fix memory."""
from pathlib import Path
import json
import shutil
import time

import numpy as np
from PIL import Image, ImageOps

from . import moss_color, moss_direct, moss_resident
from .runtime import digest, local


def existing_colour(source):
    """Require both broad coverage and varying chroma. Ignore sepia paper and small stamps."""
    with Image.open(source) as im:
        if im.mode in ('1', 'L', 'LA', 'I', 'F', 'I;16'):
            return None
        if getattr(im, 'n_frames', 1) != 1:
            raise ValueError('Нужна статичная страница')
        im = ImageOps.exif_transpose(im)
        if 'A' in im.getbands() or 'transparency' in im.info:
            rgba = im.convert('RGBA')
            im = Image.new('RGB', rgba.size, 'white')
            im.paste(rgba, mask=rgba.getchannel('A'))
        im = im.convert('RGB')
        im.thumbnail((512, 512), Image.Resampling.BILINEAR)
        pixels = np.array(im, dtype='f')
    spread = np.ptp(pixels, axis=2)
    chroma = pixels[..., :2] - pixels[..., 2:]
    variation = float(chroma.std(axis=(0, 1)).max())
    coverage, strong = (float(np.mean(spread >= threshold)) for threshold in (16, 32))
    if coverage >= .15 and strong >= .04 and variation >= 10:
        return dict(version='colour-scan-1', coverage=coverage, strong=strong, variation=variation)
    return None


def _write(path, data):
    with path.open('x', encoding='utf8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)


def _publish(record, job, dest, image, started):
    """Verify the saved grid, then use a same-volume non-overwriting Windows rename."""
    source = Path(job['source'])
    file = record / 'ready.png'
    if image is None:
        with Image.open(source) as im:
            if im.format == 'PNG' and im.getexif().get(274, 1) == 1:
                shutil.copyfile(source, file)
                if digest(file) != job['source_hash']:
                    raise ValueError('Изменилось содержимое PNG')
            else:
                normalized = ImageOps.exif_transpose(im)
                alpha = 'A' in normalized.getbands() or 'transparency' in normalized.info
                image = np.array(normalized.convert('RGBA' if alpha else 'RGB'))
    if image is not None:
        Image.fromarray(image).save(file)
    with Image.open(file) as saved:
        if (saved.format != 'PNG' or saved.size != tuple(job['dimensions']) or
                (image is not None and not np.array_equal(np.asarray(saved), image))):
            raise ValueError('Не совпали пиксели или размеры результата')
    if digest(source) != job['source_hash']:
        raise ValueError('Оригинал изменился во время работы')
    output_hash = digest(file)
    dest.mkdir(exist_ok=True, parents=True)
    for n in range(1, 100000):
        target = dest / (source.stem + ('' if n == 1 else f' ({n})') + '.png')
        if target.exists():
            continue
        try:
            file.rename(target)
            break
        except FileExistsError:
            continue
    else:
        raise FileExistsError(source.name)
    job.update(output=str(target.resolve()), output_hash=output_hash,
               seconds=round(time.perf_counter() - started, 4))
    _write(record / 'run.json', job)


def preserve(source, record, dest, job, evidence, started):
    with Image.open(source) as im:
        job['dimensions'] = ImageOps.exif_transpose(im).size
    job.update(colour_original=evidence, boxes=[[], []], ink_errors=0,
               color_pass=dict(mode='original', requested_mode=job['color_engine'],
                               version='colour-scan-1', page=job['source_hash'], changed=0))
    _publish(record, job, dest, None, started)
    print('Сохранён цветной оригинал ·', source.name, flush=True)


def receipts(root):
    """Build once per run. Do not copy or open raw images merely to index them."""
    logs = root / 'Logs'
    index = {}
    for folder in sorted(logs.glob('20*-*'), reverse=True):
        if not folder.is_dir() or folder.resolve() != folder:
            continue
        for record in folder.iterdir():
            if not record.name.isdecimal() or not record.is_dir():
                continue
            try:
                entry = local(logs, record / 'color-engine/moss/raw.json')
                if not entry.is_file() or entry.stat().st_size > 65536:
                    continue
                scan = json.loads(entry.read_bytes())['source']
                if isinstance(scan, str):
                    index.setdefault(scan, []).append(entry.parent)
            except (OSError, KeyError, TypeError, ValueError):
                continue
    return index


def reuse(root, candidates, weights, scan, original):
    """A matching filename or a similar picture is never sufficient."""
    for old in candidates:
        try:
            work = local(root / 'Logs', old)
            record = work.parent.parent
            if work.name != 'moss' or work.parent.name != 'color-engine':
                continue
            if any(local(work, Path(name)) != work / name for name in
                   ('scan.png', 'raw.json', 'raw.png', 'report.json')):
                continue
            report = work / 'report.json'
            run = local(record, Path('run.json'))
            if run.stat().st_size > 24*1024**2 or report.stat().st_size > 8*1024**2:
                continue
            job = json.loads(run.read_bytes())
            proof = json.loads(report.read_bytes())
            signed = job['color_pass']['moss']
            if (job['source_hash'] != original or job['personal_guidance'] is not False or
                    proof['source'] != original or proof['weights'] != weights or
                    signed['report_sha256'] != digest(report) or digest(work/'scan.png') != scan):
                continue
            raw, header = moss_color.load_raw(work, weights, scan)
            memory = header.get('memory', {})
            if not isinstance(memory, dict):
                continue
            if 'loader' in memory or memory.get('mode') == moss_resident.VERSION:
                if (memory.get('mode') != moss_resident.VERSION or
                        memory.get('loader') != digest(Path(moss_resident.__file__))):
                    continue
            if proof['draft'] == signed['draft'] == header:
                return work, raw, header
        except (OSError, TypeError, ValueError, KeyError):
            continue
    return None


def finish(root, record, dest, gray, job, state, stop, started, progress):
    from layout import layout, new_session
    from . import color_panels
    source = job['source_hash']
    if 'receipts' not in state:
        state.update(receipts=receipts(root), net=new_session(), cache={}, signature=moss_color.signature(root))
    weights = state['signature']
    work = record / 'color-engine/moss'
    work.mkdir(parents=True)
    Image.fromarray(gray).save(work / 'scan.png')
    scan = digest(work / 'scan.png')
    prior = reuse(root, state['receipts'].get(scan, []), weights, scan, source)
    if stop():
        raise InterruptedError('MOSS остановлен')
    if prior:
        old, raw, header = prior
        for name in ('raw.png', 'raw.json'):
            shutil.copyfile(old / name, work / name)
        if digest(work/'raw.png') != header['sha256'] or json.loads((work/'raw.json').read_bytes()) != header:
            raise ValueError('Слой MOSS изменился при копировании')
        print('MOSS Direct · использую проверенный RAW', flush=True)
    else:
        if progress:
            progress(message=f"MOSS Direct · генерирую цвет для {Path(job['source']).name}")
        if moss_color.verified(root, state['cache']) != weights:
            raise ValueError('Изменились веса MOSS')
        moss_color.run(root, work, stop, resident=True)
        raw, header = moss_color.load_raw(work, weights, scan)
    if stop():
        raise InterruptedError('MOSS остановлен')
    if scan != digest(work/'scan.png'):
        raise ValueError('Изменился исходник MOSS')
    if progress:
        progress(message=f"MOSS Direct · {'из сохранённого RAW' if prior else 'новый RAW'} · "
                         f"проверяю свет и штрихи {Path(job['source']).name}")
    job['boxes'] = layout(gray, session=state['net'])
    panels = color_panels.plan(gray, job, session=state['net'])
    job['color_panels'] = panels
    lock, balloons = moss_direct.paper(gray, job['boxes'], root, stop)
    def save_aligned(donor):
        Image.fromarray(donor).save(work / 'aligned.png')
    result, info = moss_direct.render(gray, raw, lock, panels, stop, save_aligned=save_aligned)
    info.update(source=source, version=moss_direct.VERSION, status='hypothesis', weights=weights,
                draft=header, reused=bool(prior), balloons=balloons, raw_size=raw.shape[1::-1],
                receipt_sha256=digest(work/'raw.json'), panels=len(panels),
                aligned_sha256=digest(work/'aligned.png'), aligned_size=gray.shape[::-1],
                code=digest(Path(moss_direct.__file__)), edges=digest(Path(moss_direct.press_edges.__file__)))
    _write(work/'report.json', info)
    job.update(dimensions=gray.shape[::-1], used_side=max(raw.shape[:2]), ink_errors=0,
               protected=info['locked'], color_pass=dict(
                   mode='moss_direct', requested_mode='moss_direct', version=moss_direct.VERSION,
                   generator='moss', page=source, ink_errors=0,
                   moss=dict(info, report_sha256=digest(work/'report.json'))))
    if stop():
        raise InterruptedError('MOSS остановлен')
    _publish(record, job, dest, result, started)
    state['receipts'].setdefault(scan, []).insert(0, work)
