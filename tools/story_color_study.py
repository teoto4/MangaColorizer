"""Assemble an offline, native-grid comparison. CPU only; never start a renderer."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'engine'), str(ROOT / 'tools')]
import story_ink as ink
import story_ink_gallery as view
import story_fan_probe as fan
from mip import ink_color
from mip.runtime import digest, fingerprint, local


def _write(base, name, data):
    ink.release.exclusive(local(base, Path(name)), data)


def prepare(job, guards, earlier, root, row):
    """Reuse the scan, untouched RAW and previously checked selective result."""
    n = row['number']
    key = f'{n:03}'
    dest = local(root, Path(key))
    guard_data = local(guards, Path(key + '.json')).read_bytes()
    guard = json.loads(guard_data)
    scan, raw, inputs = ink._inputs(job, n, guard)
    inputs['guard'] = ink._hash(guard_data)
    protected = ink.mask(scan.shape, guard['lines'], guard['bars'])
    checked = local(earlier, Path(key) / 'checked')
    prior = ink.release.read(local(checked, Path('receipt.json')))
    if any(v != prior[k] for k, v in inputs.items()):
        raise ValueError('Different selective study')
    prev_file = local(checked, Path('page.png'))
    prev = ink._image(prev_file, prior['page'], inputs['size'], 'RGB')
    start = time.monotonic()
    color, extended, fit = ink_color.transfer(scan, raw, protected)
    elapsed = round(time.monotonic()-start, 3)
    if not np.all(color[protected] == scan[protected, None]) or np.any(extended & protected):
        raise ValueError('Scan protection failed')
    delta = cv2.absdiff(raw, color).max(axis=2)
    alpha = np.minimum(1, np.sqrt(np.maximum(0, delta.astype('f')-6) / 85))[:, :, None]
    overlay = raw * (.30 * (1-alpha)) + np.array([255, 189, 78]) * alpha
    png = ink._png(color)
    diff = ink._png(np.rint(overlay).astype('uint8'))
    broad = ink._png(extended.astype('uint8')*255)
    for name, blob in [('scan.png', local(job, Path('scans')/(key+'.png')).read_bytes()),
                       ('raw.png', local(job, Path('Raw')/(key+'.png')).read_bytes()),
                       ('ink.png', prev_file.read_bytes()), ('color.png', png), ('map.png', diff),
                       ('extended.png', broad)]:
        _write(dest, name, blob)
    values = {k: view.metrics(scan, raw, image, protected, row['areas'])
              for k, image in [('raw', raw), ('ink', prev), ('final', color)]}
    receipt = dict(inputs, version=ink_color.VERSION, ink=prior['page'], final=ink._hash(png),
                   map=ink._hash(diff), mask=ink._hash(broad), alignment=fit,
                   extended=int(extended.sum()), protected=int(protected.sum()), values=values,
                   regions=fingerprint(row['areas']), libraries=dict(pillow=ink.PILLOW,
                   numpy=np.__version__, opencv=cv2.__version__),
                   code={p: digest(ROOT/p) for p in ('engine/mip/ink_color.py', 'engine/registration.py',
                        'engine/mip/ink_restore.py', 'tools/story_ink_gallery.py', 'tools/story_color_study.py')})
    ink.release.write(local(dest, Path('transfer.json')), receipt)
    print(key, 'print', elapsed, 'seconds', 'extended', receipt['extended'], flush=True)
    return receipt


def _study_page(job, guards, tests, root, row):
    n = row['number']
    key = f'{n:03}'
    base = local(root, Path(key))
    probe = local(tests, Path(key))
    guard_file = local(guards, Path(key+'.json'))
    guard = ink.release.read(guard_file)
    scan, raw, inputs = ink._inputs(job, n, guard)
    rec = ink.release.read(local(base, Path('transfer.json')))
    if (any(v != rec[k] for k, v in inputs.items()) or digest(guard_file) != rec['guard']
            or rec['regions'] != fingerprint(row['areas'])):
        raise ValueError('Wrong source, protection record or inspection areas')
    for file, field in [('scan', 'scan'), ('raw', 'raw'), ('ink', 'ink'), ('color', 'final'),
                        ('map', 'map'), ('extended', 'mask')]:
        if digest(local(base, Path(file + '.png'))) != rec[field]:
            raise ValueError('Modified preview ' + file)
    _, recipe, reference = fan.original(job, n)
    manifest = ink.release.read(local(probe, Path('probe.json')))
    native = local(probe, Path('native.json'))
    trial = ink.release.read(native)
    args = manifest['params']
    if (manifest['native'] != digest(native) or manifest['image'] != trial['sha256']
            or args['number'] != n or args['scene'] != fingerprint(recipe)
            or args['reference'] != rec['raw'] or args['version'] != 'story-fan/1'
            or not 0 < args['strength'] <= 1.5):
        raise ValueError('Different LoRA trial')
    fan.compare(reference, trial, fingerprint(args), args['strength'], trial['receipt']['memory']['author_layers'])
    test_raw = local(probe, Path('raw.png'))
    alternative = ink._image(test_raw, manifest['image'], rec['size'], 'RGB')
    protected = ink.mask(scan.shape, guard['lines'], guard['bars'])
    values = dict(rec['values'], fan=view.metrics(scan, raw, alternative, protected, row['areas']))
    _write(base, 'fan.png', test_raw.read_bytes())
    ink.release.write(local(base, Path('probe.json')), manifest)
    meta = dict(gain=f"{args['strength']:.2f}".rstrip('0').rstrip('.').replace('.', ','),
                proof=args['proof'], layers=trial['receipt']['memory']['author_layers'])
    return dict(row, key=key, adapterStudy=meta, values=values, size=rec['size'])


def finish(job, guards, tests, root, rows):
    items = [_study_page(job, guards, tests, root, row) for row in rows]
    if len({fingerprint(it['adapterStudy']) for it in items}) != 1:
        raise ValueError('Mixed strengths or checkpoints')
    template = Path(__file__).with_name('story_ink_view.html').read_text('utf-8')
    notes = [
        'Fan и цвет на скане', '',
        'Выберите версии над листом. Удерживайте пробел для просмотра MOSS RAW.',
        'Стрелки переключают страницы. Двойной щелчок меняет крупный план на страницу целиком.',
        'Кнопка «Разница» подсвечивает различия переноса и RAW независимо от выбранной пары.',
        '',
        'Скан — чёрно-белый оригинал. MOSS RAW — неизменённый результат с описанием страницы.',
        'Штрихи — ранее проверенное выборочное восстановление. Fan — новый отдельный прогон с адаптером.',
        'Цвет на скане — цвет и мягкий свет старого RAW с деталями исходника. Новая Fan здесь не используется.',
        '',
        'Контраст рассчитан на границах в заранее выбранных фрагментах. За 100 % принят контраст скана.',
        'Размах RGB сравнивает суммы разностей максимального и минимального канала относительно RAW.',
        'Сдвиг яркости измеряется по всей странице в единицах 0–255. Плюс означает осветление.',
        'Эти показатели не оценивают правильность цвета отдельных материалов или художественное качество.',
    ]
    for row in items:
        notes.extend(['', row['key']+' · '+row['title'], row['note']])
    _write(root, 'Review.txt', ('\r\n'.join(notes)+'\r\n').encode('utf-8-sig'))
    ink.release.write(local(root, Path('comparison.json')), items)
    _write(root, 'Index.html', view.render(items, template))
    return items


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job', type=Path, help='Reading-release job below Logs')
    cli.add_argument('guards', type=Path, help='Linked QA records below Logs')
    cli.add_argument('selective', type=Path, help='Checked selective study below Result')
    cli.add_argument('output', type=Path, help='New directory below Result')
    cli.add_argument('--probes', type=Path, help='Finish using numbered probe directories below Logs')
    cli.add_argument('--notes', type=Path, help='Optional per-page titles, notes and focus indices below Logs')
    args = cli.parse_args()
    cv2.setNumThreads(3)
    cv2.ocl.setUseOpenCL(False)
    job, guards = (local(ROOT/'Logs', p) for p in (args.job, args.guards))
    earlier, root = (local(ROOT/'Result', p) for p in (args.selective, args.output))
    if root.is_relative_to(earlier) or earlier.is_relative_to(root):
        raise ValueError('Use separate study folders')
    rows = ink.release.read(local(earlier, Path('review.json')))
    if not rows or len(set(r['number'] for r in rows)) != len(rows):
        raise ValueError('Expected distinct reviewed pages')
    if not args.probes:
        for row in rows:
            prepare(job, guards, earlier, root, row)
        return
    notes = ink.release.read(local(ROOT/'Logs', args.notes)) if args.notes else {}
    for row in rows:
        item = notes.get(f"{row['number']:03}", {})
        row['title'] = item.get('title', row['title'])
        row['note'] = item.get('note', 'Проверьте контуры, цвет и свет при увеличении.')
        row['focus'] = item.get('focus', row['focus'])
        if not -1 <= row['focus'] < len(row['areas']):
            raise ValueError('Bad inspection area')
    finish(job, guards, local(ROOT/'Logs', args.probes), root, rows)


if __name__ == '__main__':
    main()
