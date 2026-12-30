"""Assemble an offline slider from completed story_ink and story_ink_check runs."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]

import story_ink as ink
from mip.runtime import local


def trial(scan, raw, blocked):
    """Negative control. Direct dark-mark transfer, no registration veto or light guard."""
    g = scan.astype('f')
    pen = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    dark = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, pen)
    y = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY).astype('f')
    drop = np.minimum(dark, np.maximum(0, y-g)) * np.clip((dark-32)/83, 0, 1) * .66
    drop[blocked] = 0
    return np.rint(raw * (1 - drop / np.maximum(y, 1))[:, :, None]).clip(0, 255).astype('uint8')


def metrics(scan, raw, paper, excluded, regions):
    """Registered edge contrast in fixed scan regions. No reward for reversed polarity."""
    def gradients(a):
        return (cv2.Scharr(a, cv2.CV_32F, 1, 0)/16, cv2.Scharr(a, cv2.CV_32F, 0, 1)/16)
    roi = np.zeros_like(excluded)
    for label, (x, y, u, v) in regions:
        if not (label and 0 <= x < u <= scan.shape[1] and 0 <= y < v <= scan.shape[0]):
            raise ValueError('Bad inspection region')
        roi[y:v, x:u] = True
    mask = roi & ~excluded & (cv2.Canny(scan, 190, 420, L2gradient=True) > 0)
    if not mask.any():
        raise ValueError('No measurable ink in inspection regions')
    src_x, src_y = gradients(scan)
    before = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY)
    after = cv2.cvtColor(paper, cv2.COLOR_RGB2GRAY)
    tx, ty = gradients(after)
    mag = np.sqrt(src_x[mask]**2 + src_y[mask]**2)
    projected = (src_x[mask]*tx[mask] + src_y[mask]*ty[mask]) / np.maximum(mag, 1)
    contrast = float(np.clip(projected, 0, mag).sum()) / max(1., float(mag.sum()))
    change = np.any(raw != paper, axis=2)
    c = np.ptp(raw, axis=2).sum()
    return dict(pixels=int(change.sum()), share=float(100*change.mean()),
                light=float((before.astype('f') - after).mean()),
                color=100*float(np.ptp(paper, axis=2).sum()) / float(c) if c else None,
                contrast=100*contrast, edges=int(mask.sum()),
                touched=int(change[excluded | (before >= ink.ink_restore.LIGHT)].sum()))


def sample(job, guards, root, row):
    number = row['number']
    key = f'{number:03}'
    dest = local(root, Path(key))
    guard_bytes = local(guards, Path(key+'.json')).read_bytes()
    guard = json.loads(guard_bytes)
    scan, raw, source = ink._inputs(job, number, guard)
    mask = ink.mask(scan.shape, guard['lines'], guard['bars'])
    source['guard'] = ink._hash(guard_bytes)
    before = ink.release.read(local(dest, Path('receipt.json')))
    after = ink.release.read(local(dest, Path('checked/receipt.json')))
    if (after['preview'] != before['page'] or
            any(before[k] != v or after[k] != v for k, v in source.items())):
        raise ValueError('Wrong preview, review or guard')
    first = ink._image(local(dest, Path('page.png')), before['page'], source['size'], 'RGB')
    final = ink._image(local(dest, Path('checked/page.png')), after['page'], source['size'], 'RGB')
    if not np.all(np.all(final == first, 2) | np.all(final == raw, 2)):
        raise ValueError('Review added content')
    proof = trial(scan, raw, mask)
    values = {k: metrics(scan, raw, page, mask, row['areas']) for k, page in
              [('raw', raw), ('trial', proof), ('first', first), ('final', final)]}
    if values['first']['touched'] or values['final']['touched']:
        raise ValueError('A protected region changed')
    difference = cv2.absdiff(raw, final).max(axis=2)
    if not np.array_equal(difference, ink._image(local(dest, Path('checked/change.png')),
                                               after['change'], source['size'], 'L')):
        raise ValueError('Wrong change map')
    alpha = np.minimum(1, np.sqrt(difference.astype('f') / 48))[:, :, None]
    overlay = raw * (.28 * (1-alpha)) + np.array([255, 189, 78]) * alpha
    files = {'scan.png': local(job, Path('scans')/(key+'.png')).read_bytes(),
             'raw.png': local(job, Path('Raw')/(key+'.png')).read_bytes(),
             'trial.png': ink._png(proof), 'map.png': ink._png(np.rint(overlay).astype('uint8'))}
    for path, data in files.items():
        ink.release.exclusive(local(dest, Path(path)), data)
    return dict(row, key=key, size=source['size'], values=values)


def render(rows, template):
    blob = json.dumps(rows, ensure_ascii=False, allow_nan=False).replace('<', r'\u003c')
    if template.count('/*REVIEW_DATA*/') != 1:
        raise ValueError('Bad viewer template')
    return template.replace('/*REVIEW_DATA*/', blob).encode('utf-8')


def gallery(job, guards, root):
    rows = ink.release.read(local(root, Path('review.json')))
    if not rows or len(set(r['number'] for r in rows)) != len(rows):
        raise ValueError('Expected distinct reviewed pages')
    items = [sample(job, guards, root, r) for r in rows]
    template = Path(__file__).with_name('story_ink_view.html').read_text('utf-8')
    report = local(root, Path('Review.txt'))
    if not report.exists():
        notes = [
            'Линии и свет',
            '',
            'Масштаб и положение синхронны. Удерживайте пробел, чтобы увидеть MOSS RAW.',
            '«Прямой перенос» оставлен для сравнения. «Итог» включает проверку коротких штрихов.',
            'На карте жёлтым отмечены различия между RAW и итоговой версией.',
            '',
            'Размах RGB сравнивает суммы разностей наиболее сильного и слабого каналов по всему листу.',
            'Падение яркости — среднее изменение яркости на шкале 0–255. Это общие показатели страницы.',
            'Проверьте границы, лица и тени в увеличении. Сверьте результат со сканом.',
        ]
        for item in items:
            notes.extend(['', item['key'] + ' · ' + item['title'], item['note']])
        ink.release.exclusive(report, ('\r\n'.join(notes) + '\r\n').encode('utf-8-sig'))
    ink.release.exclusive(local(root, Path('Index.html')), render(items, template))
    return items


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True, help='Completed job, relative to Logs')
    parser.add_argument('--guards', type=Path, required=True, help='Directory of guard JSONs under Logs')
    parser.add_argument('--folder', type=Path, required=True, help='Preview collection under Result')
    args = parser.parse_args()
    cv2.setNumThreads(3)
    print(len(gallery(local(ROOT/'Logs', args.job), local(ROOT/'Logs', args.guards),
                      local(ROOT/'Result', args.folder))), 'pages')
