"""Publish a local, receipt-checked A/B album. This tool does not render or upload images."""
import argparse
from pathlib import Path
import shutil
import sys
from urllib.parse import unquote
from uuid import uuid4

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]
from mip.runtime import digest, local
from mip.wardrobe import check
from moss_author_set import entry, checked, read, write
from moss_continuity_publish import pack, child, TEMPLATE
from moss_region_review import panel


def label(m):
    if 'ab_error' in m:
        text = f"Ошибка a*b* {m['ab_error']:.2f} · ΔE76 {m['de76']:.2f} · пропуски {m['missed_pct']:.2f}%"
    else:
        text = f"C* {m['chroma']:.2f} · почти без цвета {m['low_chroma_pct']:.2f}% · штрихи {m['stroke_pct']:.2f}%"
    return text.replace('.', ',')


def average(rows):
    keys = set.intersection(*(set(r) for r in rows))
    return {k:round(float(np.mean([r[k] for r in rows])), 5) for k in sorted(keys)
            if all(isinstance(r[k], (int, float)) for r in rows)}


def table(rows, names):
    return {name:average([r[name] for r in rows]) for name in names}


class Album:
    def __init__(self, dest):
        self.dest = dest
        check(not dest.exists())
        self.temp = child(dest.parent, '.proof-'+uuid4().hex)
        self.temp.mkdir()
        self.sheets = []
        self.evidence = []
        self.report = {}
        self.links = {}

    def add(self, pics, name, title, src, caption, folder=None, file=None):
        with Image.open(src) as f:
            size = list(f.size)
            check(getattr(f, 'n_frames', 1) == 1)
        if pics:
            check(size == pics['scan']['size'])
        if folder:
            temp = child(self.temp, folder)
            temp.mkdir(exist_ok=True)
            dst = child(temp, file)
            check(not dst.exists())
            shutil.copyfile(src, dst)
            check(digest(src) == digest(dst))
            src = self.dest/dst.relative_to(self.temp)
        item = panel(self.dest, title, src, size, caption)
        link = item['path']
        check((self.dest/unquote(link)).resolve() == src)
        self.links[link] = digest(dst if folder else src)
        pics[name] = item

    def fan(self, folder, primary, donor):
        exp = read(folder/'experiment.json')
        self.evidence.append(entry(folder/'experiment.json'))
        groups = [[], []]
        stats = [[], []]
        for case in exp['pages']:
            rec = read(checked(case, ROOT/'Logs'))
            ref = rec['source']
            name = rec['name']
            log = local(folder, Path(name)/'scores.json')
            result = read(log)
            self.evidence.append(entry(log))
            check(result['case'] == case and result['previous'] == rec['steps']['final']['file']
                  and result['scan'] == rec['scan'] and result['raw'] == rec['raw'])
            control = int('ab_error' in result['original'])
            pics = {}
            self.add(pics, 'scan', 'Вход', checked(result['scan'], ROOT/'Logs'), 'Исходная сетка')
            self.add(pics, 'raw', 'Сохранённый RAW', checked(result['raw'], ROOT/'Logs'), 'Без новой генерации')
            self.add(pics, 'prior', '02.8 · '+primary, checked(result['previous'], ROOT/'Logs'), label(result['original']))
            self.add(pics, 'final', 'LoRA '+primary+' + цвета '+donor, checked(result['image'], folder),
                     label(result['cross']), None if control else primary+' с палитрой '+donor, name+'.png')
            shift = format(result['change']['ab_over3_pct'], '.1f').replace('.', ',')
            note = f'Одинаковые веса, свет и защита текста. Разница a*b* больше 3 на {shift}% полутонов. '
            if control:
                truth = checked(dict(file='input/'+ref['file'], sha256=ref['sha256']), ROOT/'input')
                self.add(pics, 'truth', 'Цветной оригинал', truth, 'Ранее использован для проверки и настройки')
                note += 'Оригинал служит для оценки. Меньшая ошибка a*b* означает более близкий цвет.'
            else:
                note += 'Цветного эталона нет. Более высокое C* показывает насыщенность и само по себе не подтверждает правильность оттенка.'
            groups[control].append(dict(name=ref['name'].zfill(3), book=ref['book'], variants=pics,
                                        kind='Контроль с ответом' if control else 'Перенос между книгами', note=note))
            stats[control].append(result)
        for group, rows, key, title in zip(groups, stats, ['fan', 'prints'], ['Fan · 02.8 и перенос', 'Fan · цветные оригиналы']):
            if group:
                self.sheets.append(dict(name=title, left='prior', pages=group))
                self.report[key] = table(rows, ['original','cross'])

    def prints(self, folder, precise, donor, primary):
        experiment = read(folder/'experiment.json')
        plan = read(checked(experiment['plan'], ROOT/'Logs'))
        self.evidence.append(entry(folder/'experiment.json'))
        group, all_stats, checks, seconds, peak = [], [], [], [], []
        for sample in plan['samples']:
            name = Path(sample['source']['file']).stem
            rec = local(folder, Path(name)/'scores.json')
            held = local(precise, Path(name)/'proof.json')
            self.evidence.extend([entry(rec), entry(held)])
            result, extra = read(rec), read(held)
            check(result['truth'] == sample['source'] and result['scan'] == sample['scan']
                  and entry(rec) == extra['stamp']['input'] and extra['stamp']['plan'] == entry(folder/'experiment.json'))
            signed = read(checked(result['receipt'], ROOT/'Logs'))
            check(signed['plan'] == experiment['plan'] and signed['raw'] == result['images']['raw'])
            seconds.append(result['elapsed'])
            peak.append(result['peak'])
            vals = result['metrics']
            pics = {}
            self.add(pics, 'scan', 'Серая копия', checked(sample['scan'], ROOT/'Logs'), 'Вход MOSS и анализа материалов')
            self.add(pics, 'raw', 'LoRA '+donor, checked(result['images']['raw'], ROOT/'Logs'), label(vals['raw']))
            self.add(pics, 'foreign', 'С палитрой '+primary, checked(result['images']['foreign'], folder), label(vals['foreign']))
            self.add(pics, 'matched', 'С палитрой '+donor, checked(result['images']['matched'], folder),
                     label(vals['matched']), 'Ijiise с палитрой', name+'.png')
            self.add(pics, 'final', 'Своя палитра и линии', checked(extra['image'], precise),
                     label(extra['metrics']), 'Ijiise с исходной яркостью', name+'.png')
            self.add(pics, 'truth', 'Цветной оригинал', checked(sample['source'], ROOT/'Logs'), 'Только для проверки')
            note = ('Один RAW для всех вариантов. «Своя палитра и линии» сохраняет яркость серой копии в каждом пикселе. '
                    'Для оценки пропусков учитываются места, где насыщенность C* в оригинале выше 12, а на выходе ниже 5. '
                    'Несколько фрагментов этой книги уже были в прошлом тесте.')
            group.append(dict(name=name, book=donor, kind='Целая страница · серая копия цветной печати',
                              note=note, variants=pics))
            checks.append(extra['checks'])
            all_stats.append(dict(vals, precise=extra['metrics']))
        self.sheets.append(dict(name=donor+' · полные страницы', left='truth', pages=group))
        self.report['whole'] = table(all_stats, ['raw','matched','foreign','precise'])
        self.report['checks'] = table(checks, ['before','after'])
        self.report['generation'] = dict(seconds=seconds, max_peak_mib=max(peak))

    def publish(self):
        html = pack(self.sheets)
        # Some colour controls are JPEG prints, so label source links by function.
        html = html.replace('Левый PNG ↗', 'Слева ↗').replace('Правый PNG ↗', 'Справа ↗').replace('PNG ↗','Открыть ↗')
        with (self.temp/'Сравнить.html').open('x', encoding='utf8') as f:
            f.write(html)
        write(self.temp/'summary.json', dict(summary=self.report, script=entry(Path(__file__)),
                                             template=entry(TEMPLATE), receipts=self.evidence, links=self.links))
        check(not self.dest.exists())
        self.temp.rename(self.dest)
        for link,sha in self.links.items():
            dest = (self.dest/unquote(link)).resolve()
            check(dest.is_relative_to(ROOT) and sha == digest(dest))
        print(self.dest, 'Verified', len(self.links), 'links')


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    for key in ('fan', 'whole', 'precise'):
        args.add_argument(key, type=Path)
    args.add_argument('album')
    opts = args.parse_args()
    album = Album(child(ROOT/'Result', opts.album))
    album.prints(local(ROOT/'Logs', opts.whole), local(ROOT/'Logs', opts.precise), 'Ijiise', 'Fan')
    album.fan(local(ROOT/'Logs', opts.fan), 'Fan', 'Ijiise')
    album.publish()
