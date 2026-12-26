"""Index optional colour interpretations of the same original manga crop."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

import batch
from mip import atelier_color as tint,atelier_originals
from mip.runtime import local


def main():
    parser = argparse.ArgumentParser(description='Добавить в Ателье образцы из чистой раскраски MOSS+.')
    parser.add_argument('source',type=Path,help='run.json одной страницы или папка конкретного прогона в Logs')
    parser.add_argument('--anchor',default='',help='Код learn-… / scan-… для одного образца')
    parser.add_argument('--opacity',type=Path,help='Точная маска образца learn-… в Logs, float32 LE')
    parser.add_argument('--backup',action='store_true',help='Сохранить версии в Result/Recovery/AtelierColors')
    parser.add_argument('--restore',action='store_true',help='Источник — каталог копий или одного образца')
    args = parser.parse_args()
    if args.restore:
        if args.anchor or args.opacity or args.backup:
            parser.error('Для восстановления нужен только каталог с копиями.')
        folder = local(ROOT/tint.RECOVERY,args.source.absolute())
        items = [folder] if (folder/'proof.json').is_file() else sorted(folder.glob('tint-*'))
        if not items:
            parser.error('Копии не найдены.')
        for item in items:
            print(tint.restore(ROOT,item)['id'])
        return
    path = local(ROOT/'Logs',args.source.absolute())
    runs = [path] if path.is_file() else sorted(path.rglob('run.json'))
    if not runs or len(runs)>500 or path==(ROOT/'Logs').resolve():
        parser.error('Выберите один прогон до 500 страниц внутри Logs.')
    if (args.anchor or args.opacity) and len(runs)!=1:
        parser.error('Для конкретного портрета укажите журнал одной страницы.')
    source = ROOT/'input'
    groups = {}
    for page in batch.inputs(source,True,webp=True):
        groups.setdefault(str(page.parent.relative_to(source)),[]).append(page.name)
    book = {} if args.anchor.startswith('learn-') else atelier_originals.catalogue(ROOT,groups)
    count = matched = bad = 0
    for run in runs:
        try:
            rows = tint.register(ROOT,groups,run,token=args.anchor,matte=args.opacity,book=book)
            matched += bool(rows)
            for row in rows:
                if args.backup:
                    tint.backup(ROOT,row)
                print(row['anchor'],row['id'],flush=True)
                count += 1
        except (ValueError,TypeError,KeyError,OSError) as exc:
            bad += 1
            print('Пропущен',run,exc,file=sys.stderr)
    print(f'Страниц с портретами {matched}/{len(runs)}. Версий {count}. Ошибок {bad}.')
    if not count:
        print('Сначала соберите «Кто в главе» для тех же оригиналов.',file=sys.stderr)
    if bad or not count:
        raise SystemExit(1)


if __name__=='__main__':
    main()
