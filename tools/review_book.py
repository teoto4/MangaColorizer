"""Recheck a finished MOSS+ chapter. No rerender and no changes to Start or Fix."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

import batch
from mip import book_review
from mip.runtime import local_gpu_job


def main():
    parser = argparse.ArgumentParser(description='Сверить оттенки волос в готовой главе MOSS+ 1.3')
    parser.add_argument('log',type=Path,help='Папка прогона под Logs с каталогами 1, 2 и далее')
    parser.add_argument('--cast',type=Path,help='Готовый cast.json по тем же страницам с записью в локальной базе')
    parser.add_argument('--no-recheck',action='store_true',help='Строить новый указатель без дополнительной проверки лиц')
    args = parser.parse_args()
    if args.no_recheck and args.cast:
        parser.error('Для сохранённого указателя способ сверки уже задан.')
    log = ROOT/'Logs'/book_review.stamp()
    with local_gpu_job(ROOT):
        log.mkdir(exist_ok=False)
        with batch.Stop(log) as stop:
            folder,info = book_review.publish(ROOT,args.log,cast=args.cast,recheck=not args.no_recheck,
                stop=stop,progress=lambda i,n,s:print(f'[{i}/{n}] {s}',flush=True))
    print(f"Изменено страниц {info['changed']} из {info['count']}. Исходная раскраска сохранена.")
    if folder:
        print(folder)


if __name__=='__main__':
    main()
