"""MOSS Автор 02.1 — личный профиль с палитрой автора. Одна книга, один проход на страницу."""
import argparse
from pathlib import Path
import os
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip import cloth_book as bk
from mip.cloth_book import ensure
import moss_book_flow as app
import moss_book_finish as finish


def listing(rows):
    for i,rec in enumerate(rows):
        info=rec['scan']
        mark={'native':'','preserve':' · сохраню цветной оригинал','oversize':' · нужен отдельный режим для размера'}
        w,h=info['size']
        print(f"  {i+1:>3}   {Path(info['file']).name}    {w} × {h}{mark[rec['mode']]}")


def process(flow,selection,prepare=False,resume=False,interactive=False):
    """Stop means publish the finished prefix immediately. A later run can refine the set."""
    refs=bk.variants(flow.rows,selection)
    ids=sorted(set(refs.values()))
    flow.controls=interactive
    with app.lock(flow.job):
        flow.initialize(resume)
        routes={}
        ready={}
        try:
            if ids:
                routes=flow.prepare(ids)
            if prepare:
                for i,row in routes.items():
                    print(flow.rows[i]['scan']['name'],'·',row['render'])
                print('Анализ завершён. Генератор не запускался.')
                return
            pages={}
            notes={}
            if ids:
                ready=flow.paint(routes)
                print('Сверяю цвета одежды и волос.',flush=True)
                pages=finish.context(flow,routes,ready,ids)
                print('Проверяю печать по сканам.',flush=True)
                pages,notes=finish.letters(flow,ready,pages)
            return finish.export(flow,selection,refs,ready,pages,notes)
        except (app.Pause,KeyboardInterrupt):
            flow.pause()
            ready=flow.done(routes)
            if not ready:
                print('Остановлено до первой готовой раскраски. Индекс для продолжения сохранён.')
            else:
                print('Сохраняю страницы без ожидания итоговой проверки книги.')
            return finish.export(flow,selection,refs,ready,{i:r['raw'] for i,r in ready.items()},{},paused=True)


def main(args):
    home=ROOT/'input'
    book=args.book
    if not book:
        options=bk.books(home)
        ensure(options,'В Input нет папок с изображениями.')
        for i,name in enumerate(options):
            print(f'  {i+1:>3}   {name}')
        if args.list:
            return
        ensure(args.pick,'Задайте --book или используйте --pick.')
        value=input('\nНомер папки или Enter для выхода  ').strip()
        if not value:
            return
        ensure(value.isdecimal() and 1<=int(value)<=len(options),'Неверный номер папки.')
        book=options[int(value)-1]
    rows=bk.inventory(home,book)
    if args.list or args.pick:
        print('\n'+book)
        listing(rows)
    if args.list:
        return
    numbers=args.pages
    if args.pick and not args.files and not numbers:
        print('\nВведите номера из левого столбца. Например 4,6-8 или * для всей книги.')
        numbers=input('Страницы или Enter для выхода  ').strip()
        if not numbers:
            return
    selected=bk.selection(rows,numbers,args.files)
    too_big=[rows[i]['scan']['name'] for i in selected if rows[i]['mode']=='oversize']
    if too_big:
        print('Сохраню исходный размер. Пока пропускаю страницы вне предела одного прохода — '+', '.join(too_big))
    count=len(set(bk.variants(rows,selected).values()))
    kept=sum(rows[i]['mode']=='preserve' for i in selected)
    ensure(count or kept,'Для этого размера пока нужен режим разворотов.')
    print('Выбрано',len(selected),'· монохромных оригиналов',count,'· уже в цвете',kept,flush=True)
    flow=app.Flow(book,rows)
    flow.preserve_light=args.preserve_light
    flow.preserve_skin=args.preserve_skin
    if args.pause:
        flow.pause()
        return
    output=process(flow,selected,args.prepare,args.resume or args.pick,args.pick)
    if output:
        print('\nРезультат',output/'Готовые')
        if (output/'Сравнить.html').is_file():
            print('Сравнение',output/'Сравнить.html')
        if args.pick and os.name=='nt':
            os.startfile(output)


def options():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--book',help='Имя папки внутри Input')
    parser.add_argument('--pick',action='store_true',help='Показать меню выбора')
    parser.add_argument('--list',action='store_true',help='Показать папки или страницы, ничего не запускать')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--pages',help='Позиции от 1, например 1,4-6 или *')
    group.add_argument('--files',nargs='+',help='Имена файлов с расширением или без него')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--pause',action='store_true',help='Возьмите имя книги и тот же выбор страниц для паузы')
    group.add_argument('--resume',action='store_true',help='Продолжить прерванную книгу')
    parser.add_argument('--prepare',action='store_true',help='Только анализ, без MOSS')
    parser.add_argument('--preserve-light',action='store_true',help='Без художественной коррекции ярких портретов')
    parser.add_argument('--preserve-skin',action='store_true',help='Пропустить авторскую поправку оттенков кожи')
    return parser.parse_args()


if __name__=='__main__':
    print('\nMOSS  •  Автор 02.1     /     локальный профиль     /     оригинальный размер\n')
    try:
        main(options())
    except KeyboardInterrupt:
        print('Остановлено.')
        raise SystemExit(130)
    except (ValueError,OSError) as exc:
        print('\nНе удалось завершить обработку.',exc)
        raise SystemExit(1)
