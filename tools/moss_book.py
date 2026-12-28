"""MOSS Автор — личный профиль с палитрой автора. Одна книга, один проход на страницу."""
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
from moss_book_tones import enabled as tone_profile


def listing(rows):
    for i,rec in enumerate(rows):
        info=rec['scan']
        mark={'native':'','preserve':' · сохраню цветной оригинал','oversize':' · нужен отдельный режим для размера'}
        w,h=info['size']
        print(f"  {i+1:>3}   {Path(info['file']).name}    {w} × {h}{mark[rec['mode']]}")


def finish_pages(flow,routes,ready,ids):
    """The same post-processing path serves the historical CLI and Consistent."""
    print('Сверяю цвета одежды и волос.',flush=True)
    palette,scope=app.palette_scope(flow,routes,ready)
    pages=finish.context(flow,palette,scope,ids)
    if getattr(flow,'suppress_moire',False):
        from moss_book_raster import refine
        pages=refine(flow,palette,scope,pages,flow.context_root)
    if getattr(flow,'scan_light',False) or getattr(flow,'garment_memory',False):
        from moss_book_polish import refine as polish
        pages=polish(flow,palette,scope,pages)
    if getattr(flow,'print_palette',None):
        from moss_book_pigment import refine as pigment
        pages=pigment(flow,scope,pages)
    print('Проверяю печать по сканам.',flush=True)
    pages,notes=finish.letters(flow,ready,pages)
    return pages,notes


def process(flow,selection,prepare=False,resume=False,interactive=False,cached_only=False):
    """Stop means publish the finished prefix immediately. A later run can refine the set."""
    refs=bk.variants(flow.rows,selection)
    ids=sorted(set(refs.values()))
    flow.controls=interactive
    flow.palette_witnesses=[]
    flow.palette_skipped=[]
    with app.lock(flow.job):
        flow.initialize(resume)
        routes={}
        ready={}
        try:
            if ids:
                if cached_only:
                    ensure(all((flow.job/'routes'/f'{i}.json').is_file() for i in ids),
                           'Для части страниц нет маршрута. Режим готовых RAW, MOSS не запускался.')
                routes=flow.prepare(ids)
            if prepare:
                for i,row in routes.items():
                    print(flow.rows[i]['scan']['name'],'·',row['render'])
                print('Анализ завершён. Генератор не запускался.')
                return
            pages={}
            notes={}
            if ids:
                if cached_only:
                    ready=flow.done(routes)
                    missing=[flow.rows[i]['scan']['name'] for i in ids if i not in ready]
                    ensure(not missing,'Нет проверенного RAW для '+', '.join(missing)+'. MOSS не запускался.')
                else:
                    ready=flow.paint(routes)
                pages,notes=finish_pages(flow,routes,ready,ids)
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
    flow.preserve_accents=args.preserve_accents
    flow.preserve_groups=args.preserve_groups
    flow.preserve_ornaments=args.preserve_ornaments
    flow.flat_ornaments=args.flat_ornaments
    flow.suppress_moire=getattr(args,'suppress_moire',False)
    flow.scan_light=getattr(args,'scan_light',False)
    flow.garment_memory=getattr(args,'garment_memory',False)
    flow.wardrobe_archive=getattr(args,'wardrobe_archive',None)
    ensure(not flow.wardrobe_archive or (flow.garment_memory and not args.selection_only),
           'Архив нужен только при сверке одежды со всей книгой.')
    flow.material_review=getattr(args,'material_review',False)
    flow.selection_only=args.selection_only
    if args.pause:
        flow.pause()
        return
    force=getattr(args,'author_tones',False)
    disable=getattr(args,'preserve_tones',False) or (args.preserve_skin and not force)
    flow.author_tones=bool(count and not args.prepare and tone_profile(app.ADAPTER,force,disable))
    if count and not args.prepare and getattr(args,'print_palette',False):
        from moss_book_pigment import Palette
        flow.print_palette=Palette(app.ADAPTER,flow.poll)
        print('Сверю насыщенность и оттенки с печатными образцами автора.')
    if flow.author_tones:
        print('Применю измеренный профиль оттенков. Этот слой сохраняет яркость.')
    if flow.scan_light:
        print('Дополнительно сверю свет полутонов с исходным сканом.')
    if flow.garment_memory:
        print('Проверю цвет одежды по другим страницам книги.')
    output=process(flow,selected,args.prepare,args.resume or args.pick,args.pick,args.cached_only)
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
    parser.add_argument('--cached-only',action='store_true',help='Собрать из проверенных RAW. Генератор запрещён')
    parser.add_argument('--material-review',action='store_true',
                        help='Для новых маршрутов сверить кожу и ткань с крупным фрагментом оригинала')
    parser.add_argument('--selection-only',action='store_true',help='Сравнение без цветов из ранее обработанных страниц вне выбора')
    parser.add_argument('--suppress-moire',action='store_true',help='Проверить цветной муар по частоте растра до чтения текста')
    parser.add_argument('--scan-light',action='store_true',help='Бережно вернуть свет полутонов по исходному скану')
    parser.add_argument('--print-palette',action='store_true',help='Применить профиль печатных цветов перед проверкой текста')
    parser.add_argument('--garment-memory',action='store_true',help='Сверять одежду по двум другим оригиналам и их RAW в томе')
    parser.add_argument('--wardrobe-archive',type=Path,help='Дополнительный отчёт с проверенными RAW, путь от Logs')
    parser.add_argument('--preserve-light',action='store_true',help='Без художественной коррекции ярких портретов')
    parser.add_argument('--preserve-skin',action='store_true',help='Пропустить авторскую поправку оттенков кожи')
    parser.add_argument('--preserve-accents',action='store_true',help='Пропустить акценты на штриховке лица')
    parser.add_argument('--preserve-groups',action='store_true',help='Только прежние строгие связи между портретами')
    tones=parser.add_mutually_exclusive_group()
    tones.add_argument('--author-tones',action='store_true',help='Требовать проверенный профиль авторских оттенков')
    tones.add_argument('--preserve-tones',action='store_true',help='Вернуть расчёт 02.6 без дополнительной поправки оттенков')
    ornaments=parser.add_mutually_exclusive_group()
    ornaments.add_argument('--preserve-ornaments',action='store_true',help='Не восстанавливать цвет повторяющихся деталей')
    ornaments.add_argument('--flat-ornaments',action='store_true',help='Уточнять оттенок детали без дополнительных бликов')
    return parser.parse_args()


if __name__=='__main__':
    args=options()
    print('\nMOSS  •  Автор '+(finish.PALETTE_RELEASE if args.print_palette else finish.RELEASE)+'     /     локальный профиль     /     оригинальный размер\n')
    try:
        main(args)
    except KeyboardInterrupt:
        print('Остановлено.')
        raise SystemExit(130)
    except (ValueError,OSError) as exc:
        print('\nНе удалось завершить обработку.',exc)
        raise SystemExit(1)
