"""Read-only local inventory for Study. Never unpack files, execute workflows or start training."""
from datetime import datetime
import hashlib
from html import escape
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import warnings
import zipfile

from PIL import Image, ImageOps

EXT = {'.png','.jpg','.jpeg','.webp'}
ARCHIVES = {'.zip','.cbz'}
MAX_FILE = 48*1024**2
MAX_MEMBERS = 10000
MAX_TOTAL = 8*1024**3


def natural(s):
    return re.sub(r'\d+',lambda m:m[0].zfill(14),str(s).casefold())


def attribution(name, archive):
    """Keep filename hints and declared credits separate. Neither confirms a single identity."""
    stem = Path(name).stem
    title = re.sub(r'^(?:nhentai-)?\d+\s*-\s*','',stem,flags=re.I)
    m = re.match(r'^\[([^\]]+)\]',title)
    hint = m[1] if m else (title if title==stem else '')
    name_parts = re.fullmatch(r'(.+?)\s*\(([^()]+)\)',hint)
    author = name_parts[2] if name_parts else hint
    circle = name_parts[1].strip() if name_parts else ''
    credit = dict(filename_hint=hint,artist=author,circle=circle,source='filename' if hint else 'unknown',
                  confirmed=False)
    try:
        entry = archive.getinfo('meta.json')
        if entry.file_size>256*1024 or entry.flag_bits & 1:
            return credit
        meta = json.loads(archive.read(entry).decode('utf-8-sig'))
        tags = meta.get('tags') if isinstance(meta,dict) else None
        if not isinstance(tags,list):
            return credit
        for field,kind in [('circle','group'),('artist','artist')]:
            values = [t['name'].strip()[:140] for t in tags if isinstance(t,dict)
                      and t.get('type')==kind and isinstance(t.get('name'),str) and t['name'].strip()]
            if values:
                credit[field] = ', '.join(dict.fromkeys(values[:12]))
                if field=='artist':
                    credit['source'] = 'meta.json'
        if credit['source']=='filename' and credit['circle'].casefold()==author.casefold():
            credit.update(artist='',source='unknown')
    except (KeyError,ValueError,RuntimeError,RecursionError,zipfile.BadZipFile,OSError):
        pass
    return credit


def inspect(data):
    if len(data)>MAX_FILE:
        raise ValueError('файл больше 48 МБ')
    with warnings.catch_warnings(),Image.open(BytesIO(data),formats=['JPEG','PNG','WEBP']) as im:
        warnings.simplefilter('error',Image.DecompressionBombWarning)
        if im.width*im.height>28_000_000 or getattr(im,'is_animated',False):
            raise ValueError('слишком большой или многостраничный файл')
        im.load()
        # Metadata is never interpreted as instructions. Store only field names, not values.
        fields = sorted(set(k.lower() for k in im.info)&{'workflow','prompt','parameters','comment','description','exif'})
        thumb = ImageOps.contain(im.convert('RGB'),(96,96))
        rgb = thumb.get_flattened_data() if hasattr(thumb,'get_flattened_data') else list(thumb.getdata())
        color = sum(max(p)-min(p)>20 for p in rgb) / len(rgb)
        return dict(width=im.width,height=im.height,format=im.format,metadata=fields,
                    color_fraction=round(color,4),sha256=hashlib.sha256(data).hexdigest())


def inventory(folder):
    rows,seen = [],{}
    folder = folder.resolve()

    def add(work, path, read, credit=None):
        row = dict(work=work,source=path)
        if credit is not None:
            row['credit'] = credit
        try:
            row.update(inspect(read()))
            key = row['sha256']
            if key in seen:
                row['duplicate_of'] = seen[key]
            else:
                seen[key] = path
        except (OSError,ValueError,RuntimeError,zipfile.BadZipFile,Image.DecompressionBombError,
                Image.DecompressionBombWarning,EOFError,SyntaxError) as err:
            row['error'] = str(err)[:160]
        rows.append(row)

    for src in sorted(folder.rglob('*'),key=natural):
        if not src.is_file() or not src.resolve().is_relative_to(folder):
            continue
        name = src.relative_to(folder).as_posix()
        work = name.split('/')[0] if '/' in name else 'Отдельные файлы'
        if src.suffix.casefold() in EXT:
            def read_file():
                with src.open('rb') as f:
                    return f.read(MAX_FILE+1)
            add(work,name,read_file)
        elif src.suffix.casefold() in ARCHIVES:
            try:
                with zipfile.ZipFile(src) as z:
                    if len(z.filelist)>MAX_MEMBERS or sum(i.file_size for i in z.filelist)>MAX_TOTAL:
                        raise ValueError('Архив превышает лимит 10 000 файлов или 8 ГБ после распаковки.')
                    credit = attribution(src.name,z)
                    for entry in sorted(z.filelist,key=lambda i:natural(i.filename)):
                        p = PurePosixPath(entry.filename.replace('\\','/'))
                        if p.suffix.lower() not in EXT or entry.is_dir() or '__MACOSX' in p.parts or p.name.startswith('._'):
                            continue
                        label = name+' / '+str(p)
                        def read_member():
                            if p.is_absolute() or '..' in p.parts or ':' in str(p):
                                raise ValueError('Небезопасный путь внутри архива.')
                            if entry.file_size>MAX_FILE or entry.flag_bits & 1:
                                raise ValueError('Зашифрованный или слишком большой файл.')
                            with z.open(entry) as f:
                                return f.read(MAX_FILE+1)
                        add(name,label,read_member,credit)
            except (OSError,zipfile.BadZipFile,RuntimeError,ValueError) as err:
                rows.append(dict(work=name,source=name,error=str(err)[:160]))
        elif src.suffix.lower() in ('.rar','.cbr','.7z'):
            rows.append(dict(work=name,source=name,error='Используйте ZIP или CBZ.'))
    return rows


def compare_input(rows, src):
    """Flag exact overlap with project pages. Hash matches cannot certify a train/test split."""
    wanted = {r['sha256'] for r in rows if 'sha256' in r}
    existing = {}
    for path in sorted(src.rglob('*'),key=natural):
        relative = path.relative_to(src)
        if relative.parts[0].casefold()=='study' or path.suffix.casefold() not in EXT:
            continue
        if not path.is_file() or not path.resolve().is_relative_to(src.resolve()):
            continue
        with path.open('rb') as f:
            key = hashlib.file_digest(f,'sha256').hexdigest()
        if key in wanted:
            existing.setdefault(key,[]).append(relative.as_posix())
    for row in rows:
        if row.get('sha256') in existing:
            row['also_in_input'] = existing[row['sha256']]


def summarize(rows):
    works = {}
    for r in rows:
        item = works.setdefault(r['work'],dict(work=r['work'],credit=r.get('credit'),pages=0,
                    color=0,overlap=0,duplicates=0,errors=0))
        if 'error' in r:
            item['errors'] += 1
            continue
        item['pages'] += 1
        item['color'] += r['color_fraction']>.05
        item['overlap'] += 'also_in_input' in r
        item['duplicates'] += 'duplicate_of' in r
    return list(works.values())


def report(rows, out, pairs=()):
    out.mkdir(parents=True,exist_ok=False)
    (out/'inventory.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
    works = summarize(rows)
    (out/'works.json').write_text(json.dumps(works,ensure_ascii=False,indent=2),encoding='utf8')
    (out/'pairs.json').write_text(json.dumps(pairs,ensure_ascii=False,indent=2),encoding='utf8')
    unique = sum('sha256' in r and 'duplicate_of' not in r for r in rows)
    dups = sum('duplicate_of' in r for r in rows)
    errors = sum('error' in r for r in rows)
    overlap = sum('also_in_input' in r for r in rows)
    summary = f'Уникальных файлов {unique} · Точных дублей {dups} · Уже в Input {overlap} · Пропущено {errors}'
    html = ['<!doctype html><html lang="ru"><meta charset="utf-8"><title>Study · MangaColorizer</title>',
            '<style>body{background:#121719;color:#e5ebe8;font:16px/1.5 Segoe UI,sans-serif;margin:4%}h1,b{color:#b7ebd8}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:.6em;border-bottom:1px solid #35403c;overflow-wrap:anywhere}small{color:#a1b5b1}</style>',
            '<h1>Study · Входящие материалы</h1><b>'+summary+'</b>',
            '<p>Файлы остаются на диске. Обучение не запущено. Доля цвета приблизительна. Наличие метаданных не гарантирует полный рецепт.</p>',
            '<h2>Работы и предполагаемые авторы</h2><p>Каждый архив хранится отдельно. Подпись из метаданных или названия требует сверки. Цветной считается страница с долей цветных пикселей выше 5%.</p>',
            '<table><thead><tr><th>Работа</th><th>Художник</th><th>Кружок</th><th>Откуда</th><th>Изображений</th><th>С цветом</th><th>В Input</th></tr></thead><tbody>']
    for item in works:
        c = item['credit'] or {}
        origin = {'filename':'Название','meta.json':'meta.json'}.get(c.get('source'),'—')
        fields = [item['work'],c.get('artist') or 'Не определён',c.get('circle') or '—',origin,
                  item['pages'],item['color'],item['overlap']]
        html.append('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in fields)+'</tr>')
    html.append('</tbody></table><h2>Чёрно-белый оригинал и цвет</h2>')
    if pairs:
        html.append('<p>Сходство направлений штрихов до и после пробного совмещения. Максимум равен 1. Это проверка геометрии, правильность цвета требует просмотра. <a style="color:#b7ebd8" href="pairs.json">Подробные измерения</a></p>')
        html.append('<table><tr><th>Файлы</th><th>Есть в Input</th><th>До</th><th>После</th><th>Вывод</th></tr>')
        for pair in pairs:
            reg=pair.get('registration',{})
            fields=[', '.join(pair['files']),', '.join(pair.get('overlap',[])) or '—',
                    reg.get('raw','—'),reg.get('selected','—'),pair.get('note') or pair.get('error','—')]
            html.append('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in fields)+'</tr>')
        html.append('</table>')
    else:
        html.append('<p>Положите в Study/pair два одноимённых файла с разными расширениями, например 1.jpg и 1.webp.</p>')
    html.append('<h2>По страницам</h2><table><thead><tr><th>Источник</th><th>Размер</th><th>Цвет</th><th>Поля файла</th><th>Проверка</th></tr></thead><tbody>')
    for r in rows:
        verdict = r.get('error') or ('Дубль · '+r['duplicate_of'] if 'duplicate_of' in r else 'К просмотру')
        if 'also_in_input' in r:
            verdict += ' · Уже есть в Input — '+', '.join(r['also_in_input'])
        fields = [r['source'],f"{r['width']} × {r['height']}" if 'width' in r else '—',
                  f"{r['color_fraction']:.1%}" if 'color_fraction' in r else '—',
                  ', '.join(r.get('metadata',[])) or '—',verdict]
        html.append('<tr>'+''.join('<td>'+escape(v)+'</td>' for v in fields)+'</tr>')
    (out/'index.html').write_text(''.join(html)+'</tbody></table></html>',encoding='utf8')
    return summary


if __name__=='__main__':
    import os
    import sys
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'engine'))
    from study_pairs import inspect_pairs
    src = root/'input/Study'
    if not src.is_dir():
        raise SystemExit('Создайте папку input/Study и положите туда изображения, ZIP или CBZ.')
    folder = root/'Logs/study'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    incoming = inventory(src)
    compare_input(incoming,src.parent)
    print(report(incoming,folder,inspect_pairs(src,incoming)))
    print(folder/'index.html')
    if '--open' in sys.argv and os.name=='nt':
        os.startfile(folder/'index.html')
