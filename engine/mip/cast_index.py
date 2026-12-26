"""Visual chapter index. Grouping and conflict checks use only source scans."""
from contextlib import nullcontext
from html import escape
import json
from pathlib import Path
import time

from PIL import Image

from . import actor_memory as book, portrait_context as pc, visible_traits as vision
from .knowledge import Knowledge
from .runtime import digest, fingerprint, local
from .studio_cards import work_key


VERSION = 'cast-index-1'
KIND = 'understanding.portrait_groups'


def summarize(rows,features,observations):
    split = pc.affinity([],features)
    labels = book.cluster(rows,features,split,observations)
    return [dict(id='cast-'+fingerprint([rows[i]['id'] for i in members])[:16],
                 members=[rows[i]['id'] for i in members],status='hypothesis') for members in labels]


def segment(entries,context):
    """Bound comparison size. A new block starts at a page boundary."""
    pages,rows,vectors,scores = [],[],[],[]
    for entry,heads,features,traits in entries:
        if len(heads)>book.GROUP_LIMIT or len(heads)!=len(features) or len(heads)!=len(traits):
            raise ValueError('Inconsistent appearance counts')
        if len(rows)+len(heads)>book.GROUP_LIMIT:
            yield pages,rows,context(rows,vectors,scores)
            pages,rows,vectors,scores = [],[],[],[]
        pages.append(entry)
        rows.extend(heads)
        vectors.extend(features)
        scores.extend(traits)
    if pages:
        yield pages,rows,context(rows,vectors,scores)


def validate_files(root,paths):
    source = (root/'input').resolve()
    selected = [local(source,Path(p)) for p in paths]
    if not selected or len({p.parent for p in selected})!=1:
        raise ValueError('Выберите непустую папку одного произведения.')
    if len(set(selected))!=len(selected):
        raise ValueError('Повтор исходника.')
    folder = selected[0].parent
    if any(part.casefold()=='study' for part in folder.relative_to(source).parts):
        raise ValueError('Для главы нужна отдельная папка вне Study.')
    for path in selected:
        if not path.is_file() or path.suffix.casefold() not in ('.png','.jpg','.jpeg','.webp'):
            raise ValueError('Формат страницы не поддерживается.')
    return selected,work_key(source,folder)


def observe(root,paths,folder,reader,layout,stop,progress):
    import paint
    cache,seen = {},{}
    for at,path in enumerate(paths,1):
        if stop():
            raise InterruptedError('Сборка указателя остановлена')
        progress(at,len(paths),path.name)
        page = digest(path)
        entry = dict(offset=at,file=path.name,page=page)
        if page in seen:
            entry['duplicate_of'] = seen[page]
            yield entry,[],[],[]
            continue
        seen[page] = at
        gray = paint.read(path)
        if digest(path)!=page:
            raise ValueError('Изменился исходник при анализе')
        original = Image.fromarray(gray)
        entry['size'] = list(original.size)
        panels = layout.get(page,[])
        entry['panels'] = len(panels)
        rows = pc.portraits(root,gray,panels,page,cache)
        scores = []
        for i,row in enumerate(rows):
            if stop():
                raise InterruptedError('Сборка указателя остановлена')
            stamp = f'{at:04d}-{i+1:02d}.png'
            crop = original.crop(row['head'])
            crop.thumbnail((260,300),Image.Resampling.LANCZOS)
            with (folder/stamp).open('xb') as f:
                crop.save(f,'PNG')
            scores.append(reader.head(original,row['head']))
            row.update(page=page,offset=at,crop=stamp,thumbnail=digest(folder/stamp))
        yield entry,rows,pc.describe(gray,rows),scores


def build(root,paths,folder,*,layout=None,stop=lambda:False,progress=lambda *a:None,db=None,recheck=False):
    """Write an independent, append-only index. No confirmations or Fix reads."""
    start = time.monotonic()
    files,work = validate_files(root,paths)
    if stop():
        raise InterruptedError('Сборка указателя остановлена')
    folder = local(root,folder)
    if not any(folder.is_relative_to((root/d).resolve()) for d in ('Logs','Result')):
        raise ValueError('Cast index directory must be under Result or Logs')
    layout = layout or {}
    folder.mkdir(parents=True,exist_ok=False)
    reader = vision.Reader(root)
    sequence = observe(root,files,folder,reader,layout,stop,progress)
    data = dict(work=work,version=VERSION,method=book.VERSION,status='hypothesis',
                portraits=[],pages=[],groups=[],blocks=0,source_only=True,
                proof=dict(traits=reader.proof,cluster=digest(Path(book.__file__)),
                           views=digest(Path(pc.__file__)),index=digest(Path(__file__)),
                           detector=digest(root/'Config/portrait-weights.json'),
                           features=digest(root/'models/identity.onnx'),distance=digest(root/'models/distance.onnx'),
                           layout=fingerprint(layout)))
    compare = nullcontext(summarize)
    if recheck:
        from . import cast_recheck
        compare = cast_recheck.scorer(root,files,data,progress,stop)
    with compare as scoring:
        for block,(pages,rows,groups) in enumerate(segment(sequence,scoring),1):
            data['pages'].extend(dict(entry,block=block) for entry in pages)
            data['portraits'].extend(rows)
            data['groups'].extend(dict(g,block=block) for g in groups)
            data['blocks'] = block
    for path,item in zip(files,data['pages']):
        if digest(path)!=item['page']:
            raise ValueError('Глава изменилась во время сборки указателя')
    if stop():
        raise InterruptedError('Сборка указателя остановлена')
    data['seconds'] = round(time.monotonic()-start,2)
    evidence = dict(source='source-scans',method=VERSION,engine=book.VERSION,code=data['proof']['index'])
    entity = fingerprint([work,[p['page'] for p in data['pages']],data['proof']])
    data.update(entity=entity)
    render(data,folder)
    if db is None:
        db = Knowledge(root/'Logs/platform/knowledge.sqlite3')
    data['revision'] = db.append(work,KIND,entity,data,evidence,status='hypothesis')
    with (folder/'cast.json').open('x',encoding='utf-8') as stream:
        json.dump(data,stream,ensure_ascii=False,indent=2,allow_nan=False)
    return data


def render(data,folder):
    """Offline only. Captions are escaped, image IDs are generated locally."""
    rows = {r['id']:r for r in data['portraits']}
    pages = {p['offset']:p for p in data['pages']}
    groups = sorted(data['groups'],key=lambda g:(-len(g['members']),rows[g['members'][0]]['offset']))
    cards = []
    for i,group in enumerate(groups,1):
        members = [rows[k] for k in group['members']]
        count = len(set(r['offset'] for r in members))
        faces = []
        for item in members:
            line = escape(pages[item['offset']]['file'])
            stamp = escape(item['crop'],quote=True)
            sizes = item['head']
            detail = f"{sizes[0]}, {sizes[1]} · {sizes[2]-sizes[0]} × {sizes[3]-sizes[1]}"
            faces.append(f'<a href="{stamp}" title="{detail}"><img width="146" height="152" loading="lazy" '
                         f'src="{stamp}" alt="{line}"><span>{line}</span><small>{detail}</small></a>')
        key = 'single' if len(members)==1 else 'repeat'
        marker = ' · после сверки' if 'parents' in group else ''
        cards.append(f'<article class="{key}"><h2>Группа {i:02} <small>портретов {len(members)} · страниц {count}{marker}</small></h2>'
                     f'<div>{"".join(faces)}</div></article>')
    skipped = [p for p in data['pages'] if p.get('duplicate_of')]
    present = {r['offset'] for r in rows.values()}
    empty = [p['file'] for p in data['pages'] if p['offset'] not in present and 'duplicate_of' not in p]
    repeats = sum(len(g['members'])>=2 for g in groups)
    title = escape(data['work'])
    header = (f'<p class="over">MangaColorizer · {title}</p><h1>Кто появляется в главе</h1>'
              f'<p class="summary">{len(pages)} стр.　 {len(rows)} портретов　 {repeats} повторяющихся групп　 '
              f'{len(groups)-repeats} одиночных</p>'
              '<p>Здесь только фрагменты оригинала. Группа означает сходство по рисунку. '
              'Один герой может встретиться в нескольких группах. Совпадения не подтверждены.</p>'
              '<p>Под портретом указаны файл, левый верхний угол и размер вырезки в пикселях.</p>')
    if 'comparisons' in data:
        info = data['comparisons']
        initial = sum(len(c['before']) for c in info)
        n = sum(c['tested'] for c in info)
        total = sum(c['proposed'] for c in info)
        header += (f'<p>Повторная сверка · проверено пар групп {n} из {total} после отбора. '
                   f'Групп до сверки {initial}, после {len(groups)}. Это гипотезы о сходстве.</p>')
    if data['blocks']>1:
        header += f"<p>Глава разбита на независимые части ({data['blocks']}). Связи между ними не проверялись.</p>"
    if skipped:
        header += f'<p>Пропущены повторные файлы ({len(skipped)}).</p>'
    if empty:
        header += f'<p>Без уверенных портретов — {escape(", ".join(empty))}.</p>'
    controls = ('<input type="radio" name="tab" id="all" checked><label for="all">Все</label>'
                '<input type="radio" name="tab" id="repeat"><label for="repeat">Повторяются</label>'
                '<input type="radio" name="tab" id="single"><label for="single">Одиночные</label>')
    source = Path(__file__).with_name('cast_style.css').read_text(encoding='utf-8')
    content = ('<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
               '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src \'self\' file:; '
               'style-src \'unsafe-inline\'; base-uri \'none\'"><title>Герои главы</title>'
               f'<style>{source}</style><body><main>{header}{controls}<section>{"".join(cards)}</section></main></body></html>')
    with (folder/'index.html').open('x',encoding='utf-8') as stream:
        stream.write(content)
