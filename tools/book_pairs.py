"""Two reading editions from one witnessed render. All paths are local to the project."""
import argparse
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import uuid

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]
from mip import ink_color
from mip.cloth_book import child, ensure, inventory
from mip.runtime import digest, local
import layout
from story_ink import mask as text_mask, _png
from story_release import exclusive

VERSION = 'reading-pair/1'
VIEWS = ('Original', 'Remake')


def folder(book):
    return child(child(ROOT/'Result', 'Books'), book)


def collection_inventory(collection,book):
    """Address a single child of an input collection. Never flatten or copy source scans."""
    home=child(ROOT/'input',collection)
    rows=inventory(home,book)
    for row in rows:
        scan=row['scan']
        scan.update(collection=collection,file=collection+'/'+scan['file'])
    return rows


def edition_folder(book, edition=''):
    """Keep the original inventory identity, even when the reading copy has a label."""
    home=folder(book)
    ensure(isinstance(edition,str) and edition==edition.strip() and len(edition)<=64,
           'Некорректная метка издания.')
    return folder(book+' · '+edition) if edition else home


def _selection(book):
    return child(child(folder(book).parent,'.current'),sha(book.encode('utf8'))+'.json')


def current_edition(book):
    path=_selection(book)
    if not path.exists():
        return ''
    data=json.loads(path.read_bytes())
    ensure(data['book']==book and data['version']==VERSION,'Чужая запись выбора издания.')
    label=data['edition']
    ensure((edition_folder(book,label)/'.pages').is_dir(),'Нет файлов выбранного издания.')
    return label


def current_folder(book):
    return edition_folder(book,current_edition(book))


def attention(base,rows=None):
    """A withheld scan is never a successful render or an instruction to try another service."""
    path=child(base,'Attention.json')
    if not path.exists():
        return {}
    data=json.loads(path.read_bytes())
    ensure(data.get('version')=='reading-attention/1' and data.get('book')==base.name,
           'Файл отметок относится к другому изданию.')
    out={}
    for item in data['items']:
        i=item['position']
        ensure(type(i) is int and i>=0 and i not in out and item['status'] in ('refused','uncertain')
               and isinstance(item['reason'],str) and isinstance(item['name'],str)
               and len(item['sha256'])==64,'Повреждена отметка о пропуске.')
        if rows is not None:
            ensure(i<len(rows) and all(rows[i]['scan'][k]==item[k] for k in ('name','position','sha256')),
                   'Изменился исходник пропущенного листа. Выберите отдельное издание.')
        out[i]=item
    return out


def note_attention(base,rows,indices,status,reason):
    """One durable update even if an entire multi-image request was declined."""
    ensure(status in ('refused','uncertain') and reason,'Не указана причина пропуска.')
    entries=attention(base,rows)
    for i in indices:
        if i not in entries:
            scan=rows[i]['scan']
            item={k:scan[k] for k in ('position','name','sha256')}
            entries[i]=dict(item,status=status,reason=reason)
    base.mkdir(parents=True,exist_ok=True)
    atomic(child(base,'Attention.json'),serialize(dict(version='reading-attention/1',
           book=base.name,items=[entries[j] for j in sorted(entries)])))
    return [entries[i] for i in indices]


def note_refusal(base,rows,i):
    return note_attention(base,rows,[i],'refused','Помощник отказался обрабатывать лист. Перенаправления нет.')[0]


def activate(book,edition,*,acknowledge_skips=False):
    """Explicit selection only after a complete, verified export of this inventory."""
    base=edition_folder(book,edition)
    pages=catalog(base,verify=True)
    scans=inventory(ROOT/'input',book)
    excluded=attention(base,scans)
    ensure(not excluded or acknowledge_skips,'В этом издании есть отмеченные пропуски.')
    ensure(pages and [p['scan'] for p in pages]==[s['scan'] for i,s in enumerate(scans) if i not in excluded]
           and all(p.get('edition','')==edition for p in pages),
           'В издании есть пропуски или изменились исходники.')
    path=_selection(book)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        old=json.loads(path.read_bytes())
        ensure(old.get('book')==book and old.get('version')==VERSION,'Файл выбора уже занят.')
    atomic(path,serialize(dict(book=book,version=VERSION,edition=edition)))
    return base


def serialize(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, indent=1).encode('utf-8')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_ref(ref, roots=('Logs', 'Result')):
    path = local(ROOT, Path(ref['file']))
    ensure(any(path.is_relative_to(ROOT/d) for d in roots), 'Неожиданное расположение файла.')
    data = path.read_bytes()
    ensure(sha(data) == ref['sha256'], 'Изменился файл '+path.name)
    return data


def pixels(data, mode, size=None):
    with Image.open(io.BytesIO(data)) as im:
        ensure(getattr(im,'n_frames',1) == 1, 'Нужна одна страница.')
        ensure(not size or list(im.size) == list(size), 'Разный размер слоёв.')
        ensure(im.getexif().get(274, 1) == 1, 'Нужен скан без поворота.')
        return np.asarray(im.convert(mode))


@lru_cache(maxsize=1)
def detector():
    return layout.new_session()


def restored_path(base,stem,mask=False):
    dest=child(base,'Restored')
    return child(child(dest,'Masks') if mask else dest,stem+'.png')


def version_folder(base,version):
    ensure(isinstance(version,str) and len(version)==12 and
           all(c in '0123456789abcdef' for c in version),'Неверный номер версии.')
    return child(child(base,'Versions'),version)


def read_page(base, stem, scan=None, verify=True):
    path = child(child(base, '.pages'), stem+'.json')
    item = json.loads(path.read_bytes())
    expected=edition_folder(item['scan']['book'],item.get('edition',''))
    if 'variant' in item:
        ensure(base==version_folder(expected,item['variant']),'Другая версия страницы.')
    ensure(item['version'] == VERSION and item['name'] == stem and
           ('variant' in item or base.name == expected.name) and
           item['scan']['name'] == stem and
           (scan is None or all(item['scan'][k] == scan[k] for k in ('book','sha256','size','file','position'))),
           'Уже есть пара для другого исходника. Существующее издание сохранено.')
    if verify:
        for view in VIEWS:
            ensure(digest(child(child(base, view), stem+'.png')) == item[view],
                   'Изменилась страница '+stem+' · '+view)
        ensure(digest(child(child(base, '.pages'), stem+'.png')) == item['guard'],
               'Изменилась защита текста.')
        record=item['context'].get('restoration')
        if record:
            ensure(record['plan']['source']==item['scan']['sha256'] and
                   digest(restored_path(base,stem))==record['restored'] and
                   digest(restored_path(base,stem,True))==record['mask'],'Изменилось восстановление.')
    return item


def latest_version(base,scan):
    stem=scan['name']
    index=child(child(base,'Versions'),stem+'.json')
    if not index.is_file():
        return None
    pointer=json.loads(index.read_bytes())
    dest=version_folder(base,pointer['variant'])
    item=read_page(dest,stem,scan)
    ensure(item.get('variant')==pointer['variant'] and sha(serialize(item))==pointer['receipt'],
           'Изменилась дополнительная версия.')
    return dest,item


def can_repaint(item):
    ctx=item.get('context') or {}
    return bool(not item.get('cover') and ctx.get('prompt') and
                (ctx.get('analysis') or {}).get('status')=='ok')


def repaint(base,row,mode,notify):
    """Re-use the approved plan. Write one isolated pair and a last-success pointer."""
    import ai_color, scan_restore
    scan=row['scan']
    stem=scan['name']
    ensure(mode in scan_restore.MODES and scan['position'] not in attention(base),
           'Лист недоступен для повтора.')
    source=read_page(base,stem,scan)
    ensure(can_repaint(source) and ai_color.supported(row),'Нужен проверенный план раскраски этого скана.')
    ensure(digest(local(ROOT/'input',Path(scan['file'])))==scan['sha256'],'Изменился исходник.')
    from sync_shelf import Profile
    Profile(base,inventory(ROOT/'input',scan['book']),catalog(base)).save()
    ctx=dict(source['context'])
    old_mode=(ctx.get('restoration') or {}).get('plan',{}).get('mode','off')
    ensure(old_mode!=mode,'Основная пара уже собрана в этом режиме. Выберите другой вариант.')
    ctx.pop('render',None)
    ctx.pop('restoration',None)
    if 'prompt_plan' in ctx:
        ai_color.ai_plan.priority.verify(ctx)
    if mode!='off':
        ctx['restoration']=scan_restore.prepare(scan,mode,notify)
        if not ctx['restoration']['changed']:
            raise ValueError('Уверенных участков для восстановления нет. Существующая пара сохранена.')
    variant=uuid.uuid4().hex[:12]
    job=local(ROOT/'Logs',Path('page-repaint',variant))
    job.mkdir(parents=True)
    notify('message','Раскраска одной страницы по сохранённому плану · '+stem)
    raw=ai_color.render_planned(job,row,ctx)
    translation=None
    mask=source.get('translation_mask')
    if mask:
        text=pixels(read_ref(mask),'L',scan['size'])>0
        image=pixels(read_ref(raw),'RGB',scan['size']).copy()
        image[text]=pixels(read_ref(source['translation']),'RGB',scan['size'])[text]
        data=_png(image)
        translated=child(job,'translated.png')
        exclusive(translated,data)
        translation=dict(file=translated.relative_to(ROOT).as_posix(),sha256=sha(data))
    ensure(read_page(base,stem,scan)==source,'Основная пара изменилась во время повтора.')
    item=publish(scan,raw,context=ctx,edition=source.get('edition',''),variant=variant,
                 translation=translation,translation_mask=mask)
    pointer=child(child(base,'Versions'),stem+'.json')
    atomic(pointer,serialize(dict(variant=variant,receipt=sha(serialize(item)))))
    return version_folder(base,variant),item


def catalog(base, verify=False):
    pages = child(base, '.pages')
    return sorted([read_page(base, p.stem, verify=verify) for p in pages.glob('*.json')],
                  key=lambda p: p['scan']['position'])


def publish(scan, raw, *, guard=None, translation=None, translation_mask=None,
            context=None, legacy_size=False, cover=False, edition='', variant=None):
    """One append-only page. The receipt is the last file committed and the sole ready flag."""
    book, stem, size = scan['book'], scan['name'], scan['size']
    base = edition_folder(book,edition)
    if variant is not None:
        base=version_folder(base,variant)
    source = {'file': 'input/'+scan['file'], 'sha256': scan['sha256']}
    home=child(ROOT/'input',scan['collection']) if 'collection' in scan else ROOT/'input'
    ensure(child(child(home, book), Path(scan['file']).name) ==
           local(ROOT/'input', Path(scan['file'])), 'Подмена пути исходника.')
    source_data = read_ref(source, ('input',))
    meta = child(base, '.pages')
    receipt = child(meta, stem+'.json')
    dependencies = dict(raw=raw, guard_input=guard, translation=translation,
                        translation_mask=translation_mask, cover=cover)
    if receipt.exists():
        item = read_page(base, stem, scan)
        ensure(all(item[k] == value for k, value in dependencies.items()) and
               item['context'] == (context or {}), 'Пара уже выпущена с другими параметрами.')
        return item
    record=(context or {}).get('restoration')
    if record:
        import scan_restore
        ensure(not cover and not legacy_size,'Для восстановления нужен исходный размер скана.')
        cleaned,mask_data=scan_restore.read_cache(scan,record)
        scan_restore.check_bounds(scan,source_data,cleaned,mask_data)
        gray=pixels(cleaned,'L',size)
    else:
        gray = pixels(source_data, 'L', size)
    boxes, texts = layout.layout(gray, session=detector())
    if guard:
        witness = json.loads(read_ref(guard))
        ensure((witness['source'], witness['raw']) == (scan['sha256'], raw['sha256']),
               'Разметка текста от другой страницы.')
        protected = text_mask(gray.shape, witness['lines'], witness['bars'])
    else:
        protected = text_mask(gray.shape, [{'box': list(b)} for b in texts
                                            if (b[2]-b[0])*(b[3]-b[1]) < gray.size*.12], [])
    ensure(bool(translation) == bool(translation_mask), 'Нужны перевод и его маска.')
    if cover:
        ensure(not translation and not raw, 'Для цветной страницы используется сам исходник.')
        original = remake = _png(pixels(source_data, 'RGB', size))
        raw_size, registration, extended = size, {}, 0
    else:
        data = read_ref(raw)
        donor = pixels(data, 'RGB')
        raw_size = list(donor.shape[1::-1])
        if size != raw_size:
            ratio = raw_size[0] * size[1] / (raw_size[1] * size[0])
            ensure(legacy_size and abs(ratio - 1) < .015,
                   f'Несовпадение размера RAW {raw_size[0]} × {raw_size[1]} '
                   f'и скана {size[0]} × {size[1]}. Автомасштабирование отключено.')
            donor = cv2.resize(donor, tuple(size), interpolation=cv2.INTER_CUBIC)
        printed, extra, registration = ink_color.transfer(gray, donor, protected)
        extended = int(extra.sum())
        remake = data if data.startswith(b'\x89PNG') and size == raw_size else _png(donor)
        if translation:
            remake = read_ref(translation)
            ensure(remake.startswith(b'\x89PNG'), 'Перевод должен быть в формате PNG.')
            translated = pixels(remake, 'RGB', size)
            mask = pixels(read_ref(translation_mask), 'L', size) > 0
            ensure(not np.any((translated != donor).any(axis=2) & ~mask),
                   'Русская версия затрагивает рисунок за пределами перевода.')
            printed[mask] = translated[mask]
            protected |= mask
        original = _png(printed)
    guard_bytes = _png(protected.astype('uint8')*255)
    item = dict(version=VERSION, algorithm=ink_color.VERSION, scan=scan, name=stem,
                Original=sha(original), Remake=sha(remake), guard=sha(guard_bytes),
                raw_size=raw_size, panels=boxes, context=context or {}, extended=extended,
                alignment=registration, **dependencies)
    if edition:
        item['edition']=edition
    if variant is not None:
        item['variant']=variant
    if record:
        exclusive(restored_path(base,stem),cleaned)
        exclusive(restored_path(base,stem,True),mask_data)
    for view, data in zip(VIEWS, (original, remake)):
        exclusive(child(child(base, view), stem+'.png'), data)
    exclusive(child(meta, stem+'.png'), guard_bytes)
    exclusive(receipt, serialize(item))
    return read_page(base, stem, scan)


def atomic(path, data):
    """Replace only an index or a working copy owned by the application."""
    temp = child(path.parent, '.'+uuid.uuid4().hex)
    try:
        with temp.open('xb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def context_for(scan):
    """Optional reviewed story sidecar. Never attach text by page number alone."""
    src = child(child(child(ROOT/'Config','Story'),scan['book']),scan['name']+'.json')
    if not src.is_file():
        return {}
    doc = json.loads(src.read_bytes())
    ensure(doc.get('sha256') == scan['sha256'], 'Описание относится к другому скану.')
    return {k:str(doc[k]) for k in ('synopsis','panels','story','palette') if doc.get(k)}


def reader_data(base, pages):
    return {'book':base.name, 'pages':[
        dict(name=p['name'], size=p['scan']['size'], raw_size=p['raw_size'],
             translated=bool(p['translation']), summary=p['context'].get('synopsis',''),
             palette=p['context'].get('palette',''), cover=p['cover']) for p in pages]}


def reader_html(base, pages):
    raw = Path(__file__).with_name('fix_studio.html').read_text('utf8')
    data = json.dumps(reader_data(base,pages),ensure_ascii=False).replace('<',r'\u003c')
    return raw.replace('/*BOOK_DATA*/null', data).encode('utf-8')


def refresh(base):
    pages = catalog(base)
    if not pages:
        return
    path = child(base,'Review.html')
    if path.exists() and not path.read_bytes().startswith(b'<!doctype html><!-- reading-pair/1 -->'):
        raise FileExistsError('Review.html уже занят другим файлом.')
    atomic(path, reader_html(base,pages))
    command = (r'@echo off'+'\r\n'+r'cd /d "%~dp0..\..\.."'+'\r\n'+
               r'engine\python\python.exe -B -X utf8 tools\fix_studio.py --directory "%~dp0."'
               +'\r\nif errorlevel 1 pause\r\n')
    exclusive(child(base,'Fix 3.0.cmd'),command.encode('ascii'))


def run_paired(book, rows, selected, cached_only, resume, interactive, notify, stop, advisor=None,
               *, edition=None, restore='off'):
    """Do not initialize any producer for existing pairs, including historical imports."""
    import moss_editions as editions
    ensure(restore=='off' or (advisor and restore in ('auto','moss-v2')),'Для нового восстановления нужен разбор страницы.')
    indices = sorted(set(selected))
    ensure(indices and all(type(i) is int and 0<=i<len(rows) for i in indices),'Проверьте номера страниц.')
    if edition is None:
        edition=current_edition(book)
    base=edition_folder(book,edition)
    outputs, pending = {}, []
    excluded=attention(base,rows)
    skipped=[i for i in indices if i in excluded]
    indices=[i for i in indices if i not in excluded]
    linked=False
    # In a mixed selection the colour insert needs a palette record before
    # the next scan. A covers-only export stays offline and pixel-identical.
    read_colour=advisor is not None and not cached_only and any(
        rows[i]['mode']!='preserve' and not child(child(base,'.pages'),rows[i]['scan']['name']+'.json').exists()
        for i in indices)

    def done(index, item, cached=False):
        file = child(child(base, VIEWS[0]), item['name']+'.png')
        outputs[index] = file
        notify('paired', dict(index=index, cached=cached))

    def export(index, raw, context=None):
        nonlocal linked
        scan = rows[index]['scan']
        info = publish(scan, raw, cover=raw is None,edition=edition,
                       context=context_for(scan) if context is None else context)
        refresh(base)
        import ai_memory
        warning=ai_memory.remember(base)
        if warning:
            notify('message',warning)
        done(index, info)
        if not linked:
            linked=True
            from desktop_books import link_if_enabled
            warning=link_if_enabled(ROOT,base,book,edition)
            if warning:
                notify('message',warning)

    profile=None
    for i in indices:
        if stop():
            return dict(paused=True,skipped=skipped,files=outputs)
        scan = rows[i]['scan']
        if child(child(base,'.pages'),scan['name']+'.json').exists():
            ensure(digest(local(ROOT/'input',Path(scan['file'])))==scan['sha256'],'Изменился исходник.')
            done(i,read_page(base,scan['name'],scan),True)
        else:
            if not read_colour and not cached_only:
                from sync_shelf import Profile
                if profile is None:
                    profile=Profile(base,rows,catalog(base))
                profile.pages[i]['context']=context_for(scan)
                profile.planned.add(i)
            if rows[i]['mode']=='preserve' and not read_colour:
                export(i,None)
            else:
                pending.append(i)
    if profile is not None:
        profile.save()
    if pending and advisor is not None:
        if cached_only:
            return dict(paused=False,skipped=sorted(skipped+pending),files=outputs)
        import ai_color
        paused=ai_color.produce(base,rows,indices,pending,advisor,export,notify,stop,
                                **({'restore':restore} if restore!='off' else {}))
        markers=attention(base,rows)
        return dict(paused=paused,skipped=sorted(skipped+[i for i in pending if i in markers]),files=outputs)
    if pending:
        flow = editions.EditionFlow(book,rows,'original',notify,stop)
        flow.controls = interactive
        flow.pair_sink = export
        result = editions.Edition(flow,pending,cached_only).execute(resume)
        return dict(paused=result['paused'], skipped=sorted(skipped+result['skipped']), files=outputs)
    refresh(base)
    return dict(paused=False,skipped=skipped,files=outputs)


def import_plan(path):
    """Local archive import. SHA-bound inputs only, no inference fallback."""
    plan = json.loads(local(ROOT/'Logs',path).read_bytes())
    ensure(isinstance(plan,list) and 0<len(plan)<=500, 'Нужны записи страниц одной книги.')
    book = plan[0]['scan']['book']
    scans = inventory(ROOT/'input',book)
    seen = set()
    for row in plan:
        scan = row['scan']
        i = scan['position']
        ensure(type(i) is int and 0<=i<len(scans) and i not in seen and scans[i]['scan']==scan,
               'Источник или положение страницы не совпадают с планом.')
        ensure((scans[i]['mode']=='preserve') == bool(row.get('cover')),
               'Изменился тип страницы.')
        seen.add(i)
    for row in plan:
        publish(**row)
    refresh(folder(book))
    return len(seen)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--import-plan',type=Path,required=True,help='Local JSON relative to Logs')
    cv2.setNumThreads(3)
    print('Проверено пар',import_plan(parser.parse_args().import_plan))
