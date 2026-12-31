"""Two-phase import and story planning for one reviewed, local ZIP. No GPU or publication."""
import io
import re
import stat
import zipfile
from pathlib import Path, PureWindowsPath

from PIL import Image

import book_pairs as bp
import ai_color
import ai_memory
import ai_plan
import book_context
import manga_ai as ai
import story_release as sr
from mip.cloth_book import child, ensure, natural, EXTENSIONS
from mip.runtime import digest, fingerprint

VERSION = 'reading-batch/1'


def entries(archive):
    """Untrusted paths never become output paths. Only one flat sequence of images."""
    selected, parents, names = [], set(), set()
    for entry in archive.infolist():
        path = PureWindowsPath(entry.filename)
        ensure(not path.anchor and '..' not in path.parts and ':' not in entry.filename
               and not stat.S_ISLNK(entry.external_attr >> 16) and not entry.flag_bits & 1,
               'Небезопасный путь, ссылка или пароль в ZIP.')
        if entry.is_dir():
            continue
        if path.suffix.casefold() not in EXTENSIONS:
            ensure(path.suffix.casefold() in {'.txt', '.nfo', '.md', '.xml', '.db'},
                   'Неизвестный тип файла. Проверьте состав ZIP.')
            continue
        ensure(0 < entry.file_size <= 96*1024**2 and not path.is_reserved()
               and path.stem.casefold() not in names and path.stem == path.stem.strip()
               and not path.stem.endswith('.') and len(path.name) <= 120,
               'Слишком большой лист или конфликт имён.')
        parents.add(path.parent)
        names.add(path.stem.casefold())
        selected.append((path.name, entry))
    ensure(len(parents) == 1 and 2 <= len(selected) <= 500
           and sum(f.file_size for _, f in selected) <= 3*1024**3,
           'Ожидается одна последовательность из 2–500 страниц.')
    return sorted(selected, key=lambda a: natural(Path(a[0])))


def load_zip(collection, filename, alias, edition):
    home = child(bp.ROOT/'input', collection)
    archive = child(home, filename)
    ensure(archive.suffix.casefold() == '.zip' and archive.is_file(), 'Нет выбранного ZIP.')
    source = child(home, alias)
    base = bp.edition_folder(alias, edition)
    job = child(child(bp.ROOT/'Logs', 'reading-batch'), fingerprint([collection, alias, edition]))
    job.mkdir(parents=True, exist_ok=True)
    spec = dict(version=VERSION, collection=collection, archive=filename, sha256=digest(archive),
                book=alias, edition=edition)
    with sr.lock(job):
        if not (job/'import.json').exists():
            ensure(not source.exists() and not base.exists(), 'Выберите свободное имя книги и издания.')
        with zipfile.ZipFile(archive) as z:
            pages = entries(z)
            for name, _ in pages:
                child(source, name)
            sr.write(job/'import.json', spec)
            source.mkdir(exist_ok=True)
            index = []
            for name, info in pages:
                raw = z.read(info)
                with Image.open(io.BytesIO(raw)) as im:
                    ensure(im.format in {'JPEG','PNG','WEBP'} and min(im.size)>=240
                           and max(im.size)<=8192 and getattr(im,'n_frames',1)==1,
                           'Повреждённый или неподдерживаемый скан.')
                    im.verify()
                sr.exclusive(child(source,name), raw)
                index.append(dict(archive_member=info.filename, file=name, sha256=bp.sha(raw)))
        rows = bp.collection_inventory(collection, alias)
        ensure([(Path(r['scan']['file']).name, r['scan']['sha256']) for r in rows] ==
               [(p['file'],p['sha256']) for p in index] and digest(archive)==spec['sha256'],
               'Состав книги изменился при импорте.')
        sr.write(job/'sources.json', dict(inputs=index, rows=rows))
    return base, job, rows


def signature(base, rows, provider, reader_notes):
    return dict(version=VERSION, book=base.name, input=fingerprint(rows), provider=provider,
                instructions=reader_notes, policy=fingerprint(ai.contract('page')),
                overview=fingerprint(ai.contract('overview')),
                code={Path(m.__file__).name:digest(Path(m.__file__)) for m in
                      (ai_memory,ai_plan,ai_plan.direction,book_context)})


def verify_context(ctx, policy):
    ai.validate(ctx['analysis'],ai.SCHEMAS['page'])
    ensure(ctx['analysis']['status']=='ok' and ctx['policy']==policy['policy'] and
           ctx['provider']==policy['provider'] and ctx['prompt'].strip(), 'Непроверенный план.')


def plan_book(base, job, rows, *, provider, reader_notes='', notify=print, stop=lambda:False):
    """Plans are private drafts. Never insert future page descriptions into the published memory."""
    ai.check_provider(provider)
    ensure(not bp.attention(base) and not (base/'Fixed').exists(), 'Есть пропуски или правки.')
    policy=signature(base, rows, provider, reader_notes)
    selected=list(range(len(rows)))
    size=ai.settings()['overview_group']

    def ask(name,task,data,images):
        if reader_notes:
            data=dict(data, reader_context=reader_notes)
        return ai.ask(name,task,data,images)

    def prepare():
        sr.write(job/'policy.json',policy)
        sections=[]
        for start in range(0,len(rows),size):
            if stop():
                return None
            group=selected[start:start+size]
            notify(f'Обзор {group[0]+1}–{group[-1]+1}/{len(rows)}')
            def overview():
                data=ai_plan.group_data(rows,selected,group,sections)
                return ask(provider,'overview',data,[ai_plan.contact(rows,group)])
            result=ai_color.cached(job/f'overview-{start}.json',overview)
            ai.validate(result,ai.SCHEMAS['overview'])
            ensure(result['status']=='ok','Нет уверенного обзора.')
            sections.append(dict(numbers=[i+1 for i in group],**result))
        outline=book_context.save(base,rows,selected,sections,provider)
        drafts=[]
        for i,row in enumerate(rows):
            if stop():
                return None
            scan=row['scan']
            notify(f"Разбор {i+1}/{len(rows)} · {scan['name']}")
            record=ai_memory.snapshot(base,pages=drafts)
            record['outline']=outline
            record.pop('palette_index',None)
            stamp=fingerprint(record)
            def generate():
                ctx=ai_color.describe(rows,i,selected,sections,record,provider,ask=ask)
                return dict(page=scan, previous=stamp, context=ctx)
            value=ai_color.cached(job/'plans'/f'{i+1:03}.json',generate)
            ensure(value['previous']==stamp and value['page']==scan,'Изменилась история перед страницей.')
            ctx=value['context']
            verify_context(ctx,policy)
            drafts.append(dict(name=scan['name'],scan=scan,context=ctx,cover=row['mode']=='preserve'))
        result=dict(policy=fingerprint(policy),overview=fingerprint(outline),
                    plans=[fingerprint(d['context']) for d in drafts])
        sr.write(job/'planned.json',result)
        return result

    with sr.lock(job):
        ensure(not (job/'hold.json').exists(),'Книга отложена. Нужна проверка.')
        try:
            return prepare()
        except ai.AnalysisRefused:
            sr.write(job/'hold.json',dict(reason='refused',policy=fingerprint(policy)))
            raise


def read_plans(base, job, rows):
    policy=sr.read(job/'policy.json')
    result=sr.read(job/'planned.json')
    ensure(not bp.attention(base) and not (job/'hold.json').exists() and
           policy['book']==base.name and fingerprint(rows)==policy['input'] and
           result['policy']==fingerprint(policy) and len(rows)==len(result['plans']),
           'Нет полного проверенного плана этой книги.')
    outline=sr.read(child(base/'.context',result['overview']+'.json'))
    book_context.validate(outline,base)
    ensure(result['overview']==fingerprint(outline) and outline['sources']==book_context.sources(rows)
           and len(outline['selected'])==len(rows),'Изменился обзор.')
    contexts=[]
    for i, row in enumerate(rows):
        doc=sr.read(job/'plans'/f'{i+1:03}.json')
        value=doc['value']
        ctx=value['context']
        ensure(doc['sha256']==fingerprint(value) and value['page']==row['scan']
               and result['plans'][i]==fingerprint(ctx), 'Изменился лист или план.')
        verify_context(ctx,policy)
        contexts.append(ctx)
    return contexts


def checked_input(scan):
    source=child(child(bp.ROOT/'input',scan['collection']),scan['book'])
    path=child(source,Path(scan['file']).name)
    ensure(path.relative_to(bp.ROOT/'input').as_posix()==scan['file'] and digest(path)==scan['sha256'],
           'Изменился исходник.')
    return path


def verify_render(job, row, plan, page):
    """Check every cached or new render against this job. No network or GPU."""
    scan=row['scan']
    path=checked_input(scan)
    context=dict(page['context'])
    receipt=context.pop('render',None)
    ensure(context==plan and page['scan']==scan and page['raw_size']==scan['size']
           and not page['translation'] and not page['translation_mask'] and not page['guard_input'],
           'Выходные материалы отличаются от плана запуска.')
    if row['mode']=='preserve':
        ensure(page['cover'] and not page['raw'] and receipt is None
               and page['Original']==page['Remake'], 'Повторно обработан цветной лист.')
        return
    ensure(not page['cover'] and receipt and page['raw']['sha256']==receipt['raw'],
           'Не подтверждён файл MOSS.')
    if row['mode']=='oversize':
        import large_native
        ensure(large_native.verify(job,row,page['context'])==page['raw'],'Ошибка проверки фрагментов.')
    else:
        index=scan['position']+1
        data=dict(sha256=scan['sha256'],prompt=plan['prompt'],index=index,action='color')
        prepared=sr.scan(path,job/'scans'/f'{index:03}.png',data)
        raw,info=sr.verify(job,prepared,receipt['recipe'])
        ensure(receipt==dict(recipe=receipt['recipe'],source=prepared['scan'],seed=7,steps=30,
                             cfg=3,sampler='er_sde',fan=0,raw=info['sha256'])
               and raw.relative_to(bp.ROOT).as_posix()==page['raw']['file'],
               'Изменились параметры MOSS или путь RAW.')


def render_book(base, job, rows, *, notify=print, stop=lambda:False):
    """Resume one complete, approved plan. A pause only takes effect between pages."""
    spec=sr.read(job/'import.json')
    ensure(base==bp.edition_folder(spec['book'], spec['edition']) and
           not (base/'Fixed').exists() and rows==sr.read(job/'sources.json')['rows'],
           'Состав книги, издание или правки изменились.')
    contexts=read_plans(base,job,rows)
    work=child(job,'renders')
    work.mkdir(exist_ok=True)
    for row in rows:
        checked_input(row['scan'])
        if row['mode']=='oversize':
            import large_native
            ensure(large_native.supported(row['scan']['size']), 'Нет безопасного разбиения.')
        else:
            ensure(row['mode'] in ('native','preserve'),'Неизвестный режим.')
    with sr.lock(work):
        sr.write(work/'config.json',dict(version=VERSION, plan=digest(job/'planned.json'), code=sr.code()))
        for i,(row,plan) in enumerate(zip(rows,contexts)):
            if stop():
                return None
            scan=row['scan']
            name=scan['name']
            ready=child(base/'.pages',name+'.json').is_file()
            notify(f"{i+1}/{len(rows)} · {name} · "+('сверка' if ready else row['mode']))
            if not ready:
                ctx=dict(plan)
                if row['mode']=='preserve':
                    raw=None
                elif row['mode']=='oversize':
                    raw=large_native.render(work,row,ctx)
                else:
                    raw=ai_color.render(work,row,ctx)
                bp.publish(scan,raw,edition=spec['edition'],cover=raw is None,context=ctx)
            page=bp.read_page(base,name,scan)
            verify_render(work,row,plan,page)
            if not ready:
                bp.refresh(base)
                ai_memory.rebuild(base)
        pages=bp.catalog(base,verify=True)
        ensure([p['scan'] for p in pages]==[r['scan'] for r in rows] and not bp.attention(base),
               'Не все страницы вошли в издание.')
        bp.refresh(base)
        memory=ai_memory.rebuild(base)
        result=dict(book=base.name, completed=len(rows), memory=fingerprint(memory),
                    pages=[fingerprint(p) for p in pages])
        sr.write(job/'rendered.json',result)
        return result


def audit_book(base, job, rows, *, provider, notify=print, stop=lambda:False):
    import book_quality as quality
    manifest=sr.read(job/'rendered.json')
    pages=bp.catalog(base,verify=True)
    ensure(manifest['book']==base.name and [r['scan'] for r in rows]==[p['scan'] for p in pages]
           and manifest['pages']==[fingerprint(p) for p in pages] and not bp.attention(base)
           and not (base/'Fixed').exists(),'Проверка ожидает полную книгу без ручных правок.')
    checked=quality.review(base,list(range(len(rows))),provider=provider,
                           notify=lambda event,s:notify(s),stop=stop)
    if checked['paused']:
        return None
    return verify_audit(base,job,rows,pages,checked)


def verify_audit(base,job,rows,pages,checked):
    """Verify all masks before signing, including a print-only revision of a reviewed book."""
    import book_quality as quality
    from mip import ink_guard
    import numpy as np
    expected=[fingerprint(p) for p in pages]
    saved=sr.read(job/'rendered.json')
    ensure(saved['book']==base.name and saved['pages']==expected,'Состав выпуска изменился.')
    ensure(pages==bp.catalog(base,verify=True) and [p['scan'] for p in pages]==[r['scan'] for r in rows]
           and not bp.attention(base) and not (base/'Fixed').exists(),'Изменился состав проверяемой книги.')
    ensure(checked['checked']==checked['total']==len(rows) and not checked['paused'],'Не завершена проверка книги.')
    dest=child(base/'Quality',checked['run'])
    run=sr.read(dest/'run.json')
    ensure(run.pop('run')==checked['run']==fingerprint(run)[:20] and run['book']==base.name
           and run['sources']==expected and not run['withheld'] and run['total']==len(rows),
           'Проверка не относится ко всей книге.')
    review=[]
    for i, page in enumerate(pages):
        name=page['name']
        result=quality.load_page(dest,page)
        status=result['vision']['status']
        ensure(status!='refused', 'В проверке есть отложенные листы.')
        if (status=='uncertain' or any(a['state']=='review' for a in result['decisions'])
                or page['context'].get('render',{}).get('review')):
            review.append(i+1)
        gray,views,guard,locked=quality.layers(base,page)
        for view in bp.VIEWS:
            def read(parent,mode):
                return bp.pixels((parent/view/(name+'.png')).read_bytes(),mode,page['scan']['size'])
            diff=np.any(read(dest,'RGB')!=views[view],axis=2)
            mask=read(dest/'Masks','L')>0
            ensure(np.array_equal(diff,mask) and not (diff & locked).any() and
                   (ink_guard.respects_print(gray,guard,locked,diff) if view=='Original'
                    else not (diff & guard).any()) and
                   int(diff.sum())==result['receipts'][view]['changed'] and
                   (not page['cover'] or not diff.any()),'Нарушена защита рисунка или текста.')
    checked['review_pages']=review
    sr.write(job/('audited-'+checked['run']+'.json'),checked)
    return checked
