"""Optional MOSS+ chapter pass. Keep every original colour run intact."""
from datetime import datetime
import json
from pathlib import Path
import secrets
from time import monotonic

from PIL import Image

from . import book_palette as palette, book_sources as sources, cast_index, portrait_judge
from .knowledge import Knowledge
from .runtime import digest, fingerprint, local


KIND = 'color.book_palette'
VERSION = 'moss-book-1'


def records(root,folder):
    folder = local(root/'Logs',Path(folder).absolute())
    selected = [local(folder,p) for p in folder.iterdir() if p.name.isdecimal() and p.is_dir()]
    selected.sort(key=lambda p:int(p.name))
    if (len(selected)<4 or any(p.name!=str(i) or p.parent!=folder for i,p in enumerate(selected,1))):
        raise ValueError('Укажите журнал одной главы с четырьмя или более страницами по порядку.')
    return selected


def inputs(root,selected):
    result = []
    for record in selected:
        path = local(record,Path('run.json'))
        if path.stat().st_size>24*1024**2:
            raise ValueError('Слишком большой журнал одной страницы.')
        job = json.loads(path.read_bytes())
        if (job.get('independent') is not False or job.get('personal_guidance') is not False
                or job.get('color_pass',{}).get('mode') not in ('moss_plus','original')
                or job['config']['mode']!='chapter' or job['config']['format']!='PNG'
                or job.get('review_skipped') or job.get('jpg')):
            raise ValueError('Подходит только чистый прогон главы MOSS+ в PNG.')
        result.append(local(root/'input',Path(job['source'])))
    return cast_index.validate_files(root,result)[0]


def stamp():
    return datetime.now().strftime('%Y%m%d-%H%M%S-')+secrets.token_hex(5)


def verify_inputs(root,records_dir,paths,expected):
    selected = records(root,records_dir)
    files = inputs(root,selected)
    if paths is not None and files!=list(paths):
        raise ValueError('Изменились порядок или состав главы.')
    if expected is not None and selected!=list(expected):
        raise ValueError('Пропущены журналы обработанных страниц.')
    return selected,files


def _check(stop):
    if stop():
        raise InterruptedError('Сверка палитры остановлена. Раскрашенные страницы сохранены.')


def _emit(folder,source,proof,picture):
    target = local(folder,Path(source.output.name))
    if target.suffix.casefold()!='.png' or target.exists():
        raise ValueError('Коллизия имён или неподдерживаемый тип результата главы.')
    if picture is None:
        blob = sources._bytes(source.output,source.proof['output'],256)
        with target.open('xb') as f:
            f.write(blob)
        sha = source.proof['output']
        if digest(target)!=sha:
            raise ValueError('Ошибка копирования страницы.')
    else:
        with target.open('xb') as f:
            Image.fromarray(picture).save(f,'PNG')
        with Image.open(target) as saved:
            if saved.mode!='RGB' or saved.size!=tuple(source.proof['dimensions']) or saved.tobytes()!=picture.tobytes():
                raise ValueError('Контроль готового PNG не пройден.')
        sha = digest(target)
    return dict(name=target.name,source=source.proof,sha256=sha,**proof)


def _write(root,folder,sheets,selected,files,index,roster,plans,stop,progress):
    entries = []
    prepared = False
    for i,source in enumerate(sheets):
        _check(stop)
        progress(i+1,len(files),'Сохраняю вариант главы')
        source.verify()
        stats = dict(changed=0,actions=[],checks=[],ink_errors=0,luma_errors=0)
        rgb = None
        if any(t['id'] in plans for t in source.observations):
            check,sheet = sources.open_page(root,selected[i],files[i],index['pages'][i],roster)
            if check!=source:
                raise ValueError('Данные портрета изменились во время сверки.')
            rgb,stats = palette.review(sheet,plans,source.panels,stop=stop)
            del sheet
            if not stats['changed']:
                rgb = None
        if rgb is not None and not prepared:
            folder.mkdir(exist_ok=False,parents=True)
            prepared = True
        entries.append(_emit(folder,source,stats,rgb) if prepared else None)
        del rgb
    if not prepared:
        return []
    for i,source in enumerate(sheets):
        if entries[i] is None:
            _check(stop)
            entries[i] = _emit(folder,source,dict(changed=0,actions=[],checks=[],ink_errors=0,luma_errors=0),None)
    return entries


def publish(root,log,*,cast=None,expected=None,paths=None,progress=lambda *a:None,
            db=None,stop=lambda:False,recheck=True):
    """Call under the normal local job lock. A supplied cast is revalidated in the KB."""
    start = monotonic()
    _check(stop)
    selected,files = verify_inputs(root,log,paths,expected)
    target = local(root/'Result',Path('Books'))
    mark = stamp()
    if db is None:
        db = Knowledge(root/'Logs/platform/knowledge.sqlite3')
    if cast is None:
        base = local(root/'Result',Path('Cast')/mark)
        cast_index.build(root,files,base,db=db,recheck=recheck and portrait_judge.available(root),
                         stop=stop,progress=lambda i,n,s:progress(i,n,'Сверяю портреты · '+s))
        cast = base/'cast.json'
    index,roster,cast_sha = sources.read_index(root,cast,files,db)
    sheets,entries = [],[]
    for i,(record,file,entry) in enumerate(zip(selected,files,index['pages']),1):
        _check(stop)
        progress(i,len(files),'Измеряю исходную палитру · '+file.name)
        source,sheet = sources.open_page(root,record,file,entry,roster)
        del sheet
        sheets.append(source)
        entries.extend(source.observations)
    if len({(p.proof['engine'],p.proof['models'],p.proof['settings']) for p in sheets
            if p.proof['engine']!='colour-scan-1'})>1:
        raise ValueError('Нельзя смешивать разные модели и конфигурации раскраски.')
    if len(entries)!=len({s['id'] for s in entries}):
        raise ValueError('Повторное наблюдение того же портрета.')
    plans = {r['id']:item for r in entries if (item:=palette.estimate(r,entries))}
    _check(stop)
    proof = dict(version=VERSION,status='hypothesis',work=index['work'],count=len(files),
                 palette=palette.VERSION,cast=dict(sha256=cast_sha,id=index['entity'],
                 revision=index['revision'],rechecked=bool(index['proof'].get('recheck'))),
                 code={k:digest(Path(m)) for k,m in [('review',__file__),('palette',palette.__file__),
                     ('sources',sources.__file__),('transport',palette.surface_tint.__file__),
                     ('light',palette.moss_light.__file__)]},observations=entries)
    if not plans:
        return None,dict(proof,changed=0,reason='no-evidence')
    stage = local(target,Path('.writing-'+mark))
    output = local(target,Path(mark))
    pages = _write(root,stage,sheets,selected,files,index,roster,plans,stop,progress)
    _check(stop)
    changed = sum(row['changed']>0 for row in pages)
    if not changed:
        return None,dict(proof,changed=0,reason='protected')
    if digest(cast)!=cast_sha:
        raise ValueError('Изменился указатель во время сверки.')
    for source in sheets:
        _check(stop)
        source.verify()
    entity = fingerprint([index['entity'],[s.proof['run'] for s in sheets]])
    proof.update(entity=entity,pages=pages,changed=changed,seconds=round(monotonic()-start,3))
    with (stage/'report.json').open('x',encoding='utf8') as stream:
        json.dump(proof,stream,ensure_ascii=False,allow_nan=False,indent=2)
    if output.exists():
        raise FileExistsError('Этот вариант уже сохранён.')
    stage.rename(output)
    evidence = dict(source='clean-moss-plus',version=VERSION,report=digest(output/'report.json'),
                    directory=output.relative_to(root).as_posix(),cast=cast_sha)
    revision = db.append(index['work'],KIND,entity,proof,evidence,status='hypothesis')
    return output,dict(proof,revision=revision)
