"""Read-only comparison of local job artifacts. Never expose a filesystem path over HTTP."""

import hashlib
import json
from pathlib import Path
import re
import secrets
from urllib.parse import quote
import os

from .runtime import local
from . import color_changes


MODES = dict(legacy='Start 2.2', precise='Precise', artistic='Artistic',
             context='Context 2.1', moss='MOSS 1.1', moss_plus='MOSS+ 1.3', draft='Черновик')


class Gallery:
    """Only images bound to a page by a checksum may be served."""

    def __init__(self,root):
        self.root = root.resolve()
        self.pages = []
        self.assets = {}

    def image(self,base,path,sha):
        if not isinstance(sha,str) or not re.fullmatch('[a-f0-9]{64}',sha):
            raise ValueError('У снимка нет контрольной суммы.')
        path = local(base,Path(path))
        path.relative_to(self.root)
        if path.suffix.casefold() not in ('.jpg','.jpeg','.png','.webp','.bmp') or not path.is_file():
            raise ValueError('Нет локального изображения.')
        # IDs contain neither paths nor digests of the original pages.
        key = secrets.token_urlsafe(15)
        self.assets[key] = (base.resolve(),path,sha)
        return key

    def add_run(self,record):
        logs = self.root/'Logs'
        record = local(logs,Path(record))
        path = local(record,Path('run.json'))
        job = json.loads(path.read_text('utf8'))
        work = record/'color-engine'
        report = job.get('color_pass',{})
        moss = report.get('moss',{})
        plus = report.get('moss_plus',{})
        requested = job.get('color_engine','legacy')
        actual = 'draft' if job.get('review_skipped') else report.get('mode','legacy')
        source = Path(job['source'])
        output = Path(job['output'])
        scan = self.image(self.root/'input',source,job['source_hash'])
        result = self.image(self.root/'Result',output,job['output_hash'])
        variants = dict(scan=scan)
        unavailable = []
        for name,file,sha in [
            ('legacy',work/'legacy.png',report.get('legacy_sha256')),
            ('precise',work/'precise.png',report.get('precise_sha256')),
            ('context',work/'context-2.1.png',report.get('context_sha256')),
            ('raw',work/'moss'/'raw.png',moss.get('draft',{}).get('sha256')),
            ('moss',work/'moss'/'baseline.png',moss.get('baseline_sha256'))]:
            if sha is not None and sha!=job['output_hash']:
                try:
                    variants[name] = self.image(logs,file,sha)
                except (ValueError,OSError):
                    unavailable.append(name)
        # Old recordings keep their actual version label, even after an upgrade.
        mode = MODES.get(actual,actual)
        if actual=='moss_plus' and plus.get('version')=='moss-plus-1.2':
            mode = 'MOSS+ 1.2'
        if actual=='moss_plus' and plus.get('version')=='moss-plus-1.4':
            mode = 'MOSS+ 1.4'
        if actual=='moss_plus' and plus.get('version')=='moss-plus-1.4.1':
            mode = 'MOSS+ 1.4.1'
        if actual=='moss_plus' and plus.get('version')=='moss-plus-1.5':
            mode = 'MOSS+ 1.5'
        second = plus.get('second') or {}
        if second.get('secondary'):
            directory = work/'moss/plus/second'
            try:
                receipt = local(record,directory/'raw.json').read_bytes()
                if hashlib.sha256(receipt).hexdigest()!=second['secondary']:
                    raise ValueError('Изменился журнал контрольного прохода')
                header = json.loads(receipt)
                if header['source']!=second['source'] or header['adapter']!=second['adapter']:
                    raise ValueError('Нет связи с контрольным проходом')
                variants['second'] = self.image(record,directory/'raw.png',header['sha256'])
            except (OSError,ValueError,TypeError,KeyError):
                unavailable.append('second')
            if second.get('prior') and second.get('status')=='applied':
                try:
                    variants['prior'] = self.image(record,directory/'prior.png',second['prior'])
                except (OSError,ValueError):
                    unavailable.append('prior')
        hands = plus.get('hands') or {}
        if hands.get('status')=='applied':
            try:
                variants['beforehands'] = self.image(record,work/'moss/plus/hands/prior.png',hands['prior'])
            except (OSError,ValueError,KeyError):
                unavailable.append('beforehands')
        notes = []
        counts = {}
        if second.get('status')=='applied':
            counts['prior'] = second.get('transfer',{}).get('changed')
        if hands.get('status')=='applied':
            counts['beforehands'] = hands.get('changed') or sum(
                x.get('changed',0) for x in hands.get('proposals',[]) if x.get('status')=='applied')
        for step,alias,caption in [('consensus','beforeconsensus','Крупный участок кожи'),
                                   ('seams','beforeseams','Оттенок кожи'),('eyes','beforeeyes','Глаза'),
                                   ('press','beforepress','Цвет и свет')]:
            item = plus.get(step) or {}
            n = item.get('changed',item.get('pixels',0))
            counts[alias] = n
            if item.get('prior') and n:
                try:
                    preview = local(record,work/'moss/plus'/step/'prior.png')
                    with preview.open('rb') as origin:
                        if hashlib.file_digest(origin,'sha256').hexdigest()!=item['prior']:
                            raise ValueError('Изменилось изображение до проверки.')
                    variants[alias] = self.image(record,preview,item['prior'])
                    notes.append(f'{caption} · цвет уточнён на {n:,} пикс.'.replace(',',' '))
                except (OSError,ValueError):
                    unavailable.append(alias)
            if step=='eyes' and item.get('status')=='no-profile':
                notes.append('Проверка глаз пропущена. Нет активного локального профиля.')
        variants['result'] = result
        if 'beforehands' in variants:
            for item in hands.get('proposals',[]):
                if item.get('status')=='applied':
                    x,y,r,b = item['rect']
                    notes.append(f"Кисть около ({(x+r)//2}, {(y+b)//2}) · {item['changed']} пикс. Сравните с «До проверки кистей».")
        wanted = MODES.get(requested,requested)
        config = job.get('config') or {}
        if requested=='moss_plus' and config.get('moss_checks') is True:
            wanted = ('MOSS+ 1.5' if config.get('print_finish') else
                      'MOSS+ 1.4.1' if config.get('skin_consensus') else 'MOSS+ 1.4')
        if actual!=requested or requested=='moss_plus' and config.get('moss_checks') is True and wanted!=mode:
            notes.append(f'Запрошен {wanted}. Сохранён {mode}.')
        if report.get('context_fallback') and actual in ('moss','moss_plus'):
            notes.append('Context был недоступен. Свет наложен поверх Precise.')
        if moss.get('alignment',{}).get('method')=='local-retry':
            notes.append('Первое совмещение отклонено. Повторный проход проверен по фрагментам.')
        if plus:
            detail = plus['detail']
            notes.append(f"Ослабленные штрихи в пикселях · {detail['before']:,} → {detail['after']:,}".replace(',',' '))
            n = plus.get('palette_pixels',0)
            notes.append(f"Палитра уточнена на {n:,} пикс.".replace(',',' ') if n else 'Общая палитра оставлена без изменений.')
            if plus.get('model',{}).get('status')=='inactive':
                notes.append('Использована исходная карта материалов. Профиль не выбран.')
            if second.get('status')=='applied':
                n = second['transfer']['changed']
                notes.append(f"Второй проход уточнил оттенок на {n:,} пикс. Проверьте холодные тени.".replace(',',' '))
            elif second.get('status') in ('alignment','abstained'):
                notes.append('Второй черновик проверен. Цвет оставлен без изменений.')
            press = plus.get('press') or {}
            if press.get('status')=='hypothesis':
                count = press.get('clothes',{}).get('changed',0)
                if count:
                    notes.append('Найдены похожие участки одежды. Проверьте оттенок на разных фигурах.')
                if press.get('profiles'):
                    notes.append('В профиле сверены оттенки радужки по другим ракурсам из главы.')
                if press.get('eyes'):
                    notes.append('Уточнён цвет вокруг радужки.')
            if press.get('status')=='unavailable':
                notes.append('Проверка света и деталей пропущена. Сохранена предыдущая версия.')
            if plus.get('warnings'):
                notes.append('Некоторые уточнения пропущены. Подробности в журнале.')
        if unavailable:
            notes.append('Некоторые промежуточные файлы недоступны.')
        panels = job.get('color_panels',[])
        if moss.get('layout',{}).get('sha256'):
            try:
                layout = local(logs,work/'moss/layout.json').read_bytes()
                if hashlib.sha256(layout).hexdigest()==moss['layout']['sha256']:
                    panels = json.loads(layout)['panels']
            except (OSError,ValueError,TypeError,KeyError):
                pass
        boxes = [p['rect'] for p in panels if len(p.get('rect',[]))==4]
        self.pages.append(dict(title=output.name,section=source.parent.name,variants=variants,panels=boxes,
            mode=mode,warning=actual!=requested or bool(plus.get('warnings')),notes=notes,
            changes=color_changes.describe(self.read,variants,counts),
            stats=dict(panels=moss.get('layout',{}).get('panels',job.get('understanding',{}).get('panels')),
                       portraits=moss.get('portraits'),transfers=len(moss.get('adjustments',[])) if moss else None,
                       seconds=round(job.get('seconds',0),1) or None)))

    def add_book(self,folder,report):
        """Show the verified MOSS+ file and the chapter copy side by side."""
        directory = local(self.root/'Result'/'Books',Path(folder))
        if (report.get('status')!='hypothesis' or len(report['pages'])!=len(self.pages)
                or not self.pages or report['count']!=len(self.pages)):
            raise ValueError('Несовместимое сравнение главы.')
        updated = []
        additions = Gallery(self.root)
        for page,out in zip(self.pages,report['pages']):
            variants = page['variants'].copy()
            current = variants['result']
            if (page['title']!=out['name'] or out['source']['output']!=self.assets[current][2]
                    or out['source']['page']!=self.assets[variants['scan']][2]
                    or out['ink_errors'] or out['luma_errors'] or 'beforebook' in variants):
                raise ValueError('Изменился порядок или версия результатов.')
            variants['beforebook'] = current
            variants['result'] = additions.image(directory,out['name'],out['sha256'])
            labels = dict(page.get('labels',{}),beforebook=page['mode'])
            n = out['changed']
            note = (f'Сверка по всей главе · уточнены оттенки волос на {n:,} пикс.'.replace(',',' ')
                    if n else 'Сверка по всей главе · оставлена исходная раскраска.')
            def read(key):
                return additions.read(key) if key in additions.assets else self.read(key)
            changes = color_changes.describe(read,variants,{'beforebook':n})
            for entry in page.get('changes',[]):
                changes.append(dict(entry,end='beforebook') if entry['end']=='result' else entry)
            updated.append(dict(page,variants=variants,mode='MOSS+ · по главе',
                                labels=labels,notes=[*page['notes'],note],changes=changes))
        self.assets.update(additions.assets)
        self.pages = updated

    def read(self,key):
        if key not in self.assets:
            raise ValueError('Нет такого изображения.')
        parent,path,sha = self.assets[key]
        path = local(parent,path)
        path.relative_to(self.root)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=sha:
            raise ValueError('Файл изменился после проверки.')
        mime = {'.png':'image/png','.jpg':'image/jpeg','.jpeg':'image/jpeg','.webp':'image/webp','.bmp':'image/bmp'}
        return data,mime[path.suffix.casefold()]

    def render(self,*,destination=None,heading='Сравнение раскраски',about=None):
        """For offline export, paths are local and relative to the generated HTML."""
        if not self.pages:
            raise ValueError('Ещё нет обработанных страниц.')
        if destination is None:
            images = {key:'proof-image/'+key for key in self.assets}
        else:
            destination = local(self.root,destination)
            # A static HTML page has no subsequent server-side read check.
            for key in self.assets:
                self.read(key)
            images = {key:quote(Path(os.path.relpath(path,destination.parent)).as_posix(),safe='/')
                      for key,(_,path,_) in self.assets.items()}
        state = dict(heading=heading,about=about or [],pages=self.pages,images=images)
        value = json.dumps(state,ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
        template = (self.root/'engine/comparison.html').read_text('utf8')
        return template.replace('/*DATA*/null',value).encode('utf8')
