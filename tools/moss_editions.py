"""One-pass reading pair and compatible legacy RAW, Consistent and Pure MOSS exports."""
from pathlib import Path
from contextlib import ExitStack,contextmanager
import argparse
import re
import shutil
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from PIL import Image
import numpy as np
from mip import cloth_book as bk
from mip.cloth_book import child,ensure
from mip.runtime import digest,fingerprint,local_gpu_job
from moss_author_set import entry,checked
import moss_book_flow as app
import moss_pure

EDITIONS = {'original':'Original','consistent':'Consistent','pure':'Pure MOSS'}
VERSION = 'moss-editions-1'


def output_dir(book,mode):
    return child(child(ROOT/'Result',book),EDITIONS[mode])


def publish(book,mode,stem,source,size,*,cover=False):
    """Append-only export. A modified file never becomes a cache or gets overwritten."""
    folder = output_dir(book,mode)
    folder.mkdir(exist_ok=True,parents=True)
    desired = child(folder,stem+'.png')
    src = checked(source,ROOT/('input' if cover else 'Logs'))
    with Image.open(src) as im:
        ensure(list(im.size)==size and getattr(im,'n_frames',1)==1, 'Неверное разрешение страницы.')
        png = im.format=='PNG'
        ensure(cover or (png and im.mode=='RGB'), 'Нужен проверенный RGB PNG.')
    if png and desired.is_file() and digest(desired)==source['sha256']:
        return desired
    stage = child(folder,'.partial-'+uuid4().hex)
    try:
        with stage.open('xb') as f:
            if png:
                with src.open('rb') as raw:
                    shutil.copyfileobj(raw,f)
            else:
                with Image.open(src) as im:
                    im.convert('RGB').save(f,format='PNG')
        sha = digest(stage)
        if png:
            ensure(sha==source['sha256'],'Изменился исходный PNG.')
        else:
            with Image.open(stage) as im, Image.open(src) as original:
                ensure(digest(src)==source['sha256'] and
                       np.array_equal(np.asarray(im),np.asarray(original.convert('RGB'))),
                       'Не совпадает уже цветной оригинал.')
        if desired.exists() and digest(desired)!=sha:
            # Leave Fix and results from older editions byte-for-byte untouched.
            versions = child(child(folder.parent,'Versions'),EDITIONS[mode])
            alt = child(versions,sha[:16])
            alt.mkdir(parents=True,exist_ok=True)
            desired = child(alt,stem+'.png')
            print('Сохраняю новую версию отдельно.',desired,flush=True)
        if not desired.exists():
            # The Windows rename is no-replace and stays on this filesystem.
            stage.rename(desired)
        ensure(digest(desired)==sha,'Выходной файл был изменён, перезапись отменена.')
        return desired
    finally:
        if stage.is_file():
            stage.unlink()


def configure_consistent(flow):
    from moss_book import tone_profile
    from moss_book_pigment import Palette
    flow.author_tones = tone_profile(app.ADAPTER,False,False)
    flow.print_palette = Palette(app.ADAPTER,flow.poll)
    flow.scan_light = flow.garment_memory = True
    flow.selection_only = flow.suppress_moire = False
    flow.wardrobe_archive = None
    flow.preserve_light = flow.preserve_skin = flow.preserve_accents = False
    flow.preserve_groups = flow.preserve_ornaments = flow.flat_ornaments = False


def load_routes(flow,ids,can_generate):
    missing = [i for i in ids if not (flow.job/'routes'/f'{i}.json').is_file()]
    if missing:
        ensure(can_generate,'Сначала создайте Original для '+', '.join(flow.rows[i]['scan']['name'] for i in missing))
        return flow.prepare(ids)
    return flow.read_routes(ids)


def require_ready(flow,table):
    ready = flow.done(table)
    missing = [flow.rows[i]['scan']['name'] for i in table if i not in ready]
    ensure(not missing,'Сначала создайте Original для '+', '.join(missing)+'. Генератор не запускался.')
    return ready


class EditionFlow(app.Flow):
    """Keep the original GPU worker and its receipts intact. Report progress from the parent."""
    def __init__(self,book,rows,mode,notify,stop):
        super().__init__(book,rows)
        self.mode,self.notify,self.cancel = mode,notify,stop
        self.on_ready = None
        self.last_poll = 0
        self.failure = None

    @contextmanager
    def gpu_slot(self):
        """Serialize cooperating front ends. The child owns the actual GPU lock."""
        queue = child(ROOT/'Logs','moss-editions-queue')
        queue.mkdir(exist_ok=True)
        waiting = False
        while True:
            if self.poll():
                raise app.Pause()
            with ExitStack() as stack:
                try:
                    stack.enter_context(app.lock(queue))
                    # Check for a different MangaColorizer tool which is already active.
                    with local_gpu_job(ROOT):
                        pass
                except ValueError:
                    if not waiting:
                        self.notify('message','Жду освобождения видеокарты')
                        print('Жду освобождения видеокарты.',flush=True)
                        waiting = True
                else:
                    yield
                    return
            time.sleep(.65)

    def run(self,tool,*args,**kwargs):
        if tool in ('pure','guided_render'):
            ensure((self.mode,tool) in (('pure','pure'),('original','guided_render')),
                   'Попытка запустить генератор не в том режиме.')
        stage = {'pure':'Pure MOSS без Fan','guided_render':'Генерация MOSS + Fan',
                 'book_doctor':'Проверка моделей','cloth_maps':'Анализ материалов',
                 'wardrobe_index':'Сопоставление персонажей','letter_proof':'Проверка текста',
                 'hair_fields':'Согласование оттенков волос','cover_inset':'Сверка с обложкой'}
        with ExitStack() as stack:
            if kwargs.get('studio') or '--gpu' in args:
                stack.enter_context(self.gpu_slot())
            self.notify('message',stage.get(tool,'Анализ страницы'))
            self.last_poll = 0
            return super().run(tool,*args,**kwargs)

    def poll(self):
        if self.cancel() and not self.stop.exists():
            self.pause()
        if self.tracking and time.monotonic()-self.last_poll>1.5 and not self.failure:
            self.last_poll = time.monotonic()
            name,indices = self.tracking
            try:
                current = None
                for i in indices:
                    if (self.job/name/str(i)/'accepted.json').is_file() and self.on_ready:
                        self.on_ready(i)
                    elif current is None:
                        current = i
                if current is not None and self.events.exists():
                    with self.events.open('rb') as f:
                        f.seek(max(0,self.events.stat().st_size-1800))
                        ticks = re.findall(rb'([0-9]{1,3})%\|',f.read())
                    if ticks and int(ticks[-1])<100:
                        self.notify('step',dict(index=current,percent=int(ticks[-1])))
            except Exception as exc:
                # The child may be saving the next page. Wait for its controlled stop.
                self.failure = exc
                self.pause()
        return super().poll()


class Edition:
    def __init__(self,flow,selected,cached_only):
        self.flow = flow
        self.selected = sorted(set(selected))
        ensure(self.selected and all(type(i) is int and 0<=i<len(flow.rows) for i in self.selected),
               'Выберите страницы.')
        self.refs = bk.variants(flow.rows,self.selected)
        self.ids = sorted(set(self.refs.values()))
        self.cached_only = cached_only
        self.outputs = {}
        self.skipped = []
        self.ready = {}
        self.routes = {}
        self.emitted = set()

    def save(self,i,record=None,extra=None):
        flow = self.flow
        scan = flow.rows[i]['scan']
        src = entry(child(child(ROOT/'input',flow.book),Path(scan['file']).name))
        ensure(src['sha256']==scan['sha256'],'Изменился скан '+scan['name'])
        cover = record is None
        ensure(cover==(flow.rows[i]['mode']=='preserve'),'Неверный тип страницы.')
        info = dict(version=VERSION,book=flow.book,index=i,source=src,size=scan['size'],
                    mode=flow.mode,cover=cover)
        if cover:
            image = src
        else:
            origin = self.refs[i]
            fan = self.ready[origin]
            ensure(src['sha256']==fan['source']['sha256'],'Перепутаны исходные страницы.')
            image = record['raw']
            info.update(origin=origin,scan=fan['scan'],fan=fan['raw'],fan_record=fan['record'],
                        profile=flow.profile,adapter=None if flow.mode=='pure' else flow.adapter,
                        result=image,proof=record['record'],details=extra)
        if getattr(flow, 'pair_sink', None):
            flow.pair_sink(i, None if cover else image)
            self.outputs[i] = scan['name']
            return
        out = publish(flow.book,flow.mode,scan['name'],image,scan['size'],cover=cover)
        info['file'] = entry(out)
        logs = child(flow.job,'editions')
        logs.mkdir(exist_ok=True)
        app.immutable(child(logs,fingerprint(info)+'.json'),info)
        self.outputs[i] = out
        flow.notify('page',dict(index=i,path=str(out.relative_to(ROOT/'Result'))))
        print(f'{len(self.outputs)} / {len(self.selected)}  {out}',flush=True)

    def emit(self,origin,record,extra=None):
        if origin not in self.emitted:
            for i,key in self.refs.items():
                if key==origin:
                    self.save(i,record,extra)
            self.emitted.add(origin)

    def fan_page(self,i):
        if i not in self.emitted:
            if i not in self.ready:
                self.ready[i] = app.accepted(self.flow.job,self.routes[i],self.flow.adapter)
            ensure(self.ready[i],'Нет принятого RAW.')
            self.emit(i,self.ready[i])

    def original(self):
        flow = self.flow
        if not self.cached_only:
            for row in self.routes.values():
                flow.recover(row)
        self.ready = flow.done(self.routes) if not self.cached_only else require_ready(flow,self.routes)
        for i in list(self.ready):
            self.fan_page(i)
        missing = {i:r for i,r in self.routes.items() if i not in self.ready}
        if missing:
            flow.on_ready = self.fan_page
            try:
                self.ready.update(flow.paint(missing))
            finally:
                flow.on_ready = None
            for i in missing:
                self.fan_page(i)

    def consistent(self):
        from moss_book import finish_pages
        flow = self.flow
        configure_consistent(flow)
        pages,notes = finish_pages(flow,self.routes,self.ready,self.ids)
        ensure(set(pages)==set(self.ids),'Получены не все результаты 02.8.')
        for i in self.ids:
            if flow.poll():
                raise app.Pause()
            self.emit(i,dict(raw=pages[i],record=self.ready[i]['record']),
                      dict(release='02.8',palette=flow.palette_witnesses,ocr=notes.get(i),
                           pigment=flow.pigment_notes.get(i)))

    def execute(self,resume):
        flow = self.flow
        paused = False
        with app.lock(flow.job):
            flow.initialize(resume)
            try:
                if self.ids:
                    flow.notify('message','Проверка сохранённых RAW')
                    self.routes = load_routes(flow,self.ids,flow.mode=='original' and not self.cached_only)
                    if flow.mode!='original':
                        self.ready = require_ready(flow,self.routes)
                for i in self.selected:
                    if flow.poll():
                        raise app.Pause()
                    kind = flow.rows[i]['mode']
                    if kind=='preserve':
                        self.save(i)
                    elif kind=='oversize':
                        self.skipped.append(i)
                        print('Вне предела одного прохода',flow.rows[i]['scan']['name'],flush=True)
                if self.ids:
                    if flow.mode=='original':
                        self.original()
                    elif flow.mode=='consistent':
                        self.consistent()
                    else:
                        moss_pure.paint(flow,self.ready,self.cached_only,self.emit)
            except (app.Pause,KeyboardInterrupt):
                flow.pause()
                if flow.failure:
                    raise flow.failure
                if flow.mode=='original':
                    self.ready.update(flow.done(self.routes))
                    for i in list(self.ready):
                        self.fan_page(i)
                paused = True
            if not paused:
                ensure(len(self.outputs)+len(self.skipped)==len(self.selected),'Неполная выдача книги.')
            return dict(paused=paused,skipped=self.skipped,files=self.outputs)


def run(book,rows,selected,mode='original',cached_only=False,resume=False,interactive=False,
        notify=lambda event,data: None,stop=lambda:False,advisor=None,*,edition=None,restore='off'):
    if mode=='pair':
        from book_pairs import run_paired
        return run_paired(book,rows,selected,cached_only,resume,interactive,notify,stop,advisor,
                          edition=edition,**({'restore':restore} if restore!='off' else {}))
    ensure(restore=='off','Восстановление доступно для Original + Remake.')
    ensure(edition is None,'Метка доступна только для пары Original и Remake.')
    ensure(mode in EDITIONS,'Неизвестный режим.')
    flow = EditionFlow(book,rows,mode,notify,stop)
    flow.controls = interactive
    return Edition(flow,selected,cached_only).execute(resume)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--book',required=True)
    parser.add_argument('--mode',choices=['pair',*EDITIONS],default='pair',
                        help='pair = Original + Remake. original = historical RAW export only.')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--pages',help='1,3-5 or *')
    group.add_argument('--files',nargs='+')
    parser.add_argument('--cached-only',action='store_true')
    parser.add_argument('--edition',help='Named, separate reading pair for the same source book')
    parser.add_argument('--activate',action='store_true',help='Use this edition after full verification')
    parser.add_argument('--advisor',choices=('codex','grok','local'),
                        help='pair only. codex and grok send selected images and book context online.')
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    rows = bk.inventory(ROOT/'input',args.book)
    selection = bk.selection(rows,args.pages,args.files)
    if args.advisor and args.mode!='pair':
        parser.error('--advisor requires --mode pair')
    if args.activate and (args.mode!='pair' or args.edition is None):
        parser.error('--activate requires --mode pair --edition LABEL')
    result = run(args.book,rows,selection,args.mode,args.cached_only,args.resume,sys.stdin.isatty(),
                 advisor=args.advisor,edition=args.edition)
    if args.activate and not result['paused'] and not result['skipped']:
        from book_pairs import activate
        print('Активное издание',activate(args.book,args.edition))
    print('Пауза' if result['paused'] else 'Готово','· страниц',len(result['files']),
          '· пропущено',len(result['skipped']))


if __name__=='__main__':
    try:
        main()
    except (ValueError,OSError) as exc:
        print('Не удалось завершить обработку.',exc)
        raise SystemExit(1)
