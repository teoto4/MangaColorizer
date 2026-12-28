"""One immutable work index, optional render branches and incremental MOSS receipts."""
import os
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

os.environ['OPENBLAS_NUM_THREADS']='4'
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
from mip import cloth_book as bk,cloth_contracts
from mip.cloth_book import ensure,child
from mip.runtime import digest,fingerprint,local
from moss_author_set import entry,checked,read,write
from moss_continuity_report import guided

PROFILE='author02-ready'
ADAPTER=ROOT/'models/moss-author'/PROFILE
CPU=ROOT/'engine/python/python.exe'
STUDIO=ROOT/'engine/studio_runtime/py/python.exe'


def immutable(path,data):
    if path.exists():
        ensure(read(path)==data,'Изменились параметры сохранённого запуска. '+path.name)
        return
    stage=path.with_name('.partial-'+uuid4().hex)
    write(stage,data)
    ensure(not path.exists(),'Параллельная запись задания.')
    stage.rename(path)


@contextmanager
def lock(job):
    """Single writer per source volume, in addition to the subprocess GPU lock."""
    with (job/'book.lock').open('a+b') as f:
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            def acquire():
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            def acquire():
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            acquire()
        except OSError as e:
            raise ValueError('Эта книга уже обрабатывается.') from e
        yield


class Pause(Exception):
    pass


def require_all(files):
    for path in files:
        ensure(path.is_file(),'Часть этапа не завершена. Отсутствует '+str(path))


def accepted(job,row,adapter,verify_inputs=True):
    """A partial directory or a bare PNG never counts as a completed page."""
    i=row['index']
    run=child(job,row['render'])
    mark=run/str(i)/'accepted.json'
    if not mark.is_file():
        return None
    raw,meta,gray,guide,native=guided(job,run,i)
    plan=read(run/'setup.json')
    if 'replay' in meta or (mark.parent/'replay.json').exists():
        from mip import cloth_reuse as reuse
        log=read(mark.parent/'replay.json')
        ensure(log['target']==plan and log['request']['mask']==guide['mask']['sha256']
               and log['request']['adapter']==plan['proof'],
               'Изменились параметры перенесённого результата.')
        reuse.verify_copy(meta,log,mark.parent)
    ensure(guide['source']==row['source'] and meta['guide']==row['guide_sha'] and
           guide['setup']==row['setup'] and plan['proof']['sha256']==adapter and
           plan['strength']==1. and native['size']==row['size'] and
           native['padded']==list(bk.full_geometry(*row['size'])) and
           meta.get('constraint')==row['policy'],'Страница из другого прогона.')
    if verify_inputs:
        source=checked(row['source'],ROOT/'input')
        with Image.open(source) as picture,Image.open(gray) as work,Image.open(raw) as image:
            ensure(image.mode=='RGB' and list(image.size)==row['size'] and image.format=='PNG'
                   and np.array_equal(np.asarray(picture.convert('RGB').convert('L')),np.asarray(work)),
                   'Размер или содержание оригинала изменились.')
        if row['policy']:
            record=job/row['controls']/str(i)/'regions.json'
            rec=read(record)
            ensure(digest(record)==row['policy'] and plan['regions']==rec['spec']==
                   digest(record.parent.parent/'setup.json') and rec['input']==meta['guide'] and
                   plan['palette']['rate']==.74,'Изменилась карта управления цветом.')
            checked(rec['regions'],record.parent)
    result=dict(index=i,source=row['source'],scan=entry(gray),raw=entry(raw),
                record=entry(mark),seconds=meta['elapsed'],peak=meta['peak'])
    if 'replay' in meta:
        result['replay']=entry(mark.parent/'replay.json')
    return result


def partition(job,groups,rows):
    """Use a colour controller only when there is measurable VAE support."""
    data={}
    for fields,regions,ids in groups:
        native=child(job,fields)
        masks=child(job,regions)
        stamp=digest(native/'setup.json')
        seal=digest(masks/'setup.json')
        ensure(read(masks/'setup.json')['guide']==stamp,'Перепутаны пары подсказок.')
        for i in ids:
            ensure(i not in data,'Повтор индекса в маршруте.')
            sample=native/str(i)
            rec=read(sample/'guide.json')
            case=masks/str(i)/'regions.json'
            spec=read(case)
            ensure(rec['index']==i==spec['index'] and rec['setup']==stamp and spec['spec']==seal and
                   rec['archive'] is None and spec['input']==digest(sample/'guide.json') and
                   rec['source']['sha256']==rows[i]['scan']['sha256'] and
                   rec['source']['file']=='input/'+rows[i]['scan']['file'],'Неверная связь скана и маски.')
            checked(rec['source'],ROOT/'input')
            for key in ('scan','hint','mask'):
                checked(rec[key],sample)
            with Image.open(checked(spec['regions'],case.parent)) as picture:
                ensure(list(picture.size)==rows[i]['scan']['size'] and picture.mode=='L','Размер маски изменён.')
                active=bk.usable(np.asarray(picture),spec['targets'])
            name='paint-'+fields+('-regulated' if active else '-plain')
            data[i]=dict(index=i,fields=fields,controls=regions,render=name,setup=stamp,
                         source=rec['source'],size=rows[i]['scan']['size'],guide_sha=spec['input'],
                         policy=digest(case) if active else None)
    return data


def routes_match(fields,controls):
    import re
    pair=re.fullmatch(r'((?:inspect-[0-9a-f]{10}-)?(?:clean-[0-9a-f]{10}-)?)(body|jacket)',fields)
    if not pair:
        return False
    return controls==(pair[1] or '')+{'body':'bounded','jacket':'lined'}[pair[2]]


def palette_scope(flow,table,ready):
    """Rebuild the colour evidence from verified RAWs, never from a previous final.

    Called under the volume lock, after the selected pages have succeeded. Candidates
    are other *unique* native sources from this same immutable book and adapter.
    No planning, recovery, rendering or export of unselected pages is allowed here.
    """
    ensure(table.keys()==ready.keys(),'Не все выбранные страницы готовы.')
    flow.palette_witnesses=[]
    flow.palette_skipped=[]
    routes=dict(table)
    evidence=dict(ready)
    if not getattr(flow,'selection_only',False):
        unique=set(bk.variants(flow.rows,range(len(flow.rows))).values())
        ensure(set(ready)<=unique,'В палитру попала копия или чужая страница.')
        for i in sorted(unique-set(ready)):
            if flow.poll():
                raise Pause()
            try:
                path=child(child(flow.job,'routes'),str(i)+'.json')
                if not path.is_file():
                    continue
                row=read(path)
                fields,controls=row['fields'],row['controls']
                ensure(routes_match(fields,controls) and row['index']==i and
                       row['render']=='paint-'+fields+('-regulated' if row['policy'] else '-plain'),
                       'Неверный маршрут.')
                place=child(child(flow.job,row['render']),str(i))
                if not child(place,'accepted.json').is_file():
                    continue
                ensure(partition(flow.job,[(fields,controls,[i])],flow.rows)[i]==row,
                       'Подсказки не соответствуют записи.')
                rec=accepted(flow.job,row,flow.adapter)
                ensure(rec and rec['source']==row['source'],'Неверная связь с RAW.')
                witness=dict(index=i,source=rec['source']['sha256'],raw=rec['raw']['sha256'],
                             receipt=rec['record']['sha256'])
            except (ValueError,OSError,KeyError,TypeError,IndexError,OverflowError,AttributeError) as exc:
                # Optional evidence must not turn a stale third page into a failed
                # render. An error on a requested page still propagates normally.
                flow.palette_skipped.append(i)
                if len(flow.palette_skipped)<=4:
                    print('Исключена из палитры',flow.rows[i]['scan']['name'],'·',str(exc)[:150])
                continue
            routes[i]=row
            evidence[i]=rec
            flow.palette_witnesses.append(witness)
        if flow.palette_witnesses or flow.palette_skipped:
            print('Другие страницы книги · проверено RAW',len(flow.palette_witnesses),
                  '· исключено',len(flow.palette_skipped),flush=True)
    order=sorted(evidence)
    return {i:routes[i] for i in order},{i:evidence[i] for i in order}


class Flow:
    def __init__(self,book,rows):
        self.rows=rows
        self.book=book
        self.profile=digest(ADAPTER/'author.json')
        self.adapter=cloth_contracts.portable(ADAPTER)['adapter']
        self.job=child(ROOT/'Logs',bk.route(rows,self.profile))
        self.job.mkdir(exist_ok=True)
        self.stop=self.job/'STOP'
        self.events=self.job/('events-'+uuid4().hex[:12]+'.log')
        self.controls=False
        self.tracking=()

    def initialize(self,resume):
        immutable(self.job/'book.json',dict(version=bk.VERSION,book=self.book,inputs=self.rows,
                                            author=self.profile,adapter=self.adapter))
        if self.stop.exists():
            ensure(resume,'Книга на паузе. Для продолжения укажите --resume.')
            ensure(not self.stop.is_symlink() and self.stop.is_file() and
                   self.stop.read_bytes()==b'moss-book-pause','Обнаружен внешний STOP. Он оставлен на месте.')
            self.stop.rename(child(self.job,'paused-'+uuid4().hex))
        print('Журнал',self.events,flush=True)

    def pause(self):
        if not self.stop.exists():
            with self.stop.open('xb') as f:
                f.write(b'moss-book-pause')
            print('Завершаю текущую страницу. Готовые файлы сохранятся.',flush=True)

    def poll(self):
        if self.controls and os.name=='nt':
            import msvcrt
            while msvcrt.kbhit():
                key=msvcrt.getwch()
                if key in ('q','Q','й','Й','\x1b'):
                    self.pause()
        return self.stop.exists()

    def run(self,tool,*args,studio=False,optional=False):
        if self.poll():
            raise Pause()
        command=[str(STUDIO if studio else CPU),'-B','-u','-X','utf8',str(ROOT/'tools'/('moss_'+tool+'.py')),
                 *map(str,args)]
        with self.events.open('ab') as log:
            log.write(('\n'+time.strftime('%H:%M:%S')+'  '+tool+'\n').encode())
            log.flush()
            options=dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if os.name=='nt' else {}
            child_job=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                    cwd=ROOT,env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                    HF_HUB_DISABLE_TELEMETRY='1',PYTHONDONTWRITEBYTECODE='1'),**options)
            saw=set()
            last=time.monotonic()
            while child_job.poll() is None:
                try:
                    self.poll()
                    if self.tracking and time.monotonic()-last>12:
                        last=time.monotonic()
                        name,ids=self.tracking
                        marked=[i for i in ids if (self.job/name/str(i)/'accepted.json').is_file()]
                        if set(marked)!=saw:
                            saw=set(marked)
                            print('В текущем наборе',len(saw),'из',len(ids),flush=True)
                        elif len(marked)<len(ids):
                            current=next(i for i in ids if i not in saw)
                            with self.events.open('rb') as recent:
                                recent.seek(max(0,self.events.stat().st_size-1800))
                                import re
                                ticks=re.findall(rb'([0-9]{1,3})%\|',recent.read())
                            value=int(ticks[-1]) if ticks else 0
                            if value<100:
                                print('Страница',self.rows[current]['scan']['name'],'·',str(value)+'%',flush=True)
                    time.sleep(.45)
                except KeyboardInterrupt:
                    self.pause()
            rc=child_job.returncode
        if self.stop.exists():
            raise Pause()
        if optional and rc==75:
            print('Локальное распознавание текста недоступно. Сохраняю проверенную раскраску.')
            return False
        ensure(rc==0,'Этап '+tool+' завершился с кодом '+str(rc)+'. Подробности в '+str(self.events))
        return True

    def index(self):
        """Check model and page digests before treating a previous index as complete."""
        job=self.job
        self.run('book_doctor',PROFILE,studio=True)
        fields=job/'fields'
        people=job/'people'
        rows=[row['scan'] for row in self.rows]
        def complete(place):
            return all((place/f'{n:04d}.json').is_file() for n in range(len(rows)))
        if not complete(fields):
            print('Сопоставляю поверхности по всем сканам книги.',flush=True)
            self.run('cloth_maps',job.name,PROFILE,'fields',self.book,'--portable',studio=True)
        from moss_wardrobe_index import Scans,Owners
        source=Scans(fields)
        proof=read(fields/'plan.json')
        ensure(source.rows==rows and proof['program']==digest(ROOT/'tools/moss_cloth_maps.py') and
               proof['features']==digest(ROOT/'tools/moss_cloth_encode.py') and
               proof['model']==digest(ADAPTER/'material/profile.json'),'Сохранённый индекс другой версии.')
        for i in range(len(rows)):
            mark=read(fields/f'{i:04d}.json')
            ensure(mark['index']==i and mark['plan']==source.signature and
                   mark['map']==digest(fields/f'{i:04d}.npz'),'Изменилась карта материалов.')
        if not complete(people):
            print('Распознаю персонажей. В работе только исходники одной книги.',flush=True)
            self.run('wardrobe_index',job.name,'fields','people','--books',self.book)
        index=Owners(source,people)
        setting=read(people/'setup.json')
        ensure(index.inputs==list(range(len(rows))) and not setting['cache'] and
               setting['script']==digest(ROOT/'tools/moss_wardrobe_index.py'),'Недостоверная группировка лиц.')
        for i in index.inputs:
            mark=read(people/f'{i:04d}.json')
            ensure(mark['index']==i and mark['setup']==index.key and
                   mark['sha256']==digest(people/f'{i:04d}.npz'),'Изменился портрет.')
        return source,index

    def prepare(self,ids):
        job=self.job
        source,people=self.index()
        routes=job/'routes'
        routes.mkdir(exist_ok=True)
        from moss_cover_plan import reference,excluded_pages
        pending=[i for i in ids if not (routes/f'{i}.json').is_file()]
        if pending:
            print('Проверяю гардероб, позы и обложку.',flush=True)
            self.run('cloth_plan',job.name,'fields','people',PROFILE,'guides',*pending,
                     '--portable','--screen','--layered','--standalone')
            require_all(job/'guides'/str(i)/'guide.json' for i in pending)
            book=read(job/'guides/setup.json')
            donor=None
            if len({r['scan']['sha256'] for r in self.rows})>=3:
                blocked=excluded_pages(book)
                if not any(r['scan']['sha256'] in blocked for r in self.rows):
                    donor,_=reference(source,people,self.book,blocked)
            covered=[]
            if donor:
                avoid={donor[k]['sha256'] for k in ('cover','twin')}
                eligible=[i for i in pending if self.rows[i]['scan']['sha256'] not in avoid]
                if eligible:
                    self.run('cover_plan',job.name,'fields','people','guides','cover','bookmask',*eligible)
                    covered=[i for i in eligible if (job/'bookmask'/str(i)/'regions.json').is_file()]
            regular=[i for i in pending if i not in covered]
            groups=[]
            if regular:
                self.run('cloth_constraints',job.name,'fields','people','guides','basicmask',*regular)
            for pages,hints,masks,extent,control in ((regular,'guides','basicmask','body','bounded'),
                                                      (covered,'cover','bookmask','jacket','lined')):
                if not pages:
                    continue
                self.run('torso_plan',job.name,'fields','people',hints,masks,extent,control,*pages)
                groups.append((extent,control,pages))
            from moss_book_paper import points
            checked_groups=points(self,groups)
            if getattr(self,'material_review',False):
                from moss_book_second import guard
                checked_groups=guard(self,checked_groups)
            tables=partition(job,checked_groups,self.rows)
            ensure(set(pending)==set(tables),'Не определён режим части страниц.')
            for i,row in tables.items():
                immutable(routes/f'{i}.json',row)
        return self.read_routes(ids)

    def read_routes(self,ids):
        """Check already prepared inputs without a GPU preflight or any new plans."""
        job=self.job
        routes=job/'routes'
        names=defaultdict(list)
        for i in ids:
            ref=read(routes/f'{i}.json')
            ensure(routes_match(ref['fields'],ref['controls']),
                   'Неизвестный набор подсказок.')
            names[ref['fields'],ref['controls']].append(i)
        data=partition(job,[(f,c,indices) for (f,c),indices in names.items()],self.rows)
        for i,row in data.items():
            ensure(row==read(routes/f'{i}.json'),'Подсказки изменились.')
        return {i:data[i] for i in ids}

    def recover(self,row):
        """Recover only a finished journaled render interrupted between its receipt and rename."""
        i=row['index']
        run=child(self.job,row['render'])
        final=run/str(i)
        if not run.exists() or final.exists():
            return
        candidates=[p for p in run.glob('.partial-'+str(i)+'-*') if (p/'accepted.json').is_file()]
        if not candidates:
            return
        ensure(len(candidates)==1,'Обнаружены две неопубликованные версии.')
        p=child(run,candidates[0].name)
        stamp=read(run/'setup.json')
        rec=read(p/'accepted.json')
        info=read(p/'native.json')
        ensure(rec['index']==i and rec['source']==row['source']['sha256'] and
               digest(run/'setup.json')==rec['setup'] and stamp['guide']==row['setup'] and
               stamp['proof']['sha256']==self.adapter and stamp['strength']==1. and
               rec['guide']==row['guide_sha'] and rec.get('constraint')==row['policy'] and
               digest(p/'native.json')==rec['native'] and digest(p/'raw.png')==rec['raw']==info['sha256']
               and rec['scan']==info['source'] and info['size']==row['size'] and
               info['padded']==list(bk.full_geometry(*row['size'])) and
               (not stamp.get('capture') or rec['latent']['sha256']==digest(p/'final.safetensors')),
               'Не подтверждён прерванный результат. Он сохранён отдельно.')
        ensure(not final.exists() and p.parent==run and final.parent==run,'Неверный путь результата.')
        if 'replay' in rec or (p/'replay.json').exists():
            from mip import cloth_reuse as reuse
            reuse.verify_copy(rec,read(p/'replay.json'),p)
        p.rename(final)
        accepted(self.job,row,self.adapter)

    def done(self,table):
        return {i:record for i,row in table.items() if (record:=accepted(self.job,row,self.adapter))}

    def paint(self,table):
        job=self.job
        print('MOSS · один проход на страницу. Q или Esc — закончить текущую и остановиться.',flush=True)
        for row in table.values():
            self.recover(row)
        ready=self.done(table)
        groups=defaultdict(list)
        for i,row in table.items():
            if i not in ready:
                groups[row['render']].append(i)
            else:
                print('Уже готово',self.rows[i]['scan']['name'],flush=True)
        total=len(table)
        for name,ids in groups.items():
            row=table[ids[0]]
            flags=['--head','decoder','--axes','directions','--rate','.74','--controls',row['controls']] if row['policy'] else []
            print('Обработано',len(ready),'из',total,'· следующий набор',len(ids),flush=True)
            self.tracking=(name,ids)
            try:
                self.run('guided_render',job.name,row['fields'],name,PROFILE,*ids,'--capture',*flags,studio=True)
            finally:
                self.tracking=()
            for i in ids:
                ready[i]=accepted(job,table[i],self.adapter)
                ensure(ready[i],'Нет подтверждения результата.')
                print('Готово',self.rows[i]['scan']['name'],round(ready[i]['seconds']),'с',flush=True)
        return ready
