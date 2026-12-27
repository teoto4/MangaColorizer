"""Local optional chapter interview, accessible only through a per-session loopback URL."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import secrets
import io
import hashlib
import re
import threading
import time
import json
import sqlite3
import webbrowser
import traceback
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import parse_qs,urlsplit
from PIL import Image
import paint
import batch
import storyboard
import direction
import guide_selection

ROOT=Path(__file__).resolve().parents[1]
def write(path,value):
    temp=path.with_name(path.name+'.'+secrets.token_hex(4)+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
    temp.replace(path)

def signature(files):
    return hashlib.sha256(json.dumps([(p.name,storyboard.digest(p)) for p in files]).encode()).hexdigest()

class Session:
    def __init__(self,src,dest,cache):
        self.src=src.resolve()
        self.dest=dest.resolve()
        self.cache=cache
        settings=self.src.parent/'Config/settings.json'
        cfg=json.loads(settings.read_text('utf-8-sig')) if settings.is_file() else {}
        self.personal=cfg.get('personal_guidance',True) is True
        self.lock=threading.Lock()
        self.groups={}
        for path in batch.inputs(self.src,True,webp=True):
            self.groups.setdefault(str(path.parent.relative_to(self.src)),[]).append(path.name)
        self.files=[]
        self.singles=[]
        self.form_source=''
        self.current=0
        self.status=dict(phase='pick')
        self.color_options={}
        self.book_requested=False
        self.records=[]
        self.gallery=None
        self.studio=None
        self.atelier=None
        self.cast_files={}
        self.preset=None
        last=cache/'last.json'
        if self.personal and last.is_file():
            try:
                entry=json.loads(last.read_text('utf8'))
                if entry['group'] in self.groups and set(entry['names'])<=set(self.groups[entry['group']]):
                    self.preset=entry
            except (ValueError,KeyError,OSError):pass

    def choose(self,group,names,mode='chapter'):
        if group not in self.groups or not isinstance(names,list):raise ValueError('Выберите папку')
        src=(self.src/group).resolve()
        unique=set(names)
        files=[src/n for n in self.groups[group] if n in unique]
        if len(files)!=len(names) or not files:raise ValueError('Отметьте нужные страницы')
        if not src.is_relative_to(self.src) or any(p.resolve().parent!=src for p in files):
            raise ValueError('Папка была изменена')
        self.files=files
        self.selection=dict(group=group,names=[f.name for f in files])
        self.folder=src
        self.result=self.dest/group
        self.current=0
        self.singles=[]
        # A named chapter folder or one continuous numbered sequence.
        # The reader can always override this guess before scanning.
        if mode=='auto':
            mode=suggest_mode(group,[p.name for p in files])
        if mode not in ('chapter','single'):raise ValueError('Укажите режим')
        self.selection['mode']=mode
        if mode=='single' and len(files)>1:
            for f in files:
                import copy
                child=copy.copy(self)
                child.choose(group,[f.name],mode='single')
                self.singles.append(child)

    def cast_index(self,recheck=False):
        from datetime import datetime
        from mip import cast_index
        from mip.runtime import digest
        stamp=datetime.now().strftime('%Y%m%d-%H%M%S-')+secrets.token_hex(4)
        folder=self.dest/'Cast'/stamp
        def progress(i,total,title):
            self.status.update(message=f'Портреты по оригиналам · {i} из {total} · {title}')
        index=cast_index.build(ROOT,self.files,folder,progress=progress,recheck=recheck)
        links={stamp+'/index.html':(folder/'index.html',digest(folder/'index.html'),'text/html; charset=utf-8')}
        for row in index['portraits']:
            links[stamp+'/'+row['crop']] = (folder/row['crop'],row['thumbnail'],'image/png')
        with self.lock:
            self.cast_files.update(links)
            self.status=dict(phase='done',cast=stamp,
                message=f"Портретов {len(index['portraits'])}, групп сходства {len(index['groups'])}. "
                        f"Исходники и цвета не изменились. Копия отчёта сохранена в {folder}.")

    def cast_file(self,stamp):
        item=self.cast_files.get(stamp)
        if item is None:return
        path,expected,mime=item
        if not path.resolve().is_relative_to((self.dest/'Cast').resolve()) or not path.is_file():
            raise ValueError('Недоступная вырезка портрета.')
        content=path.read_bytes()
        if hashlib.sha256(content).hexdigest()!=expected:
            raise ValueError('Обновите отчёт по изменившейся вырезке.')
        return content,mime

    def saved_selection(self):
        """Only inherit from a matching complete chapter in the same folder."""
        if not self.personal:return None
        selected=self.cache/signature(self.files)
        exact=guide_selection.load(selected)
        if exact and (exact[1].get('saved_selection') or guide_selection.has_answers(exact[1])):
            return *exact,selected,'Сохранённая анкета выбранных страниц.'
        group=self.selection['group']
        names=self.groups[group]
        if self.selection['mode']=='chapter' and len(names)>len(self.files):
            full=self.cache/signature([self.folder/name for name in names])
            parent=guide_selection.load(full)
            if parent and (parent[1].get('saved_selection') or guide_selection.has_answers(parent[1])):
                data,form=guide_selection.select(*parent,self.selection['names'])
                return data,form,selected,'Ответы загружены из анкеты полной главы.'
        if exact:
            return *exact,selected,'Сохранённая анкета выбранных страниц.'
        return None

    def automatic(self,blank=False):
        if not self.personal:
            return self.process(None,use_studio=False)
        plan=None
        if not blank and not self.singles and self.selection['mode']=='chapter':
            config=json.loads((ROOT/'Config/settings.json').read_text('utf-8-sig'))
            if config['mode']=='chapter':
                saved=self.saved_selection()
                if saved and (saved[1].get('saved_selection') or guide_selection.has_answers(saved[1])):
                    data,form,_,_=saved
                    plan=direction.compile_plan(data,form)
        if blank:self.process(plan,use_studio=False)
        else:self.process(plan)

    def active(self):
        return self.singles[self.current] if self.singles else self
    def prepare(self,force=False):
        if not self.personal:raise ValueError('Анкеты отключены в автоматическом режиме.')
        if self.singles:
            for i,child in enumerate(self.singles):
                self.status.update(message=f'Отдельная анкета {i+1} из {len(self.singles)} · {child.files[0].name}')
                child.status=dict(phase='scan')
                child.prepare(force)
            self.status=dict(phase='ready')
            return
        self.form_source=''
        if not force:
            saved=self.saved_selection()
            if saved:
                self.data,self.answers,self.store,self.form_source=saved
                self.status=dict(phase='ready',message=self.form_source)
                return
        self.store=self.cache/signature(self.files)
        self.store.mkdir(exist_ok=True,parents=True)
        index=self.store/'scan.json'
        cached=index.exists() and not force
        # Older answers refer to the legacy scan array. A cancelled rescan
        # must leave that pair readable.
        keep_legacy=(self.store/'answers.json').exists()
        if cached:
            data=json.loads(index.read_text('utf8'))
        else:
            data=storyboard.scan(self.files,self.store/str(time.time_ns()),paint.read,paint.layout,
                                 lambda text:self.status.update(message=text))
            if not keep_legacy:write(index,data)
        if len(data['pages'])>1 and not data.get('roster_version') and data['faces']:
            import cast_review
            try:
                cast_review.enrich(data,lambda k:paint.read(self.files[k]),
                                   lambda text:self.status.update(message=text))
                if not keep_legacy:write(index,data)
            except Exception as exc:
                print('Дополнительная сверка лиц недоступна',exc,flush=True)
        self.data=data
        self.answers=storyboard.defaults(data)
        self.status=dict(phase='ready',message='Можно начать с пустыми полями')
    def save(self,form):
        if not self.personal:raise ValueError('Сохранение подсказок отключено.')
        if self.singles:
            self.active().save(form)
            write(self.cache/'last.json',self.selection)
            return [direction.compile_plan(item.data,item.answers) for item in self.singles]
        plan=direction.compile_plan(self.data,form)
        if self.store.name!=signature(self.files):raise ValueError('Состав главы изменился. Повторите анализ.')
        self.store.mkdir(exist_ok=True,parents=True)
        form={**form,'saved_selection':True}
        # The answers use positional indices. Publish them together with the
        # exact scan so reopening after a rescan cannot relink old answers.
        snapshot=dict(scan=self.data,answers=form)
        write(self.store/f'selection-{time.time_ns()}.json',snapshot)
        write(self.store/'selection.json',snapshot)
        write(self.cache/'last.json',self.selection)
        self.answers=form
        return plan
    def progress(self,*,record=None,**changes):
        self.status.update(**changes)
        if record is not None and self.book_requested:
            self.records.append(Path(record))
        if record is None or self.gallery is None:
            return
        # A missing optional preview must not turn a saved rendering into a failure.
        try:
            with self.lock:
                self.gallery.add_run(record)
                self.status['proofs']=len(self.gallery.pages)
        except Exception as exc:
            print('Обработанная страница недоступна для сравнения.',exc,flush=True)

    def request_book(self,requested,engine,config):
        self.book_requested=False
        if not requested:return
        if (self.personal or engine!='moss_plus' or config['mode']!='chapter'
                or config['format']!='PNG' or self.selection['mode']!='chapter' or len(self.files)<4):
            raise ValueError('Для сверки выберите одну главу из четырёх или более страниц, чистый MOSS+ и PNG.')
        self.book_requested=True

    def review_book(self):
        from mip import book_review
        from mip.runtime import local_gpu_job
        if len(self.records)!=len(self.files):
            return 'Пропущена сверка палитры, глава неполная. '
        def progress(i,n,title):
            self.status.update(message=f'{title} · {i} из {n}')
        log=self.records[0].parent
        try:
            with local_gpu_job(ROOT),batch.Stop(log) as stop:
                folder,report=book_review.publish(ROOT,log,paths=self.files,expected=self.records,
                                                 progress=progress,stop=stop)
        except InterruptedError:
            return 'Сверка палитры остановлена. '
        except Exception as exc:
            traceback.print_exc()
            return f'Сверка палитры пропущена · {str(exc)[:155]}. '
        if folder is None:
            return 'Сверка по главе завершена. Для смены цвета недостаточно оснований. '
        note=''
        try:
            with self.lock:
                self.gallery.add_book(folder,report)
        except Exception:
            traceback.print_exc()
            note='В окне сравнения доступна только первоначальная раскраска. '
        return f"Уточнены оттенки волос на {report['changed']} стр. Вариант главы в {folder}. {note}"

    def process(self,plan,first=0,*,use_studio=True):
        from mip.color_compare import Gallery
        self.gallery=Gallery(ROOT)
        self.records=[]
        config=json.loads((ROOT/'Config/settings.json').read_text('utf-8-sig'))
        if not self.personal:
            plan=None
            use_studio=False
        if plan and config['mode']!='chapter':raise ValueError('Для подсказок нужен режим chapter в Config/settings.json')
        if type(first)!=int or not 0<=first<len(self.files):raise ValueError('Выберите начальную страницу')
        pages=self.files[first:]
        if self.color_options.get('color_engine')=='moss_direct':
            self.result=self.dest/self.selection['group']/'MOSS Direct'
        if (use_studio and not self.singles and self.selection['mode']=='chapter'
                and config['mode']=='chapter' and config.get('character_studio',True)
                and (ROOT/'Logs/platform/knowledge.sqlite3').is_file()):
            from mip.studio_cards import Studio
            try:plan=Studio(ROOT,self.src).enrich(self.folder,pages,plan)
            except (OSError,ValueError,sqlite3.Error) as exc:
                print('Карточки Studio недоступны. Использую прежние подсказки.',exc,flush=True)
        if self.singles:
            result=0
            completed=0
            for i,f in enumerate(pages,first):
                entry=plan[i] if plan else {}
                if f.name in entry:entry[f.name]['independent']=True
                self.status.update(message=f'Отдельная страница {i+1} · {f.name}',done=0)
                result|=paint.run(self.folder,self.result,pages=[f],guide=entry,progress=self.progress,
                                  independent=True,**self.color_options)
                completed+=self.status.get('done',0)
                if self.status.get('stopped'):break
            self.status['done']=completed
        else:
            result=paint.run(self.folder,self.result,pages=pages,guide=plan or {},progress=self.progress,
                             independent=self.selection['mode']=='single',**self.color_options)
        done=self.status.get('done',0)
        # Already-coloured pages may be ready before their chapter neighbours.
        if not self.singles:
            order={p.resolve():i for i,p in enumerate(pages)}
            with self.lock:
                self.gallery.pages.sort(key=lambda row:order.get(
                    self.gallery.assets[row['variants']['scan']][1],len(order)))
                self.records.sort(key=lambda path:int(path.name))
        msg='Есть ошибки, проверьте Logs. ' if result else ''
        if self.status.get('stopped'):
            msg+='Остановка по запросу. '
            if not result and done<len(pages):
                msg+=f'Продолжить можно со страницы {pages[done].name}. '
        if (self.book_requested and not result and not first and not self.status.get('stopped')
                and done==len(self.files)):
            msg+=self.review_book()
        changes=sum(bool(v.get('warning')) for v in self.gallery.pages)
        if changes:
            msg+=f'Резервный режим на {changes} стр. '
        self.status=dict(phase='done',proofs=len(self.gallery.pages),
                         message=f'{msg}Сохранено {done} из {len(pages)} · {self.result}')
    def picture(self,k,face):
        if face:
            row=self.data['faces'][k]
            image=Image.fromarray(paint.read(self.files[row['page']])).crop(row['view'])
            image.thumbnail((210,210))
        else:
            image=Image.fromarray(paint.read(self.files[k]))
            image.thumbnail((750,1024))
        stream=io.BytesIO()
        image.save(stream,format='JPEG',quality=90)
        return stream.getvalue()
    def start(self,phase,fn,*args):
        self.status=dict(phase=phase,message='Подготовка…')
        def work():
            try:
                if phase=='scan':
                    from mip.runtime import local_gpu_job
                    with local_gpu_job(ROOT):fn(*args)
                else:fn(*args)
            except Exception as exc:
                traceback.print_exc()
                self.status=dict(phase='error',message=str(exc)[:280])
        threading.Thread(target=work,daemon=False).start()

def suggest_mode(group,names):
    if len(names)<2:return 'chapter'
    if re.fullmatch(r'(full[ _-]?manga(?:[ _-]+original)?|chapter|глава|манга)([ _-]*\d+)?',Path(group).name,re.I):
        return 'chapter'
    keys=[re.fullmatch(r'(.*?)(\d+)([^\d]*)',Path(n).stem.casefold()) for n in names]
    if not all(keys) or len({(m[1],m[3]) for m in keys})!=1:return 'single'
    numbers=sorted(int(m[2]) for m in keys)
    return 'chapter' if all(b==a+1 for a,b in zip(numbers,numbers[1:])) else 'single'

def serve(session,launch=True,start_page=''):
    token='/'+secrets.token_urlsafe(24)+'/'
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,value,status=200,kind='application/json'):
            raw=json.dumps(value,ensure_ascii=False).encode() if kind=='application/json' else value
            self.send_response(status)
            self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(raw)))
            self.send_header('Cache-Control','no-store')
            self.send_header('Referrer-Policy','no-referrer')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(raw)
        def dispatch(self,post):
            uri=urlsplit(self.path)
            path=uri.path
            if self.headers.get('Host')!=host or not path.startswith(token):return self.reply({},404)
            key=path[len(token):]
            if post:
                if self.headers.get('Origin')!='http://'+host or self.headers.get('X-Guide')!='1':
                    # Flush the refusal before closing. On Windows closing a socket
                    # with a small unread POST body can reset it before the client
                    # receives the 403. Never parse or dispatch the rejected body.
                    self.reply({},403)
                    self.close_connection=True
                    try:
                        size=int(self.headers.get('Content-Length','0'))
                        if 0<size<=65536:
                            self.connection.settimeout(.1)
                            self.rfile.read(size)
                    except (ValueError,OSError):
                        pass
                    return
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<4_000_000:return self.reply({},400)
                body=json.loads(self.rfile.read(length))
            with session.lock:
                phase=session.status['phase']
                if key=='atelier' and not post:
                    return self.reply((ROOT/'engine/atelier.html').read_bytes(),kind='text/html; charset=utf-8')
                if key.startswith('atelier/'):
                    data=body if post else {k:v[0] for k,v in parse_qs(uri.query).items()}
                    return self.atelier_route(key.split('/',1)[1],data,post,phase)
                if (post and session.atelier and session.atelier.busy and
                        key in ('close','automatic','scan','cast','paint','studio/generate','studio/train')):
                    return self.reply(dict(error='Дождитесь завершения задания в Ателье.'),409)
                if key=='studio' and not post:
                    return self.reply((ROOT/'engine/studio.html').read_bytes(),kind='text/html; charset=utf-8')
                if key.startswith('studio/'):
                    data=body if post else {k:v[0] for k,v in parse_qs(uri.query).items()}
                    return self.studio_route(key.split('/',1)[1],data,post,phase)
                if not post:
                    if not key:return self.reply((ROOT/'engine/guide.html').read_bytes(),kind='text/html; charset=utf-8')
                    if key.startswith('portraits/'):
                        item=session.cast_file(key.split('/',1)[1])
                        if not item:return self.reply({},404)
                        return self.reply(item[0],kind=item[1])
                    gallery=session.gallery
                    if gallery and phase in ('paint','done','error'):
                        if key=='compare':
                            return self.reply(gallery.render(),kind='text/html; charset=utf-8')
                        if key.startswith('proof-image/'):
                            data,mime=gallery.read(key.split('/',1)[1])
                            return self.reply(data,kind=mime)
                    if key=='status':return self.reply(session.status)
                    if key=='pick':
                        cfg=json.loads((ROOT/'Config/settings.json').read_text('utf-8-sig'))
                        from mip import visible_traits,portrait_judge
                        try:
                            cast_ready=visible_traits.available(ROOT)
                        except (OSError,ValueError,TypeError,KeyError):
                            cast_ready=False
                        from mip import iris_projection as eye
                        try:
                            rev=eye.active(ROOT)
                            eyes_ready=bool(rev and eye.version_path(ROOT,rev).is_file())
                        except (OSError,ValueError,TypeError,KeyError):
                            eyes_ready=False
                        lettering_ready=False
                        if not session.personal:
                            try:
                                from mip import press_bubbles
                                lettering_ready=press_bubbles.available(ROOT)
                            except (OSError,ValueError,ImportError,MemoryError):
                                pass
                        return self.reply(dict(groups=session.groups,preset=session.preset,personal=session.personal,cast_ready=cast_ready,eyes_ready=eyes_ready,
                            lettering_ready=lettering_ready,
                            judge_ready=cast_ready and portrait_judge.available(ROOT),
                            color_engine=cfg.get('color_engine','legacy'),color_generator=cfg.get('color_generator','flux')))
                    if key=='data' and phase=='ready':
                        active=session.active()
                        return self.reply(dict(pages=active.data['pages'],faces=active.data['faces'],form_source=active.form_source,
                                               form=active.answers,swatches=list(direction.SWATCHES),
                                               current=session.current,individual=[f.name for f in session.files] if session.singles else []))
                    if phase=='ready' and key.count('/')==1:
                        op,i=key.split('/')
                        if op in ('face','page') and i.isdecimal():
                            return self.reply(session.active().picture(int(i),op=='face'),kind='image/jpeg')
                elif key=='cast' and phase in ('pick','done','error'):
                    if session.studio and session.studio.status['phase']=='generating':
                        raise ValueError('Дождитесь генерации вариантов в Character Studio.')
                    from mip import cast_index
                    session.choose(body['group'],body['names'],body.get('mode','auto'))
                    if session.selection['mode']=='single' and len(session.files)>1:
                        raise ValueError('Для общего указателя выберите одну главу.')
                    cast_index.validate_files(ROOT,session.files)
                    session.start('scan',session.cast_index,body.get('recheck') is True)
                    return self.reply({})
                elif key in ('scan','automatic') and phase in ('pick','ready','done','error'):
                    if key=='scan' and not session.personal:
                        raise ValueError('Анкеты отключены в автоматическом режиме.')
                    if session.studio and session.studio.status['phase']=='generating':
                        raise ValueError('Дождитесь генерации вариантов в Character Studio.')
                    from mip.color_engine import options
                    cfg=json.loads((ROOT/'Config/settings.json').read_text('utf-8-sig'))
                    engine,generator=options(cfg,body.get('color_engine'),body.get('color_generator'))
                    session.choose(body['group'],body['names'],body.get('mode','auto'))
                    session.request_book(body.get('book_palette') is True,engine,cfg)
                    session.color_options=dict(color_engine=engine,color_generator=generator)
                    if (type(body.get('light_proof',False)) is not bool or
                        (body.get('light_proof') is True and body.get('material_proof') is not True)):
                        raise ValueError('Для светотени 1.9 требуется проверка материалов 1.8.')
                    if (type(body.get('material_proof',False)) is not bool or
                        (body.get('material_proof') is True and body.get('spatial_proof') is not True)):
                        raise ValueError('Модуль костюмов 1.8 требует проверки деталей 1.7.')
                    if (type(body.get('spatial_proof',False)) is not bool or
                        (body.get('spatial_proof') is True and body.get('color_proof') is not True)):
                        raise ValueError('Для MOSS+ 1.7 нужны расширенные проверки цвета.')
                    if (type(body.get('color_proof',False)) is not bool or
                        (body.get('color_proof') is True and body.get('print_finish') is not True)):
                        raise ValueError('Для MOSS+ 1.6 сначала включите проверку света.')
                    if (type(body.get('print_finish',False)) is not bool or
                        (body.get('print_finish') is True and body.get('skin_consensus') is not True)):
                        raise ValueError('Для света и деталей нужны проверки кожи.')
                    if body.get('skin_consensus') is True and body.get('moss_checks') is not True:
                        raise ValueError('Для сверки кожи нужны расширенные проверки.')
                    if body.get('moss_checks') is True:
                        if session.personal or engine!='moss_plus' or cfg['format']!='PNG':
                            raise ValueError('Для расширенной проверки выберите чистый MOSS+ и PNG.')
                        session.color_options['moss_checks']=True
                        if body.get('skin_consensus') is True:
                            session.color_options['skin_consensus']=True
                        if body.get('print_finish') is True:
                            session.color_options['print_finish']=True
                        if body.get('color_proof') is True:
                            session.color_options['color_proof']=True
                        if body.get('spatial_proof') is True:
                            session.color_options['spatial_proof']=True
                        if body.get('material_proof') is True:
                            session.color_options['material_proof']=True
                        if body.get('light_proof') is True:
                            session.color_options['light_proof']=True
                    if key=='automatic':
                        session.start('paint',session.automatic,bool(body.get('force')))
                        return self.reply({})
                    session.start('scan',session.prepare,bool(body.get('force')))
                    return self.reply({})
                elif key=='switch' and phase=='ready':
                    k=body.pop('target')
                    if type(k)!=int or not 0<=k<len(session.singles):raise ValueError('Неверная страница')
                    session.save(body)
                    session.current=k
                    return self.reply({})
                elif phase=='ready' and key in ('save','paint'):
                    if key=='paint' and session.studio and session.studio.status['phase']=='generating':
                        raise ValueError('Дождитесь генерации вариантов в Character Studio.')
                    first=body.pop('startAt',0)
                    plan=session.save(body)
                    if key=='paint':session.start('paint',session.process,plan,first)
                    return self.reply({})
                elif key=='close' and phase not in ('scan','paint'):
                    if session.studio and session.studio.status['phase']=='generating':
                        raise ValueError('Дождитесь генерации вариантов в Character Studio.')
                    self.reply({})
                    threading.Thread(target=self.server.shutdown,daemon=True).start()
                    return
            return self.reply(dict(error='Эта команда сейчас недоступна'),409)

        def atelier_route(self,key,data,post,phase):
            from mip import atelier,atelier_store,atelier_plan
            if session.atelier is None:
                session.atelier=atelier.Controller(ROOT,session.groups)
            ctl=session.atelier
            if not post:
                if key=='index':
                    from mip import portrait_judge
                    return self.reply(dict(**atelier_plan.choices(),runs=atelier_store.archive(ROOT),
                                           status=ctl.status,director=portrait_judge.available(ROOT)))
                if key=='status':
                    return self.reply(ctl.status)
                if key=='cards':
                    return self.reply(atelier_store.studio_list(ROOT,session.groups))
                if key in ('originals','portrait'):
                    from mip import atelier_originals
                    if key=='originals' or data['id'] not in ctl.originals:
                        ctl.originals=atelier_originals.catalogue(ROOT,session.groups)
                    if key=='originals':
                        return self.reply(atelier_originals.menu(ctl.originals))
                    return self.reply(atelier_originals.preview(ROOT,session.groups,data['id'],ctl.originals),
                                      kind='image/jpeg')
                if key=='learned':
                    from mip import atelier_learned
                    return self.reply(atelier_learned.catalogue(ROOT))
                if key in ('tints','tinted'):
                    from mip import atelier_color
                    token=data['id']
                    book=ctl.originals if token in ctl.originals else None
                    if key=='tints':
                        return self.reply(atelier_color.menu(ROOT,session.groups,token,book=book))
                    return self.reply(atelier_color.preview(ROOT,session.groups,token,data['tint'],book=book),
                                      kind='image/jpeg')
                if key=='profiles':
                    from mip import atelier_profiles
                    return self.reply(atelier_profiles.menu(ROOT,session.groups,data['id']))
                if key=='asset':
                    preview=data.get('small')=='1'
                    return self.reply(atelier_store.image(ROOT,data['id'],preview),
                                      kind='image/jpeg' if preview else 'image/png')
            elif key=='stop':
                if not isinstance(data,dict) or data.get('run',ctl.status.get('run'))!=ctl.status.get('run'):
                    return self.reply(dict(error='Текущее задание изменилось.'),409)
                ctl.stop()
                return self.reply({})
            elif key=='pose' and phase not in ('scan','paint') and not ctl.busy:
                from mip import atelier_pose
                if session.studio and session.studio.status['phase']=='generating':
                    raise ValueError('Дождитесь генерации в Character Studio.')
                picture,meta=atelier_store.source(ROOT,session.groups,data['id'])
                if meta.get('cast') in atelier_plan.DUOS:
                    raise ValueError('Для схемы выберите кадр с одной фигурой.')
                return self.reply(atelier_pose.transfer(picture))
            elif key in ('generate','direct') and phase not in ('scan','paint') and not ctl.busy:
                if session.studio and session.studio.status['phase']=='generating':
                    raise ValueError('Дождитесь генерации в Character Studio.')
                return self.reply(ctl.direct(data) if key=='direct' else ctl.start(data))
            return self.reply(dict(error='Команда недоступна во время обработки.'),409)
        def studio_route(self,key,data,post,phase):
            if session.studio is None:
                from mip.studio_service import Controller
                session.studio=Controller(ROOT,session)
            ctl=session.studio
            if not post:
                if key=='groups':return self.reply(dict(groups=list(session.groups),active=session.selection['group'] if session.files else None))
                group=data['group']
                if key=='cards':return self.reply(ctl.collection(group))
                if key=='ref':
                    return self.reply(ctl.inspect_ref(group,data['id'],data['ref'],data['part']),kind='image/jpeg')
                if key=='asset':
                    return self.reply(ctl.asset(group,data['id'],data['candidate']),kind='image/png')
            elif ctl.status['phase']!='generating' and phase not in ('scan','paint'):
                group=data['group']
                if key=='import':
                    return self.reply(ctl.import_saved(group,bool(data.get('active')) and phase=='ready'))
                if key=='update':
                    _,work=ctl.work(group)
                    ctl.repo.mutate(work,data['revision'],data)
                    return self.reply({})
                if key in ('generate','train'):
                    ctl.status=dict(phase='generating',message='Проверяю референсы…',group=group)
                    def work():
                        try:
                            if key=='train':
                                from mip import studio_library
                                studio_library.train(ctl, group, data)
                            else:
                                ctl.generate(group,data)
                        except Exception as exc:
                            traceback.print_exc()
                            ctl.status=dict(phase='error',message=str(exc)[:280])
                    threading.Thread(target=work,daemon=False).start()
                    return self.reply({})
            return self.reply(dict(error='Команда недоступна во время обработки.'),409)
        def handle_request(self,post):
            try:self.dispatch(post)
            except (BrokenPipeError,ConnectionError):pass
            except Exception as exc:self.reply(dict(error=str(exc)[:200]),400)
        def do_GET(self):self.handle_request(False)
        def do_POST(self):self.handle_request(True)

    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        host='127.0.0.1:'+str(server.server_port)
        url='http://'+host+token+start_page
        print(url,flush=True)
        if launch:webbrowser.open(url)
        try:server.serve_forever()
        except KeyboardInterrupt:pass

if __name__=='__main__':
    serve(Session(ROOT/'input',ROOT/'Result',ROOT/'Logs/guides'),'--no-browser' not in sys.argv,
          'atelier' if '--atelier' in sys.argv else 'studio' if '--studio' in sys.argv else
          '#moss_direct' if '--moss-direct' in sys.argv else '#moss_review' if '--moss-review' in sys.argv else
          '#moss_next' if '--moss-next' in sys.argv else '#moss_plus' if '--moss-plus' in sys.argv else '#moss' if '--moss' in sys.argv else '')
