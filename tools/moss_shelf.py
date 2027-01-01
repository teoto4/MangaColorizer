"""One local book, two reading editions, optional legacy exports and Fix 3.0."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import io
import json
import mimetypes
import os
import secrets
import sys
import threading
import traceback
import webbrowser
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from PIL import Image
import moss_editions as editions
import book_pairs as pairs
import book_confirmation as confirmation
from mip import cloth_book as bk
from mip.cloth_book import child,ensure
from mip.runtime import digest,local,fingerprint
from moss_author_set import read

MODES = editions.EDITIONS
PAIRED = {'pair':'Original','remake':'Remake'}
CHECKED = {'checked':'Original','checked-remake':'Remake'}
EXTRA = {'restored','mask','alt-pair','alt-remake','alt-restored','alt-mask'}
TEMPLATE = Path(__file__).with_name('moss_shelf.html')


def add_checked(base,rows,versions):
    """Expose only the last complete check and only for its own verified pairs."""
    import book_quality
    try:
        pointer=json.loads(child(child(base,'Quality'),'latest.json').read_bytes())
        if pointer.get('version')!='review-link/1':
            return
        dest=child(child(base,'Quality'),pointer['run'])
        manifest=json.loads(child(dest,'run.json').read_bytes())
        if (manifest['book']!=base.name or manifest['run']!=pointer['run'] or
                fingerprint({k:v for k,v in manifest.items() if k!='run'})[:20]!=manifest['run'] or
                len(pointer['pages'])!=manifest['total'] or len(manifest['sources'])!=manifest['total']):
            return
        pending={}
        for i,stamp in zip(pointer['pages'],manifest['sources']):
            if type(i) is not int or not 0<=i<len(rows) or 'pair' not in versions[i]:
                return
            scan=rows[i]['scan']
            item=pairs.read_page(base,scan['name'],scan,verify=False)
            if fingerprint(item)!=stamp or not book_quality.load_page(dest,item):
                return
            pending[i]={k:child(child(dest,v),item['name']+'.png') for k,v in CHECKED.items()}
        for i,paths in pending.items():
            versions[i].update(paths)
    except (ValueError,TypeError,KeyError,OSError,AttributeError):
        return


def page_views(base,item,paths,details,alternate=False):
    stem=item['name']
    prefix='alt-' if alternate else ''
    for key in EXTRA:
        if key.startswith('alt-')==alternate:
            paths.pop(key,None)
    paths.update({prefix+k:child(child(base,v),stem+'.png') for k,v in PAIRED.items()})
    record=item['context'].get('restoration')
    if not alternate:
        details['repaint']=pairs.can_repaint(item)
    if record:
        paths[prefix+'restored']=pairs.restored_path(base,stem)
        paths[prefix+'mask']=pairs.restored_path(base,stem,True)
    details[prefix+'restore']=dict(mode=record['plan']['mode'],pixels=record['pixels'],
                                   check_strips=record.get('check_strips',[]),
                                   changed=record['changed']) if record else None


def existing(book,rows,*,edition=None,details=None):
    """Report available files for this edition only. The worker rechecks the full chain."""
    adapter=editions.app.ADAPTER/'author.json'
    profile = digest(adapter) if adapter.is_file() else '0'*64
    job = child(ROOT/'Logs',bk.route(rows,profile))
    refs = bk.variants(rows,range(len(rows)))
    cached = set()
    for i in set(refs.values()):
        try:
            route = read(job/'routes'/f'{i}.json')
            if not editions.app.routes_match(route['fields'],route['controls']):
                continue
            folder = child(job,route['render'])/str(i)
            mark = read(folder/'accepted.json')
            if (i==mark['index']==route['index'] and mark['source']==rows[i]['scan']['sha256']
                    and mark['raw']==digest(folder/'raw.png') and mark['native']==digest(folder/'native.json')):
                cached.add(i)
        except (KeyError,ValueError,TypeError,OSError):
            continue
    versions = [{} for _ in rows]
    base = pairs.current_folder(book) if edition is None else pairs.edition_folder(book,edition)
    if base.is_dir():
        for i,row in enumerate(rows):
            try:
                stem = row['scan']['name']
                item=pairs.read_page(base,stem,row['scan'])
                info=details[i] if details is not None else {}
                page_views(base,item,versions[i],info)
                latest=pairs.latest_version(base,row['scan'])
                if latest:
                    page_views(*latest,versions[i],info,True)
            except (TypeError,KeyError,ValueError,OSError):
                continue
        if (base/'Quality/latest.json').is_file():
            add_checked(base,rows,versions)
    if (job/'editions').is_dir():
        for path in sorted((job/'editions').glob('*.json'),key=lambda f:f.stat().st_mtime_ns):
            try:
                meta = read(path)
                i = meta['index']
                mode = meta['mode']
                scan = rows[i]['scan']
                if (meta['version']!=editions.VERSION or fingerprint(meta)!=path.stem or
                    meta['book']!=book or meta['source']['sha256']!=scan['sha256']):
                    continue
                p = local(child(ROOT/'Result',book),ROOT/meta['file']['file'])
                prefix = editions.output_dir(book,mode)
                version = child(child(prefix.parent,'Versions'),MODES[mode])
                if (p.name==scan['name']+'.png' and (p.parent==prefix or p.parent.parent==version)
                        and digest(p)==meta['file']['sha256']):
                    versions[i][mode] = p
            except (TypeError,KeyError,IndexError,OSError,ValueError):
                continue
    return {i for i,j in refs.items() if j in cached},versions


def has_quality_report(base):
    marker = b'<!doctype html><!-- reading-audit/1 -->'
    try:
        with child(base,'Quality.html').open('rb') as stream:
            return stream.read(len(marker))==marker
    except (OSError,ValueError):
        return False


class Session:
    def __init__(self):
        self.lock = threading.RLock()
        self.stop = threading.Event()
        (ROOT/'input').mkdir(exist_ok=True)
        self.groups = bk.books(ROOT/'input')
        self.rows = []
        self.ready = set()
        self.paths = []
        self.details = []
        self.book = None
        self.edition = ''
        self.withheld = {}
        self.saved_restore = None
        self.key = ''
        self.task = dict(phase='idle')
        self.worker = None
        self.changing = False
        self.editors = {}

    def snapshot(self):
        import ai_color
        with self.lock:
            report=bool(self.book and has_quality_report(pairs.edition_folder(self.book,self.edition)))
            return dict(groups=self.groups,book=self.book,key=self.key,task=dict(self.task),edition=self.edition,
                        has_audit=report,confirmed=self.saved_restore is not None,
                        restore_mode=self.saved_restore or confirmation.DEFAULT_RESTORE,
                        pages=[dict(name=Path(item['scan']['file']).name,size=item['scan']['size'],
                                    attention=self.withheld.get(i,{}).get('reason',''),
                                    kind=item['mode'],supported=ai_color.supported(item),
                                    ready=i in self.ready,views=list(self.paths[i]),
                                    **(self.details[i] if i<len(self.details) else {}))
                               for i,item in enumerate(self.rows)])

    def choose(self,book=None):
        with self.lock:
            ensure(self.task['phase']!='running' and not self.changing,'Сначала завершите текущую операцию.')
            self.groups = bk.books(ROOT/'input')
            if book is None:
                if not self.groups:
                    self.book,self.key,self.rows,self.ready,self.paths = None,'',[],set(),[]
                    self.saved_restore = None
                    self.task = dict(phase='idle')
                    return self.snapshot()
                book = self.book if self.book in self.groups else self.groups[0]
            ensure(book in self.groups,'Папка отсутствует в Input.')
            self.changing = True
        try:
            rows = bk.inventory(ROOT/'input',book)
            # Keep previews, Fix and any running job on the edition this tab opened.
            edition = pairs.current_edition(book)
            withheld = pairs.attention(pairs.edition_folder(book,edition),rows)
            saved_restore = confirmation.load(ROOT,book,rows)
            details=[{} for _ in rows]
            ready,paths = existing(book,rows,edition=edition,details=details)
            with self.lock:
                self.book,self.rows,self.ready,self.paths = book,rows,ready,paths
                self.details=details
                self.edition = edition
                self.withheld = withheld
                self.saved_restore = saved_restore
                self.key = secrets.token_hex(10)
                self.task = dict(phase='idle')
        finally:
            with self.lock:
                self.changing = False
        return self.snapshot()

    def check(self,key):
        ensure(self.key and key==self.key,'Обновите список страниц.')

    def path(self,key,i,view):
        self.check(key)
        ensure(type(i) is int and 0<=i<len(self.rows),'Страница отсутствует.')
        if view in PAIRED:
            ensure(view in self.paths[i],'Сначала соберите обе версии.')
            return local(child(pairs.edition_folder(self.book,self.edition),PAIRED[view]),self.paths[i][view])
        if view in CHECKED:
            ensure(view in self.paths[i],'Проверенная копия пока недоступна.')
            return local(child(pairs.edition_folder(self.book,self.edition),'Quality'),self.paths[i][view])
        if view in EXTRA:
            ensure(view in self.paths[i],'Дополнительная версия пока недоступна.')
            base=pairs.edition_folder(self.book,self.edition)
            return local(child(base,'Versions' if view.startswith('alt-') else 'Restored'),self.paths[i][view])
        if view=='source':
            image = child(child(ROOT/'input',self.book),Path(self.rows[i]['scan']['file']).name)
            ensure(digest(image)==self.rows[i]['scan']['sha256'],'Исходник изменился. Обновите список.')
            return image
        ensure(view in MODES and view in self.paths[i],'Нет такой версии страницы.')
        return local(child(ROOT/'Result',self.book),self.paths[i][view])

    def image(self,key,i,view,kind):
        ensure(kind in ('thumb','preview','full'),'Неверный вид изображения.')
        with self.lock:
            path = self.path(key,i,view)
        if kind=='full':
            return path.read_bytes(),mimetypes.guess_type(str(path))[0] or 'application/octet-stream'
        with Image.open(path) as im:
            im.thumbnail((130,176) if kind=='thumb' else (1280,1740),Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.convert('RGB').save(buf,'JPEG',quality=84 if kind=='thumb' else 95)
            return buf.getvalue(),'image/jpeg'

    def original_proof(self,key,i):
        from moss_original_proof import verify
        with self.lock:
            path = self.path(key,i,'original')
            book,rows = self.book,self.rows
        facts = verify(book,rows,i,path)
        with self.lock:
            ensure(path==self.path(key,i,'original'),'Выбрана другая версия. Повторите проверку.')
        return facts

    def reveal(self,key,i,view):
        with self.lock:
            path = self.path(key,i,view)
            ensure(view in MODES or view in PAIRED or view in CHECKED or view in EXTRA,'Выберите готовую страницу.')
            os.startfile(path.parent)

    def send_to_sync(self,key):
        import sync_shelf
        with self.lock:
            self.check(key)
            ensure(not self.changing and self.task['phase']!='running','Дождитесь завершения задания.')
            ensure(self.rows and not self.withheld and all('pair' in p for p in self.paths),
                   'Сначала соберите все страницы книги.')
            self.changing=True
        try:
            rows=bk.inventory(ROOT/'input',self.book)
            ensure(rows==self.rows,'Входная папка изменилась. Обновите список.')
            return sync_shelf.send(pairs.edition_folder(self.book,self.edition),rows)
        finally:
            with self.lock:
                self.changing=False

    def studio(self,key):
        with self.lock:
            if key not in self.editors:
                self.check(key)
                from fix_studio import Studio
                if len(self.editors)>=4:
                    self.editors.pop(next(iter(self.editors)))
                self.editors[key] = Studio(pairs.edition_folder(self.book,self.edition))
            return self.editors[key]

    def start(self,key,mode,ids,provider=None,quality='off',restore=None,*,confirmed=False):
        import ai_color
        with self.lock:
            self.check(key)
            ensure(quality in ('off','print','visual') and (quality=='off' or mode=='pair'),
                   'Неверный режим контроля цвета.')
            if quality=='visual':
                import manga_ai
                manga_ai.check_provider(provider)
            ensure(not self.changing and self.task['phase']!='running','Задание уже выполняется.')
            if restore is None:
                restore=(self.saved_restore or confirmation.DEFAULT_RESTORE) if mode=='pair' and provider else 'off'
            ensure(restore=='off' or (mode=='pair' and restore in confirmation.BATCH_MODES and provider) or
                   (mode=='alt-pair' and restore in ('auto','moss-black','moss-v2')),'Неверный режим восстановления.')
            ensure((mode in MODES or mode in ('pair','alt-pair')) and type(ids) is list and ids and len(ids)<=len(self.rows) and
                   all(type(i) is int and 0<=i<len(self.rows) and
                       (self.rows[i]['mode']!='oversize' or
                        ((mode=='alt-pair' or (mode=='pair' and provider)) and ai_color.supported(self.rows[i])))
                       for i in ids) and len(ids)==len(set(ids)),'Неверный выбор страниц.')
            # A resumed selection may still include a now-withheld page. The
            # pair runner excludes it and reports it with the original numbering.
            active=[i for i in ids if i not in self.withheld]
            ensure(active and (mode=='pair' or len(active)==len(ids)),
                   'Лист оставлен без обработки. Проверьте отметку в книге.')
            if mode=='alt-pair':
                ensure(len(ids)==1 and 'pair' in self.paths[ids[0]] and self.details[ids[0]].get('repaint'),
                       'Выберите один готовый лист с сохранённым планом.')
            if mode not in ('original','pair','alt-pair'):
                ensure(all(i in self.ready or self.rows[i]['mode']=='preserve' for i in ids),
                       'Нужен кэш MOSS + Fan для выбранных страниц.')
            # A read-only audit and a colour cover do not create new artwork. The
            # confirmation is local UI state. Never add it to prompts or clear a refusal.
            if mode!='consistent' and any(self.rows[i]['mode']!='preserve' and
                                           (mode!='pair' or 'pair' not in self.paths[i]) for i in active):
                saved=confirmation.load(ROOT,self.book,self.rows)
                ensure(saved is not None or confirmed is True,
                       'Подтвердите условия для этой книги перед раскраской.')
                preference=restore if mode=='pair' else (saved or confirmation.DEFAULT_RESTORE)
                if saved!=preference:
                    confirmation.accept(ROOT,self.book,self.rows,preference)
                self.saved_restore=preference
            self.stop.clear()
            self.task = dict(phase='running',mode=mode,ids=sorted(ids),count=0,provider=provider,quality=quality,
                             restore=restore,message='Сверяю исходники',step=None,stopping=False)
            self.worker = threading.Thread(target=self.process,args=(mode,sorted(ids)),daemon=False)
            self.worker.start()
            return self.snapshot()

    def notify(self,event,value):
        with self.lock:
            if event=='scan_progress':
                self.task.update(preparation=value,message=value['message'],step=None)
                return
            self.task.pop('preparation',None)
            if event=='withheld':
                self.withheld[value['position']]=value
                self.task.update(message=value['name']+' · '+value['reason'],step=None)
            elif event=='paired':
                i = value['index']
                base = pairs.edition_folder(self.book,self.edition)
                stem = self.rows[i]['scan']['name']
                if 'pair' not in self.paths[i]:
                    self.editors.pop(self.key,None)
                item=pairs.read_page(base,stem,self.rows[i]['scan'],verify=False)
                page_views(base,item,self.paths[i],self.details[i])
                if not self.task.get('provider') and not value['cached'] and self.rows[i]['mode']=='native':
                    self.ready.add(i)
                self.task.update(count=self.task['count']+1,last=i,step=None)
            elif event=='page':
                i = value['index']
                mode = self.task['mode']
                folder = child(ROOT/'Result',self.book)
                path = local(folder,ROOT/'Result'/value['path'])
                self.paths[i][mode] = path
                if path.parent!=editions.output_dir(self.book,mode):
                    self.task['alternate'] = True
                if self.rows[i]['mode']=='native':
                    sha = self.rows[i]['scan']['sha256']
                    self.ready.update(j for j,r in enumerate(self.rows) if r['scan']['sha256']==sha)
                self.task.update(count=self.task['count']+1,last=i,step=None)
            elif event=='step':
                self.task.update(step=value)
            else:
                self.task.update(message=value,step=None)

    def process(self,mode,ids):
        try:
            current = bk.inventory(ROOT/'input',self.book)
            ensure(self.rows==current,'Входная папка изменилась. Обновите список.')
            if mode=='pair' and self.task.get('provider') and any(
                    current[i]['mode']!='preserve' and 'pair' not in self.paths[i] for i in ids if i not in self.withheld):
                import ai_color
                missing=ai_color.missing_runtime(ROOT)
                ensure(not missing,'Для новой раскраски проверьте FIRST_START.md. Нет нужных файлов или неверный размер. '
                       +', '.join(missing)+'. Скан помощнику не отправлен.')
                if self.task.get('restore','off')!='off':
                    import scan_restore
                    models=[scan_restore.DETECTOR,scan_restore.MOSS]
                    if self.task['restore']=='auto':
                        models.append(scan_restore.LAMA)
                    for model in models:
                        scan_restore.model_file(model)
            restore=self.task.get('restore','off')
            if mode=='alt-pair':
                index=ids[0]
                base=pairs.edition_folder(self.book,self.edition)
                dest,item=pairs.repaint(base,current[index],restore,self.notify)
                with self.lock:
                    page_views(dest,item,self.paths[index],self.details[index],True)
                    self.task.update(count=1,last=index,phase='done',step=None,version=item['variant'])
                return
            result = editions.run(self.book,current,ids,mode,resume=True,
                                  notify=self.notify,stop=self.stop.is_set,advisor=self.task.get('provider'),
                                  edition=self.edition if mode=='pair' else None,
                                  **({'restore':restore} if restore!='off' else {}))
            quality = self.task.get('quality','off')
            available = [i for i in ids if i not in result['skipped']]
            if quality!='off' and not result['paused'] and available and not self.stop.is_set():
                import book_quality
                from desktop_books import link_if_enabled
                base = pairs.edition_folder(self.book,self.edition)
                report = book_quality.review(base,available,
                    provider=self.task['provider'] if quality=='visual' else None,
                    notify=self.notify,stop=self.stop.is_set)
                result['paused'] = report['paused']
                if report['checked']:
                    warning = link_if_enabled(ROOT,base,self.book,self.edition)
                    with self.lock:
                        if not report['paused']:
                            for paths in self.paths:
                                for key in CHECKED:
                                    paths.pop(key,None)
                            add_checked(base,current,self.paths)
                        self.task.update(audit=report,warning=warning)
            with self.lock:
                self.task.update(phase='paused' if result['paused'] else 'done',step=None,
                                 skipped=[self.rows[i]['scan']['name'] for i in result['skipped']])
        except Exception as exc:
            traceback.print_exc()
            with self.lock:
                self.task.update(phase='error',message=str(exc)[:480] or type(exc).__name__,step=None)

    def pause(self,key):
        with self.lock:
            self.check(key)
            if self.task['phase']=='running':
                self.stop.set()
                self.task['stopping'] = True
        return self.snapshot()


def server(session,standalone=None):
    token = '/'+secrets.token_urlsafe(27)+'/'
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def send(self,value,code=200,kind='application/json'):
            data = value if isinstance(value,bytes) else json.dumps(value,ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(data)))
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Cache-Control','no-store')
            self.send_header('Referrer-Policy','no-referrer')
            self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'")
            self.end_headers()
            self.wfile.write(data)

        def handle_api(self,post):
            url = urlsplit(self.path)
            if self.headers.get('Host')!=host or not url.path.startswith(token):
                return self.send({},404)
            route = url.path[len(token):]
            if not post and (route=='provider-ui.js' or route.endswith('/provider-ui.js')):
                return self.send(TEMPLATE.with_name('provider_ui.js').read_bytes(),
                                 kind='application/javascript; charset=utf-8')
            if standalone is not None or route.startswith('studio/'):
                req = None
                if post:
                    if self.headers.get('Origin')!=origin or self.headers.get('X-Moss')!='1':
                        return self.send({},403)
                    n = int(self.headers.get('Content-Length',0))
                    if not 0<n<=8192:
                        return self.send({},400)
                    self.connection.settimeout(8)
                    req = json.loads(self.rfile.read(n))
                    ensure(isinstance(req,dict),'Неверный формат.')
                studio = standalone
                if studio is None:
                    _,key,route = route.split('/',2)
                    studio = session.studio(key)
                value,kind = studio.handle(route,req)
                return self.send(value,kind=kind)
            if not post:
                if route=='':
                    return self.send(TEMPLATE.read_bytes(),kind='text/html; charset=utf-8')
                if route=='state':
                    return self.send(session.snapshot())
                if route=='provider':
                    import manga_ai
                    return self.send(manga_ai.status())
                if route.startswith('proof/'):
                    _,key,index = route.split('/')
                    return self.send(session.original_proof(key,int(index)))
                if route.startswith('image/'):
                    _,key,index,view,kind = route.split('/')
                    data,mime = session.image(key,int(index),view,kind)
                    return self.send(data,kind=mime)
            else:
                n = int(self.headers.get('Content-Length',0))
                if not 0<n<=32768:
                    return self.send({},400)
                self.connection.settimeout(8)
                body = self.rfile.read(n)
                if self.headers.get('Origin')!=origin or self.headers.get('X-Moss')!='1':
                    return self.send({},403)
                req = json.loads(body)
                if route=='choose':
                    return self.send(session.choose(req['book']))
                if route=='refresh':
                    return self.send(session.choose())
                if route=='start':
                    confirmed=req.get('confirmed') is True
                    if req['mode']=='pair':
                        import manga_ai
                        provider=manga_ai.check_provider(req.get('provider'))
                        return self.send(session.start(req['key'],'pair',req['ids'],provider,req.get('quality','off'),
                                                       req.get('restore'),confirmed=confirmed))
                    if req['mode']=='alt-pair':
                        return self.send(session.start(req['key'],'alt-pair',req['ids'],restore=req['restore'],
                                                       confirmed=confirmed))
                    return self.send(session.start(req['key'],req['mode'],req['ids'],confirmed=confirmed))
                if route=='pause':
                    return self.send(session.pause(req['key']))
                if route=='sync':
                    return self.send(session.send_to_sync(req['key']))
                if route=='folder':
                    session.reveal(req['key'],req['index'],req['view'])
                    return self.send({'ok':True})
                if route=='quality':
                    with session.lock:
                        session.check(req['key'])
                        base=pairs.edition_folder(session.book,session.edition)
                        ensure(has_quality_report(base),'Сначала выполните проверку цвета.')
                        os.startfile(child(base,'Quality.html'))
                    return self.send({'ok':True})
            self.send({},404)

        def dispatch(self,post):
            try:
                self.handle_api(post)
            except (ConnectionError,TimeoutError):
                return
            except (KeyError,ValueError,OSError,TypeError,IndexError) as exc:
                self.send(dict(error=str(exc)),400)
            except Exception:
                traceback.print_exc()
                self.send(dict(error='Локальный модуль не ответил. Проверьте окно приложения.'),500)

        def do_GET(self):
            self.dispatch(False)

        def do_POST(self):
            self.dispatch(True)

    http = ThreadingHTTPServer(('127.0.0.1',0),Handler)
    host = '127.0.0.1:'+str(http.server_port)
    origin = 'http://'+host
    return http,origin+token


def main():
    session = Session()
    http,url = server(session)
    print('MangaColorizer  ·  Original + Remake / Fix 3.0\n'+url,flush=True)
    print('Оставьте окно открытым во время работы. Для выхода нажмите Ctrl+C.')
    try:
        if '--no-browser' not in sys.argv:
            webbrowser.open(url)
        http.serve_forever()
    except KeyboardInterrupt:
        session.stop.set()
        if session.worker:
            session.worker.join()
    finally:
        http.server_close()


if __name__=='__main__':
    main()
