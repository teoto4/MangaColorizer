"""Local optional chapter interview, accessible only through a per-session loopback URL."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import secrets
import io
import hashlib
import threading
import time
import json
import webbrowser
import traceback
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit
from PIL import Image
import paint
import batch
import storyboard
import direction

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
        self.lock=threading.Lock()
        self.groups={}
        for path in batch.inputs(self.src,True):
            self.groups.setdefault(str(path.parent.relative_to(self.src)),[]).append(path.name)
        self.files=[]
        self.status=dict(phase='pick')
        self.preset=None
        last=cache/'last.json'
        if last.is_file():
            try:
                entry=json.loads(last.read_text('utf8'))
                if entry['group'] in self.groups and set(entry['names'])<=set(self.groups[entry['group']]):
                    self.preset=entry
            except (ValueError,KeyError,OSError):pass

    def choose(self,group,names):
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
    def prepare(self,force=False):
        self.store=self.cache/signature(self.files)
        self.store.mkdir(exist_ok=True,parents=True)
        index=self.store/'scan.json'
        cached=index.exists() and not force
        if cached:
            data=json.loads(index.read_text('utf8'))
        else:
            data=storyboard.scan(self.files,self.store/str(time.time_ns()),paint.read,paint.layout,
                                 lambda text:self.status.update(message=text))
            write(index,data)
        self.data=data
        self.answers=storyboard.defaults(data)
        saved=self.store/'answers.json'
        if saved.exists() and cached:
            form=json.loads(saved.read_text('utf8'))
            direction.compile_plan(data,form)
            self.answers=form
        elif saved.exists():
            # A rescan may have a different face order. Keep the prior form in
            # its versioned file, never silently attach it to the new indices.
            write(self.store/'answers.json',self.answers)
        self.status=dict(phase='ready',message='Можно начать с пустыми полями')
    def save(self,form):
        plan=direction.compile_plan(self.data,form)
        if self.store.name!=signature(self.files):raise ValueError('Состав главы изменился. Повторите анализ.')
        write(self.store/f'answers-{time.time_ns()}.json',form)
        write(self.store/'answers.json',form)
        write(self.cache/'last.json',self.selection)
        self.answers=form
        return plan
    def process(self,plan,first=0):
        config=json.loads((ROOT/'Config/settings.json').read_text('utf-8-sig'))
        if config['mode']!='chapter':raise ValueError('Для подсказок нужен режим chapter в Config/settings.json')
        if type(first)!=int or not 0<=first<len(self.files):raise ValueError('Выберите начальную страницу')
        pages=self.files[first:]
        result=paint.run(self.folder,self.result,pages=pages,guide=plan,progress=self.status.update)
        done=self.status.get('done',0)
        msg='Есть ошибки, проверьте Logs. ' if result else ''
        if self.status.get('stopped'):
            msg+='Остановка по запросу. '
            if not result and done<len(pages):
                msg+=f'В этой же анкете продолжите с {pages[done].name}. '
        self.status=dict(phase='done',message=f'{msg}Сохранено {done} из {len(pages)} · {self.result}')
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
            try:fn(*args)
            except Exception as exc:
                traceback.print_exc()
                self.status=dict(phase='error',message=str(exc)[:280])
        threading.Thread(target=work,daemon=False).start()

def serve(session,launch=True):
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
            path=urlsplit(self.path).path
            if self.headers.get('Host')!=host or not path.startswith(token):return self.reply({},404)
            key=path[len(token):]
            if post:
                if self.headers.get('Origin')!='http://'+host or self.headers.get('X-Guide')!='1':return self.reply({},403)
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<4_000_000:return self.reply({},400)
                body=json.loads(self.rfile.read(length))
            with session.lock:
                phase=session.status['phase']
                if not post:
                    if not key:return self.reply((ROOT/'engine/guide.html').read_bytes(),kind='text/html; charset=utf-8')
                    if key=='status':return self.reply(session.status)
                    if key=='pick':return self.reply(dict(groups=session.groups,preset=session.preset))
                    if key=='data' and phase=='ready':
                        return self.reply(dict(pages=session.data['pages'],faces=session.data['faces'],
                                               form=session.answers,swatches=list(direction.SWATCHES)))
                    if phase=='ready' and key.count('/')==1:
                        op,i=key.split('/')
                        if op in ('face','page') and i.isdecimal():
                            return self.reply(session.picture(int(i),op=='face'),kind='image/jpeg')
                elif key=='scan' and phase in ('pick','ready','done','error'):
                    session.choose(body['group'],body['names'])
                    session.start('scan',session.prepare,bool(body.get('force')))
                    return self.reply({})
                elif phase=='ready' and key in ('save','paint'):
                    first=body.pop('startAt',0)
                    plan=session.save(body)
                    if key=='paint':session.start('paint',session.process,plan,first)
                    return self.reply({})
                elif key=='close' and phase not in ('scan','paint'):
                    self.reply({})
                    threading.Thread(target=self.server.shutdown,daemon=True).start()
                    return
            return self.reply(dict(error='Эта команда сейчас недоступна'),409)
        def handle_request(self,post):
            try:self.dispatch(post)
            except (BrokenPipeError,ConnectionError):pass
            except Exception as exc:self.reply(dict(error=str(exc)[:200]),400)
        def do_GET(self):self.handle_request(False)
        def do_POST(self):self.handle_request(True)

    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        host='127.0.0.1:'+str(server.server_port)
        url='http://'+host+token
        print(url,flush=True)
        if launch:webbrowser.open(url)
        try:server.serve_forever()
        except KeyboardInterrupt:pass

if __name__=='__main__':
    serve(Session(ROOT/'input',ROOT/'Result',ROOT/'Logs/guides'),'--no-browser' not in sys.argv)
