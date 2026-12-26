"""Short-lived, loopback-only Qwen worker. The caller holds local_gpu_job.

The default request compares anonymous portrait crops. Atelier can supply
a text-only request builder and response validator for a single scene brief.
"""
import base64
from contextlib import contextmanager
import hashlib
import http.client
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import time

from .runtime import digest,local


VERSION = 'portrait-judge-1'
CONFIG = Path('Config/cast-judge.json')
SERVER = '39f475f8484723c9c1881f410a6e83f70a37dcce55f4bffeeafe667fb1e52c3a'
ENGINE = Path('engine/vision/llama-server.exe')
SEED = 783
CONTEXT = 4096
TOKENS = 1220


def files(root,*,verify=True):
    cfg = local(root,CONFIG)
    spec = json.loads(cfg.read_text('utf-8-sig'))
    if set(spec)!={'model','vision'}:
        raise ValueError('Некорректный набор моделей для проверки портретов')
    paths = {}
    for key,item in spec.items():
        name = Path(item['name'])
        if name.name!=item['name'] or name.suffix!='.gguf':
            raise ValueError('Недопустимый путь к модели')
        path = local(root/'models/cast-judge',name)
        if path.stat().st_size!=item['bytes'] or (verify and digest(path)!=item['sha256']):
            raise ValueError(f'Проверка портретов недоступна. Изменился файл {name}.')
        paths[key] = path
    server = local(root,ENGINE)
    if not server.is_file() or (verify and digest(server)!=SERVER):
        raise ValueError('Не совпала версия локального обработчика портретов.')
    proof = dict(version=VERSION,worker=digest(Path(__file__)),manifest=digest(cfg),
                 server=SERVER,seed=SEED,context=CONTEXT,max_image_tokens=TOKENS,
                 hashes={k:item['sha256'] for k,item in spec.items()})
    return server,paths,proof


def available(root):
    try:
        files(root,verify=False)
        return True
    except (OSError,ValueError,TypeError,KeyError):
        return False


def options(port,alias,weights):
    return ['--offline','--host','127.0.0.1','--port',str(port),'--no-webui','--no-ui-mcp-proxy',
            '--model',str(weights['model']),'--mmproj',str(weights['vision']),'--parallel','1',
            '-c',str(CONTEXT),'-ngl','99','--threads','4','--image-max-tokens',str(TOKENS),
            '--no-warmup','--cache-ram','0','--alias',alias,'--jinja','--seed',str(SEED),
            '--chat-template-kwargs','{"enable_thinking":false}','--reasoning-budget','0']


def payload(alias,png,prompt):
    image = base64.b64encode(png).decode('ascii')
    pair = [dict(type='image_url',image_url=dict(url='data:image/png;base64,'+image)),
            dict(type='text',text=prompt)]
    return dict(model=alias,stream=False,seed=SEED,temperature=0,max_tokens=22,cache_prompt=False,
                messages=[dict(role='user',content=pair)])


def parse(result):
    choice, = result['choices']
    answer = (choice['message'].get('content') or '').strip().strip('.*" ').upper()
    if choice.get('finish_reason')!='stop' or answer not in ('SAME','DIFFERENT'):
        return 'UNSURE'
    return answer


@contextmanager
def worker(root,stop,*,make_body=None,read_reply=None):
    """One bounded worker, no app-level HTTP proxy or image logs."""
    if make_body is None:
        make_body = payload
    if read_reply is None:
        read_reply = parse
    if stop():
        raise InterruptedError('Сопоставление прервано')
    server,paths,proof = files(root)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    secret = secrets.token_urlsafe(34)
    alias = 'cast-'+secrets.token_hex(14)
    env = {k:v for k,v in os.environ.items()
           if not k.upper().startswith(('LLAMA_','HF_','HUGGING_FACE_'))}
    env.update(LLAMA_API_KEY=secret,HF_HUB_OFFLINE='1',NO_PROXY='127.0.0.1,localhost')
    opts = [str(server),*options(port,alias,paths)]
    with subprocess.Popen(opts,shell=False,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                          stderr=subprocess.STDOUT,cwd=server.parent,env=env,
                          creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as proc:
        def request(url,body=None):
            if proc.poll() is not None:
                raise RuntimeError(f'Локальный обработчик портретов остановлен ({proc.returncode})')
            conn = http.client.HTTPConnection('127.0.0.1',port,timeout=100 if body else 4)
            try:
                headers = {'Authorization':'Bearer '+secret,'Content-Type':'application/json'}
                conn.request('POST' if body else 'GET',url,json.dumps(body).encode() if body else None,headers)
                reply = conn.getresponse()
                if reply.status==503:
                    raise ConnectionError('Загрузка моделей')
                if reply.status!=200:
                    raise RuntimeError(f'Ошибка локальной сверки портретов ({reply.status})')
                return json.loads(reply.read(128*1024))
            finally:
                conn.close()

        def check(png,prompt):
            if stop():
                raise InterruptedError('Сопоставление прервано')
            out = request('/v1/chat/completions',make_body(alias,png,prompt))
            if stop():
                raise InterruptedError('Запрос остановлен')
            return dict(answer=read_reply(out),image=hashlib.sha256(png).hexdigest(),
                        prompt=hashlib.sha256(prompt.encode()).hexdigest())

        try:
            until = time.monotonic()+175
            while True:
                if stop():
                    raise InterruptedError('Сопоставление прервано')
                try:
                    if request('/health').get('status')=='ok':
                        break
                except OSError:
                    pass
                if time.monotonic()>=until:
                    raise TimeoutError('Превышено время загрузки модели портретов')
                time.sleep(.2)
            if request('/v1/models')['data'][0]['id']!=alias:
                raise RuntimeError('Не подтверждён локальный обработчик портретов.')
            yield check,proof
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
