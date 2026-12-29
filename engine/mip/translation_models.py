"""Separate, authenticated loopback llama.cpp jobs. No endpoint selection and no cloud."""
import base64
from contextlib import contextmanager
import http.client
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import time

from . import portrait_judge
from .runtime import digest, local, local_gpu_job

HY = 'Hy-MT3-7B-Q8_0.gguf'


def settings(root):
    cfg = json.loads(local(root, Path("Config/translation.json")).read_text("utf-8-sig"))
    if cfg.get("schema") != 1 or cfg.get("default_target") not in {"ru","en"}:
        raise ValueError("Проверьте Config/translation.json")
    return cfg


def assets(root, hy=False):
    paths = {}
    for spec in settings(root)['assets']:
        name = spec["path"]
        if (name == HY) != hy:
            continue
        p = local(root, Path("models/translation") / name)
        if not p.is_file() or p.stat().st_size != spec["size"] or digest(p) != spec["sha256"]:
            raise ValueError(f"Проверьте {name}. Восстановление моделей описано в TRANSLATION.md.")
        paths[name] = p
    return paths


def request(port, secret, route, payload=None):
    con = http.client.HTTPConnection('127.0.0.1',port,timeout=420 if payload else 3)
    try:
        body = json.dumps(payload,ensure_ascii=False).encode() if payload else None
        con.request('POST' if payload else 'GET',route,body,
                    {'Authorization':'Bearer '+secret,'Content-Type':'application/json'})
        resp = con.getresponse()
        if resp.status == 503:
            raise ConnectionError
        if resp.status != 200:
            reason = resp.read(512).decode('utf-8','replace')
            raise RuntimeError(f"Локальная модель, HTTP {resp.status} {reason[:190]}")
        return json.loads(resp.read(512*1024))
    finally:
        con.close()


@contextmanager
def worker(root, mode="qwen", *, log=None, vision_profile=None, review_budget=0):
    if mode not in {"qwen","vision","editor","hy"}:
        raise ValueError("Неизвестный переводчик")
    if vision_profile is not None and mode != "vision":
        raise ValueError("Модель зрения доступна только для анализа изображения")
    if review_budget and (mode != "vision" or vision_profile != 'huihui38-27b'
                          or review_budget not in (256, 512, 768)):
        raise ValueError("Unsupported vision study budget")
    with local_gpu_job(root):
        server = local(root,portrait_judge.ENGINE)
        seed = int(settings(root)['seed'])
        gpu_layers = 99
        if mode == "hy":
            if digest(server) != portrait_judge.SERVER:
                raise ValueError("Проверьте версию llama.cpp")
            model = assets(root,True)[HY]
            proof = dict(hashes={HY:next(a['sha256'] for a in settings(root)['assets'] if a['path']==HY)})
        elif vision_profile is not None:
            from . import scene_models
            server,paths,proof = scene_models.files(root,vision_profile)
            gpu_layers = int(scene_models.profile(root,vision_profile)[0].get("gpu_layers",99))
            if not 0 <= gpu_layers <= 99:
                raise ValueError("Недопустимое число слоёв на GPU")
            model = paths['model']
        else:
            server,paths,proof = portrait_judge.files(root)
            model = paths['model']
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0))
            port = sock.getsockname()[1]
        secret = secrets.token_urlsafe(34)
        alias = "translate-"+secrets.token_hex(10)
        env = {k:v for k,v in os.environ.items() if not k.upper().startswith(('LLAMA_','HF_','HUGGING_FACE_'))}
        env.update(LLAMA_API_KEY=secret,HF_HUB_OFFLINE='1',NO_PROXY='127.0.0.1,localhost')
        context = 8192 if mode=="hy" else 16384
        args = [str(server),'--offline','--host','127.0.0.1','--port',str(port),'--no-webui',
                '--no-ui-mcp-proxy','--model',str(model),'--parallel','1','-c',str(context),'-ngl',str(gpu_layers),
                '--threads','5','--no-warmup','--cache-ram','0','--alias',alias,'--jinja','--seed',str(seed)]
        if mode == 'vision':
            args.extend(['--mmproj',str(paths['vision']),'--image-max-tokens','2240'])
        if review_budget:
            args.extend(['--chat-template-kwargs','{"enable_thinking":true}','--reasoning','on',
                         '--reasoning-format','deepseek','--reasoning-budget',str(review_budget)])
        elif mode == 'editor':
            args.extend(['--chat-template-kwargs','{"enable_thinking":true}','--reasoning','on',
                         '--reasoning-format','deepseek','--reasoning-budget','1664'])
        elif mode != 'hy':
            args.extend(['--chat-template-kwargs','{"enable_thinking":false}','--reasoning-budget','0'])
        proof = dict(model=model.name,hashes=proof["hashes"],seed=seed,context=context,
                     llama=portrait_judge.SERVER,mode=mode)
        if vision_profile is not None:
            proof.update(profile=vision_profile,gpu_layers=gpu_layers)
        if review_budget:
            proof.update(review_budget=review_budget, temperature=.35, top_p=.9, top_k=20)
        with subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=log or subprocess.DEVNULL,
                              stderr=subprocess.STDOUT,cwd=server.parent,env=env,
                              creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as proc:
            try:
                until = time.monotonic()+190
                while time.monotonic()<until:
                    if proc.poll() is not None:
                        raise RuntimeError(f"Модель {mode} не загрузилась ({proc.returncode})")
                    try:
                        if request(port,secret,'/health').get("status")=="ok":
                            break
                    except OSError:
                        pass
                    time.sleep(.2)
                else:
                    raise TimeoutError("Не удалось загрузить модель перевода")
                if request(port,secret,"/v1/models")["data"][0]["id"] != alias:
                    raise ValueError("Не удалось проверить локальный процесс")

                def run(text, *, png=None, limit=2048, structured=False, system=None, details=False,
                        examples=()):
                    if proc.poll() is not None:
                        raise RuntimeError("Обработчик остановился")
                    content = text
                    if png is not None:
                        if mode != "vision":
                            raise ValueError("Для этой задачи изображение не требуется")
                        url = "data:image/png;base64,"+base64.b64encode(png).decode('ascii')
                        content = [dict(type="image_url",image_url=dict(url=url)),dict(type="text",text=text)]
                    data = dict(model=alias,messages=[dict(role="user",content=content)],max_tokens=limit,
                                stream=False,seed=seed,cache_prompt=True,temperature=0)
                    if system is not None:
                        if mode != 'vision' or not isinstance(system, str) or not system.strip():
                            raise ValueError("A vision study requires a non-empty system instruction")
                        data['messages'].insert(0, dict(role='system', content=system))
                    if examples:
                        if mode != 'vision' or not system or len(examples)>2:
                            raise ValueError("Invalid visual demonstrations")
                        for sample, question, response in examples:
                            sample_url = 'data:image/png;base64,' + base64.b64encode(sample).decode('ascii')
                            pair = [dict(type='image_url', image_url=dict(url=sample_url)),
                                    dict(type='text', text=question)]
                            data['messages'].insert(-1,dict(role='user',content=pair))
                            data['messages'].insert(-1,dict(role='assistant',content=response))
                    if mode == "hy":
                        data.update(temperature=.7,top_p=.6,top_k=20,repeat_penalty=1.05)
                    if mode == 'editor':
                        data.update(temperature=.45,top_p=.90,top_k=20,repeat_penalty=1.04,
                                    max_tokens=limit+1800)
                    if review_budget:
                        data.update(temperature=.35,top_p=.90,top_k=20,max_tokens=limit+review_budget+64)
                    if isinstance(structured,dict):
                        if mode != 'vision' or not system or structured.get('type') != 'object':
                            raise ValueError('Schema requires a vision task and an object')
                        data['response_format'] = dict(type='json_schema',json_schema=dict(
                            name='reading', strict=True, schema=structured))
                    elif structured:
                        data['response_format'] = dict(type="json_object")
                    out = request(port,secret,"/v1/chat/completions",data)
                    row, = out['choices']
                    if details and mode == 'vision':
                        return dict(text=row['message'].get('content') or '', finish=row['finish_reason'],
                                    usage=out.get('usage', {}), timings=out.get('timings', {}))
                    if row['finish_reason'] != 'stop':
                        raise ValueError("Незавершённый ответ модели")
                    return (row['message']['content'] or '').strip()
                yield run,proof
            finally:
                if proc.poll() is None:
                    proc.terminate()
                try:
                    proc.wait(12)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(12)
