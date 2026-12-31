"""Project-only Grok Build over ACP. Only inline content, no filesystem or tool grants."""
import base64
import json
import os
from pathlib import Path
import re
import subprocess
import threading

EXE = Path(__file__).resolve().parents[1]/'engine/grok/bin/grok.exe'
HIDE = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
MODEL = 'grok-4.7'
EFFORT = 'xhigh'


def profile():
    return dict(model=MODEL,reasoning_effort=EFFORT)


def configure(session,call):
    """The CLI effort flag alone can leave a new ACP session at High."""
    state=session
    for seq,(key,value) in enumerate(profile().items(),start=10):
        opts={x['id']:x for x in state.get('configOptions',[])}
        if opts.get(key,{}).get('currentValue')==value:
            continue
        if value not in {opt.get('value') for opt in opts.get(key,{}).get('options',[])}:
            raise ValueError(f'Grok Build не предлагает {value}. Скан не отправлен.')
        state=call(seq,'session/set_config_option',sessionId=session['sessionId'],configId=key,value=value)
    current={x['id']:x.get('currentValue') for x in state.get('configOptions',[])}
    if any(current.get(k)!=v for k,v in profile().items()):
        raise ValueError('Grok Build не подтвердил модель и усилия. Скан не отправлен.')


def environment():
    env={k:v for k,v in os.environ.items()
         if not k.upper().startswith(('GROK_', 'XAI_', 'CODEX_', 'OPENAI_', 'AZURE_OPENAI_'))}
    env['GROK_HOME']=str(Path(os.environ.get('LOCALAPPDATA',Path.home()))/'MangaColorizer/GrokState')
    return env


def authenticated():
    if not EXE.is_file():
        return False
    try:
        p=subprocess.run([str(EXE),'--no-auto-update','whoami','--format','json'],cwd=EXE.parent,env=environment(),
                         capture_output=True,timeout=12,creationflags=HIDE)
        return p.returncode==0 and json.loads(p.stdout).get('isAuthenticated') is True
    except (ValueError,AttributeError,OSError,subprocess.TimeoutExpired):
        return False


def parse(text):
    fence=re.fullmatch(r'\s*\x60{3}(?:json)?\s*(.*?)\s*\x60{3}\s*',text,flags=re.S|re.I)
    return json.loads(fence.group(1) if fence else text)


def conversation(p,d,files,prompt):
    chunks=[]
    def write(**msg):
        p.stdin.write(json.dumps(dict(jsonrpc='2.0',**msg),ensure_ascii=False).encode()+b'\n')
        p.stdin.flush()

    def call(seq,method,**params):
        write(id=seq,method=method,params=params)
        for line in p.stdout:
            m=json.loads(line)
            if 'method' in m:
                if 'id' in m:
                    if m['method']=='session/request_permission':
                        # A cancellation ends the entire ACP turn. Reject only the
                        # tool, letting the model finish on the inline images.
                        option=next((x.get('optionId') for x in m.get('params',{}).get('options',[])
                                     if x.get('kind')=='reject_once'),None)
                        outcome=({'outcome':'selected','optionId':option}
                                 if option else {'outcome':'cancelled'})
                        write(id=m['id'],result={'outcome':outcome})
                    else:
                        write(id=m['id'],error={'code':-32601,'message':'Unavailable'})
                if m['method']=='session/update':
                    up=m['params']['update']
                    if up['sessionUpdate']=='agent_message_chunk' and up['content'].get('type')=='text':
                        chunks.append(up['content']['text'])
                continue
            if m.get('id')==seq:
                if 'error' in m:
                    raise ValueError('Grok не выполнил запрос. Проверьте вход, доступ и лимит подписки.')
                return m['result']
        raise ValueError('Grok прервал сеанс или истекло время ожидания.')

    caps=call(1,'initialize',protocolVersion=1,clientCapabilities={},
              clientInfo=dict(name='MangaColorizer',version='1'))
    if not caps['agentCapabilities'].get('promptCapabilities',{}).get('image'):
        raise ValueError('Для этого клиента Grok не подтверждён ввод изображений.')
    session=call(2,'session/new',cwd=str(d),mcpServers=[])
    configure(session,call)
    chunks.clear()
    payload=[]
    for name in files:
        payload.append(dict(type='image',mimeType='image/png',
                            data=base64.b64encode((d/name).read_bytes()).decode('ascii')))
    payload.append(dict(type='text',text=(
        'Входные изображения уже вложены в это сообщение в заданном порядке. '
        'Никакого задания по коду или файлам нет. Не используй инструменты, консоль, '
        'поиск или файловую систему. Ответь только одним JSON без вступления и отчётов.\n'+prompt)))
    reply=call(3,'session/prompt',sessionId=session['sessionId'],prompt=payload)
    if reply.get('stopReason')!='end_turn':
        reason=reply.get('stopReason')
        hint={'cancelled':'сеанс прерван','max_tokens':'достигнут лимит ответа',
              'max_turn_requests':'исчерпан лимит запросов','refusal':'отказ'}.get(reason,'неполный ответ')
        raise ValueError('Grok не закончил ответ ('+hint+'). Результат не принят.')
    return parse(''.join(chunks))


def request(d,files,prompt,cfg):
    if not authenticated():
        raise ValueError('Войдите в Grok Build через Grok-Login.cmd.')
    cmd=[str(EXE),'--no-auto-update','--model',MODEL,'--no-memory','--no-subagents','--disable-web-search',
         '--permission-mode','dontAsk','--tools','none','agent','stdio']
    with subprocess.Popen(cmd,cwd=d,env=environment(),stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL,creationflags=HIDE) as p:
        timer=threading.Timer(min(900,2*cfg['timeout_seconds']),p.kill)
        timer.start()
        try:
            return conversation(p,d,files,prompt)
        finally:
            timer.cancel()
            try:
                p.stdin.close()
                p.wait(2)
            except (OSError,subprocess.TimeoutExpired):
                p.kill()
                p.wait()
