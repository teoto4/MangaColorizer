"""On-demand local page editor. Only named files in Result are available."""
import hashlib
import io
import threading
import json
from pathlib import Path
import secrets
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from urllib.parse import urlsplit,unquote
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cv2
import numpy as np
from PIL import Image
from layout import layout

ROOT=Path(__file__).resolve().parents[1]

def frames(g):
    boxes=layout(g)[0]
    if not boxes or sum((x2-x)*(y2-y) for x,y,x2,y2 in boxes)<g.size*.5:
        boxes.append([0,0,g.shape[1],g.shape[0]])
    return sorted(boxes,key=lambda box:(round(box[1]/max(1,g.shape[0]) * 15),-box[0]))

def mapping(rgb,boxes):
    import semantic as s
    g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    rects,_=s.rects_for(g,list(boxes))
    labels=np.zeros_like(g)
    names={}
    numbers={}
    net=s.session('skin',True)
    kinds={1:'Кожа',2:'Лицо',3:'Волосы',4:'Глаза',10:'Одежда',11:'Аксессуар'}
    for rect in sorted(rects,key=s.area,reverse=True):
        idx=s.panel_for(rect,boxes)+1
        numbers[idx]=numbers.get(idx,0)+1
        region=s.crop(labels,rect)
        mask=s.segment(net,s.crop(rgb,rect))
        mask[mask==5]=4
        for part,label in kinds.items():
            pixels=mask==part
            if pixels.sum()<35:continue
            val=len(names)+1
            region[pixels]=val
            names[val]=f'F{idx:02}-P{numbers[idx]:02}-{part:02} · {label}'
    return labels,{int(k):names[int(k)] for k in np.unique(labels) if k}

def png(arr):
    buf=io.BytesIO()
    Image.fromarray(arr).save(buf,format='PNG')
    return buf.getvalue()


def graph_mapping(graph,labels):
    frames={p['id']:p['reading_order'] for p in graph['panels']}
    owners={p['id']:p['guide_key'] for p in graph['appearances']}
    name={'skin':'Кожа','hair':'Волосы','cloth':'Одежда','object':'Предмет','accessory':'Аксессуар'}
    rows=sorted(graph['regions'],key=lambda r:(not r['owner'], -r['pixels']))[:255]
    codes={}
    details={}
    table=np.zeros(max(1,int(labels.max())+1),'uint8')
    for i,region in enumerate(rows,1):
        table[region['label']]=i
        owner=owners.get(region['owner'],'не определён')
        codes[i]=f"F{frames[region['panel']]:02}-R{i:03} · {name[region['material']]} · владелец: {owner}"
        if 'owner_revision' in region and region['material'] in ('skin','hair','cloth'):
            details[i]=dict(id=region['id'],owner=region['owner'],revision=region['owner_revision'],
                            choices={a['id']:a['guide_key'] for a in graph['appearances']
                                     if a['panel']==region['panel']})
    return table[labels],codes,details

def serve(folder,launch=True):
    folder=folder.resolve()
    cfg=json.loads((ROOT/'Config/settings.json').read_text('utf-8-sig'))
    personal=cfg.get('personal_guidance',True) is True
    files=sorted((f for f in folder.rglob('*') if f.is_file() and f.suffix.lower() in ('.png','.jpg','.jpeg')
                  and f.resolve().is_relative_to(folder)),key=lambda f:f.stat().st_mtime,reverse=True)
    if not files:
        print('Сначала раскрасьте хотя бы одну страницу через Start.cmd.')
        return 1
    token='/'+secrets.token_urlsafe(24)+'/'
    cache={}
    lock=Lock()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def send(self,data,kind='application/json',code=200,extra=None):
            if kind=='application/json':data=json.dumps(data,ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header('Content-Type',kind)
            for name,value in (extra or {}).items():self.send_header(name,value)
            self.send_header('Cache-Control','no-store')
            self.send_header('Referrer-Policy','no-referrer')
            self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
            self.send_header('Content-Length',str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        def handle_request(self,write=False):
            path=urlsplit(self.path).path
            if not path.startswith(token) or self.headers.get('Host')!=host:
                return self.send({},code=404)
            key=path[len(token):]
            if write and (self.headers.get('Origin')!='http://'+host or self.headers.get('X-Editor')!='1'):
                return self.send({},code=403)
            if not write:
                if not key:return self.send((ROOT/'engine/editor.html').read_bytes(),'text/html; charset=utf-8')
                if key=='pages':return self.send([str(f.relative_to(folder)) for f in files])
                if key=='settings':return self.send(dict(personal=personal))
            if write and key=='close':
                self.send({})
                threading.Thread(target=self.server.shutdown,daemon=True).start()
                return
            if key.count('/')!=1:return self.send({},code=404)
            op,n=key.split('/')
            if write and not personal and op in ('anchor','graph-owner'):
                # On Windows, closing over an unread request body can reset the
                # connection before the client receives the 409. Discard only
                # bounded local control messages. Never decode or store them.
                length=int(self.headers.get('Content-Length','0'))
                if 0<length<=4096:
                    self.connection.settimeout(4)
                    self.rfile.read(length)
                return self.send({'error':'Память отключена. Можно сохранить отдельную копию.'},code=409)
            if not n.isdecimal() or int(n)>=len(files):return self.send({},code=404)
            file=files[int(n)]
            if not file.resolve().is_relative_to(folder):return self.send({},code=403)
            if cache.get('file')!=file:
                cache.clear()
                with Image.open(file) as im:rgb=np.array(im.convert('RGB'))
                import repair
                context=repair.context(file,folder,rgb,personal=personal)
                graph=context[1].get('_understanding')
                boxes=[p['rect'] for p in graph[0]['panels']] if graph else frames(context[0])
                cache.update(file=file,rgb=rgb,boxes=boxes,context=context)
            rgb=cache['rgb']
            if write:
                import repair
                if 'context' not in cache:cache['context']=repair.context(file,folder,rgb,personal=personal)
                gray,job=cache['context']
                if op=='graph-owner' and job.get('_understanding'):
                    from mip.understanding import decisions,owner_decision
                    length=int(self.headers['Content-Length'])
                    if not 0<length<4096:return self.send({},code=400)
                    form=json.loads(self.rfile.read(length))
                    graph,labels=job['_understanding']
                    try:
                        owner_decision(ROOT,job,graph,form['id'],form.get('owner'),form['revision'])
                    except ValueError as exc:
                        return self.send({'error':str(exc)},code=409)
                    job['_understanding']=decisions(ROOT,job,graph),labels
                    cache.pop('graph-map',None)
                    return self.send({})
                if op=='repair':
                    length=int(self.headers['Content-Length'])
                    if length!=gray.size*4:return self.send({},code=400)
                    rgba=np.frombuffer(self.rfile.read(length),dtype='uint8').reshape((*gray.shape,4))
                    attempt=int(self.headers.get('X-Attempt','0'))%100
                    try:
                        raw=self.headers.get('X-Guide','%7B%7D')
                        if len(raw)>2048:raise ValueError('Слишком длинная подсказка.')
                        guide=json.loads(unquote(raw))
                        result,meta=repair.suggest(gray,rgba[:,:,:3].copy(),rgba[:,:,3]>0,cache['boxes'],job,attempt,guide)
                    except ValueError as exc:
                        return self.send({'error':str(exc)},code=422)
                    import object_mask as om
                    changed=np.any(result!=rgba[:,:,:3],axis=2)
                    label=meta.get('kind') or om.kind(meta.get('object',''))
                    if not label and '_labels' in job:label=om.classify(job['_labels'],changed)
                    part=meta.get('part',{}).get('profile','')
                    # Do not train the general skin palette on nail or other accent colours.
                    if part in ('nail','detail'):label=0
                    previews=cache.setdefault('previews',{})
                    preview=secrets.token_hex(8)
                    if len(previews)>=40:previews.pop(next(iter(previews)))
                    previews[preview]=(label,np.packbits(changed))
                    return self.send(result.tobytes(),'application/octet-stream',extra={
                        'X-Preview':preview,'X-Route':meta.get('donor','model'),
                        'X-Selection':'garment' if meta.get('route')=='garment' else part,
                        'X-Changed':str(int(changed.sum()))})
                if op=='anchor':
                    if not job:return self.send({'error':'Не удалось проверить оригинал в Input. Верните его в папку.'},code=409)
                    dest=ROOT/'Logs'/'anchors'/(job['source_hash']+'.png')
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    if self.headers.get('X-Pin')=='off':
                        if dest.exists():dest.rename(dest.with_suffix('.'+secrets.token_hex(8)+'.bak'))
                        return self.send({'active':False})
                    if self.headers.get('X-Pin')!='on':return self.send({},code=400)
                    temp=dest.with_suffix('.'+secrets.token_hex(8)+'.tmp')
                    temp.write_bytes(png(rgb))
                    if dest.exists():dest.rename(dest.with_suffix('.'+secrets.token_hex(8)+'.bak'))
                    temp.replace(dest)
                    return self.send({'active':True})
                if op!='save':return self.send({},code=404)
                length=int(self.headers['Content-Length'])
                if length<1 or length>rgb.size*2+65536:raise ValueError('Размер файла')
                im=Image.open(io.BytesIO(self.rfile.read(length)))
                if im.format!='PNG' or im.size!=rgb.shape[1::-1]:raise ValueError('Размер страницы')
                pixels=np.array(im.convert('RGB'))
                ink=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)<=32
                pixels[ink]=rgb[ink]
                data=png(pixels)
                for k in range(1,10000):
                    dest=file.with_name(f'{file.stem} - fix {k:02}.png')
                    try:
                        with dest.open('xb') as f:f.write(data)
                    except FileExistsError:continue
                    files.append(dest)
                    print('Сохранено',dest,flush=True)
                    if not personal:
                        return self.send({'name':str(dest.relative_to(folder)),'learned':0,
                                          'warning':'Копия сохранена без записи в память Fix.'})
                    try:
                        audit=ROOT/'Logs'/'fixes'
                        audit.mkdir(parents=True,exist_ok=True)
                        record=dict(source=str(file.relative_to(folder)),output=str(dest.relative_to(folder)),
                                    parent_job=job.get('output_hash'),
                                    source_rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                                    output_sha256=hashlib.sha256(data).hexdigest(),
                                    changed=int(np.any(rgb!=pixels,axis=2).sum()),frames=cache['boxes'])
                        with (audit/(secrets.token_hex(12)+'.json')).open('x',encoding='utf8') as f:
                            json.dump(record,f,ensure_ascii=False,indent=2)
                    except OSError as e:
                        print('Не удалось записать журнал',e,flush=True)
                    learned=0
                    warning=''
                    if self.headers.get('X-Remember')=='yes' and job:
                        try:
                            import lessons
                            entries=[]
                            covered=np.zeros_like(gray,bool)
                            for key in self.headers.get('X-Examples','').split(',')[-40:]:
                                row=cache.get('previews',{}).get(key)
                                if row:
                                    label,bits=row
                                    region=np.unpackbits(bits,count=gray.size).reshape(gray.shape).astype(bool)
                                    entries.append((label,region))
                                    covered|=region
                            if '_labels' in job:
                                manual=np.any(rgb!=pixels,axis=2)&~covered
                                for cls in (1,2,3):
                                    region=manual&(job['_labels']==cls)
                                    if region.sum()>=48:entries.append((cls,region))
                            learned=lessons.learn(job,gray,rgb,pixels,hashlib.sha256(data).hexdigest(),entries)
                        except Exception as exc:
                            print('Память Fix',exc,flush=True)
                            warning='Ошибка записи памяти'
                    return self.send({'name':str(dest.relative_to(folder)),'learned':learned,'warning':warning})
                raise ValueError('Нужно новое имя файла')
            if op=='page':return self.send(png(rgb),'image/png')
            if op=='frames':return self.send(cache['boxes'])
            if op in ('graph-parts','graph-mask'):
                evidence=cache['context'][1].get('_understanding')
                if evidence is None:
                    return self.send({'codes':{},'details':{}}) if op=='graph-parts' else self.send({},code=404)
                if 'graph-map' not in cache:cache['graph-map']=graph_mapping(*evidence)
                m,names,details=cache['graph-map']
                return self.send(dict(codes=names,details=details)) if op=='graph-parts' else self.send(png(m),'image/png')
            if op in ('parts','mask'):
                if 'map' not in cache:cache['map']=mapping(rgb,cache['boxes'])
                m,names=cache['map']
                if op=='parts':return self.send(names)
                return self.send(png(m),'image/png')
            return self.send({},code=404)
        def respond(self,write):
            try:
                with lock:self.handle_request(write)
            except (ConnectionError,BrokenPipeError):pass
            except Exception as e:
                print(e,flush=True)
                self.send({'error':'Не удалось выполнить операцию. Подробности в окне Fix.'},code=400)
        def do_GET(self):self.respond(False)
        def do_POST(self):self.respond(True)
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        host='127.0.0.1:'+str(server.server_port)
        url='http://'+host+token
        print(url,flush=True)
        if launch:webbrowser.open(url)
        print('Закройте это окно после редактирования.',flush=True)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
    return 0

if __name__=='__main__':
    sys.exit(serve(ROOT/'Result'))
