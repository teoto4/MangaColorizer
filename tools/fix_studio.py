"""Local reading-pair editor. A proposal is never a commit."""
import argparse
import json
from pathlib import Path
import re
import secrets
import sys
import threading
import webbrowser

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]
import book_pairs as bp
import ai_memory
import manga_ai as ai
from mip.cloth_book import child, ensure
from mip import fix_local
from story_release import exclusive, lock


class Studio:
    def __init__(self, base):
        self.base = base
        self.pages = bp.catalog(base)
        ensure(self.pages, 'В книге нет готовых пар.')
        self.recurring = fix_local.recurring_palette(self.pages)
        self.busy = threading.Lock()
        self.pending = {}

    def page(self, index, view):
        ensure(type(index) is int and 0<=index<len(self.pages) and view in bp.VIEWS,
               'Неверная версия или страница.')
        item = self.pages[index]
        ensure(bp.read_page(self.base,item['name'])==item, 'Описание изменилось. Откройте книгу заново.')
        return item

    def files(self, item, view):
        name = item['name']
        source = child(child(self.base,view),name+'.png')
        work = child(child(child(self.base,'Fixed'),view),name+'.png')
        store = child(child(child(self.base,'.history'),view),name)
        return source,work,store

    def revision(self, item, view, key):
        ensure(re.fullmatch('[a-f0-9]{64}',key), 'Неверная версия.')
        source,_,store = self.files(item, view)
        if key == item[view]:
            data = source.read_bytes()
            previous = None
        else:
            rec = json.loads(child(store,key+'.json').read_bytes())
            ensure(rec['base']==item[view] and rec['after']==key and rec['page']==item['name']
                   and rec['view']==view, 'История не относится к этой странице.')
            data = child(store,key+'.png').read_bytes()
            previous = rec['before']
        ensure(bp.sha(data)==key, 'Изменился файл в истории.')
        return data, previous

    def current(self, item, view):
        source,work,store = self.files(item,view)
        ensure(bp.digest(source)==item[view], 'Изменилась базовая страница.')
        key = bp.digest(work) if work.exists() else item[view]
        try:
            data, parent = self.revision(item,view,key)
        except FileNotFoundError as e:
            raise ValueError('Копия изменена вне Fix. Она останется нетронутой.') from e
        return key, data, parent

    def contexts(self, index):
        center = self.pages[index]['scan']['position']
        nearby = [(p['scan']['position']-center,p['context']) for p in
                sorted(self.pages,key=lambda p:abs(p['scan']['position']-center))
                if abs(p['scan']['position']-center)<=2]
        if not nearby[0][1].get('palette') and self.recurring:
            ctx = dict(nearby[0][1],palette='. '.join(self.recurring)+'.',inferred=self.recurring)
            nearby[0] = (0,ctx)
        return nearby

    def protection(self, item):
        data = child(child(self.base,'.pages'),item['name']+'.png').read_bytes()
        ensure(bp.sha(data)==item['guard'], 'Изменилась маска текста.')
        return bp.pixels(data,'L',item['scan']['size'])>0

    def preview(self, req):
        return self._preview(req, None)

    def preview_local(self, req, pixels, mask):
        """Preview a reviewed local patch using the editor's normal checks and undo.

        Python only. The HTTP handler accepts neither caller-supplied pixels nor masks.
        """
        ensure(isinstance(pixels, np.ndarray) and isinstance(mask, np.ndarray),
               'Нужны изображение и маска.')
        note = req.get('text')
        ensure(isinstance(note, str) and 0 < len(note.strip()) <= 560,
               'Опишите локальную правку.')
        return self._preview(req, (pixels.copy(), mask.copy()))

    def _preview(self, req, prepared):
        i,v = req['index'],req['view']
        item = self.page(i,v)
        ensure(not item['cover'], 'Цветной исходник сохранён. Правки к обложке отключены.')
        key,data,_ = self.current(item,v)
        ensure(req['before']==key,'Страница уже изменилась. Обновите просмотр.')
        rgb = bp.pixels(data,'RGB',item['scan']['size'])
        protected = self.protection(item)
        contexts = self.contexts(i)
        if prepared is None and ('rectangle' in req or 'patch_mode' in req):
            from ai_patch import preview as patch_preview
            out,mask,meta=patch_preview(self,item,req,rgb,protected)
        elif prepared is None:
            options = {}
            if 'provider' in req:
                from ai_fix import advice
                options['advice'] = advice(self,item,req,rgb,protected)
            out,mask,meta = fix_local.propose(rgb,protected,item['panels'],contexts,req['text'],
                                             req.get('point'),req.get('strength',1),req.get('exclude'),
                                             **options)
        else:
            out,mask = prepared
            meta = dict(version=fix_local.VERSION, request=req['text'], kind='reviewed-local',
                        mask_pixels=int(mask.sum()) if mask.dtype == np.bool_ else 0)
        ensure(out.shape == rgb.shape and out.dtype == rgb.dtype and mask.shape == protected.shape and
               mask.dtype==np.bool_ and not np.any(mask&protected),'Некорректная маска.')
        changed = (out!=rgb).any(axis=2)
        ensure(changed.any() and not (changed&~mask).any(), 'Изменение вышло за границу маски.')
        if prepared is not None:
            ink = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) <= 36
            ensure(not (changed & ink).any(), 'Локальная правка затрагивает тёмный штрих.')
            meta['changed'] = int(changed.sum())
        overlay = rgb.copy()
        overlay[mask] = np.rint(.34*rgb[mask]+[15,150,108]).astype('uint8')
        token = secrets.token_hex(18)
        png = bp._png(out)
        binary = bp._png(mask.astype('uint8')*255)
        bbox = list(cv2.boundingRect(mask.astype('uint8')))
        details = dict(page=item['name'], view=v, base=item[v], before=key,
                       after=bp.sha(png), mask=bp.sha(binary), protected=item['guard'],
                       context=bp.sha(bp.serialize(contexts)), bbox=bbox,
                       outside=int((changed&~mask).sum()), meta=meta)
        if len(self.pending)>=4:
            self.pending.pop(next(iter(self.pending)))
        self.pending[token] = (i,v,png,binary,bp._png(overlay),details)
        return dict(token=token, before=key, after=details['after'], bbox=bbox, **meta)

    def commit(self, req):
        token = req['token']
        ensure(token in self.pending, 'Сначала получите свежий предпросмотр.')
        i,v,png,mask,_,info = self.pending[token]
        ensure(i==req['index'] and v==req['view'] and req['before']==info['before'],
               'Выбрана другая страница или версия.')
        item = self.page(i,v)
        _,work,store = self.files(item,v)
        store.mkdir(exist_ok=True,parents=True)
        with lock(store):
            current,data,_ = self.current(item,v)
            ensure(current==info['before'],'Устаревший предпросмотр. Сравните с последней версией.')
            self.protection(item)
            pin=req.get('pin_color',False)
            ensure(type(pin) is bool,'Выберите, закрепить ли цвет.')
            meta=info['meta']
            if 'swatch_revision' in meta:
                from mip.runtime import fingerprint
                from mip.fix_patch import pinned_colors
                pins=ai_memory.swatches(ai_memory.snapshot(self.base,self.pages))
                ensure(fingerprint(pins)==meta['swatch_revision'],
                       'Палитра книги изменилась. Обновите предпросмотр.')
                if pin:
                    ensure(meta['strength']==1 and meta['owner'].strip().casefold() not in ('scene','unknown','')
                           and meta['part'].strip(),'Нужны герой, деталь и полная сила цвета.')
                    ensure(not pinned_colors(meta,pins)-{meta['color']},
                           'Для этой вещи закреплён другой цвет. Сохраните локально без галочки.')
                info=dict(info,meta=dict(meta,palette_lock=pin))
            else:
                ensure(not pin,'Закрепление доступно при правке рамкой.')
            key = info['after']
            ensure(key==bp.sha(png) and bp.sha(mask)==info['mask'],'Изменились данные черновика.')
            exclusive(child(store,key+'.png'),png)
            exclusive(child(store,key+'-mask.png'),mask)
            path = child(store,key+'.json')
            if path.exists():
                existing = json.loads(path.read_bytes())
                ensure(existing['meta'].get('palette_lock',False)==pin,
                       'У этой копии уже есть другое решение по палитре. Выберите другой оттенок или прежний режим.')
                ensure(existing['before']==current and existing['base']==info['base']
                       and existing['mask']==info['mask'], 'Такая версия уже есть в другой ветке.')
            else:
                exclusive(path,bp.serialize(info))
            work.parent.mkdir(parents=True,exist_ok=True)
            bp.atomic(work,png)
            self.pending.pop(token)
        warning=ai_memory.remember(self.base)
        return dict(key=key, undo=True, **({'warning':warning} if warning else {}))

    def undo(self, req):
        v = req['view']
        item = self.page(req['index'],v)
        _,work,store = self.files(item,v)
        ensure(store.is_dir(),'Нет сохранённых правок.')
        with lock(store):
            key,_,parent = self.current(item,v)
            ensure(key==req['before'] and parent, 'Версия изменилась или отменять нечего.')
            data,previous = self.revision(item,v,parent)
            bp.atomic(work,data)
        warning=ai_memory.remember(self.base)
        return dict(key=parent,undo=bool(previous),**({'warning':warning} if warning else {}))

    def handle(self, route, req):
        if req is not None:
            ensure(self.busy.acquire(blocking=False), 'Идёт обработка другой правки.')
            try:
                ensure(route in ('preview','commit','undo'), 'Неизвестная команда.')
                if route=='preview':
                    ai.check_provider(req.get('provider'))
                return getattr(self,route)(req),'application/json'
            finally:
                self.busy.release()
        if route=='provider':
            return ai.status(),'application/json'
        if route=='memory':
            return ai_memory.snapshot(self.base,self.pages),'application/json'
        if route=='icon.svg':
            return (b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
                    b'<rect width="32" height="32" rx="8" fill="#242d34"/>'
                    b'<path d="M6 24V8l10 11 10-11v16" fill="none" stroke="#70ebc8" stroke-width="4"/>'
                    b'</svg>','image/svg+xml')
        if not route:
            html=bp.reader_html(self.base,self.pages)
            html=html.replace(b'<!--FIX_ICON-->',b'<link rel="icon" href="icon.svg">',1)
            return html.replace(b'/*PATCH_SERVER*/false',b'true',1),'text/html; charset=utf-8'
        if route.startswith('draft/'):
            _,token,which = route.split('/')
            ensure(token in self.pending and which in ('after','overlay'), 'Эскиз устарел.')
            return self.pending[token][2 if which=='after' else 4],'image/png'
        op,index,view = route.split('/')
        p = self.page(int(index),view)
        if op=='base':
            return self.revision(p,view,p[view])[0],'image/png'
        key,data,parent = self.current(p,view)
        if op=='state':
            return dict(key=key,undo=bool(parent)),'application/json'
        ensure(op=='image','Нет такого варианта.')
        return data,'image/png'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--no-browser',action='store_true')
    args = parser.parse_args()
    base = args.directory.resolve()
    ensure(base==bp.folder(base.name),'Выберите готовую папку книги внутри Result/Books.')
    cv2.setNumThreads(3)
    import moss_shelf
    http,url = moss_shelf.server(None, standalone=Studio(base))
    print('Fix 3.0 · '+base.name+'\n'+url,flush=True)
    try:
        if not args.no_browser:
            webbrowser.open(url)
        http.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        http.server_close()


if __name__=='__main__':
    main()
