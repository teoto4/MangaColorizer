"""Local desktop entry point for previously published reading pairs."""
from html import escape
from pathlib import Path
import hashlib
import threading
import webbrowser
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import moss_shelf
import fix_studio
import book_pairs as bp
from mip.cloth_book import ensure


class Library:
    def __init__(self):
        self.lock=threading.Lock()
        self.studios={}
        self.paths={}

    def index(self):
        cards=[]
        for base in sorted((bp.ROOT/'Result/Books').glob('*'),key=lambda p:p.name.casefold()):
            try:
                if not base.is_dir() or base!=bp.folder(base.name):
                    continue
                count=len(bp.catalog(base))
            except (OSError,ValueError,TypeError,KeyError):
                continue
            if count:
                key=hashlib.sha256(base.name.encode()).hexdigest()[:20]
                self.paths[key]=base
                cards.append(f'<a href="b/{key}/"><strong>{escape(base.name)}</strong>'
                             f'<small>{count} стр. &nbsp; ↗</small></a>')
        return ("""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Manga Fix · Библиотека</title>
<style>
*{box-sizing:border-box}body{color-scheme:dark;margin:auto;max-width:820px;padding:8vh 22px 4vh;
    font:16px/1.5 system-ui;background:#131417;color:#f5f2ee}h1{font-size:clamp(34px,6vw,52px);
    line-height:1.1;letter-spacing:-.04em;margin:10px 0}
span{color:#93dcce;font-size:12px;letter-spacing:.14em;font-weight:650}
p,small{color:#b9bbc6}section{margin:28px 0 34px}
a{display:flex;align-items:center;justify-content:space-between;gap:14px;
   text-decoration:none;color:inherit;background:#202126;padding:20px 24px;
   border-radius:14px;border:1px solid #393a43;margin-bottom:12px;overflow-wrap:anywhere}
a:hover,a:focus-visible{background:#29272a;border-color:#ffc39a}
a small{color:#ffc39a;white-space:nowrap}strong{font-size:19px}
</style><main><span>MANGACOLORIZER &nbsp; / &nbsp; FIX 3.0</span><h1>Выберите книгу</h1>
<p>Сравните Original и Remake. Опишите, что исправить, и проверьте маску перед сохранением.</p>
<section>"""+(''.join(cards) or '<p>Сначала соберите обе версии в MangaColorizer.</p>')+
"""</section><small>Книги из Result / Books. Просмотр работает на этом компьютере.
В онлайн-режиме запрос и изображения отправляются только при запуске предпросмотра.
Изменения сохраняются в Fixed.</small></main></html>""").encode()

    def handle(self,route,req):
        if not route and req is None:
            with self.lock:
                return self.index(),'text/html; charset=utf-8'
        prefix,key,rest=route.split('/',2)
        with self.lock:
            ensure(prefix=='b' and key in self.paths,'Откройте книгу через библиотеку.')
            base=self.paths[key]
            if key not in self.studios or (not rest and req is None and
                    len(self.studios[key].pages)!=len(bp.catalog(base))):
                self.studios[key]=fix_studio.Studio(base)
            studio=self.studios[key]
        return studio.handle(rest,req)


def main():
    fix_studio.cv2.setNumThreads(3)
    http,url=moss_shelf.server(None,standalone=Library())
    print('Manga Fix · Библиотека\n'+url,flush=True)
    print('Оставьте окно открытым во время работы. Для выхода нажмите Ctrl+C.')
    try:
        if '--no-browser' not in sys.argv:
            webbrowser.open(url)
        http.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        http.server_close()


if __name__=='__main__':
    main()
