"""Local command and launcher. Translation is an explicit action, independent of color."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import re
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"engine"), str(ROOT/"tools")]
from mip import translation_align as align
from mip import translation_job as job
from mip import translation_models as models
from mip import translation_scan as scan
from mip.translation_export import publish
from mip.translation_groups import grouped
from mip.runtime import digest, local


def restore(root):
    """Only invoked explicitly. No scans, book names or transcripts leave this machine."""
    from urllib.request import urlopen
    from urllib.parse import urlparse
    directory = local(root, Path("models/translation"))
    directory.mkdir(exist_ok=True, parents=True)
    for spec in models.settings(root)["assets"]:
        url = urlparse(spec["url"])
        if (url.scheme!="https" or url.hostname not in {"huggingface.co","raw.githubusercontent.com"}
                or "/"+spec["revision"]+"/" not in url.path or url.query):
            raise ValueError("Непроверенный источник")
        path = local(directory,Path(spec["path"]))
        if path.exists():
            if digest(path)!=spec["sha256"]:
                raise ValueError(f"Файл изменён, не заменяю {path.name}")
            continue
        print("Получаю",path.name, flush=True)
        partial = directory/(uuid.uuid4().hex+".part")
        with urlopen(spec["url"],timeout=120) as src, partial.open("xb") as out:
            while chunk:=src.read(1024*1024):
                if out.tell()+len(chunk)>spec["size"]:
                    raise ValueError("Превышен размер файла")
                out.write(chunk)
        if partial.stat().st_size!=spec["size"] or digest(partial)!=spec["sha256"]:
            raise ValueError(f"Проверка не пройдена {path.name}")
        if path.exists():
            raise FileExistsError(path)
        partial.rename(path)
    models.assets(root)
    models.assets(root,True)
    print("Файлы перевода проверены. Qwen3.5 и llama.cpp берутся из Character Studio.")


def natural(path):
    return [int(x) if x.isdecimal() else x.casefold() for x in re.split(r"(\d+)",path.name)]


def images(book):
    files = sorted((p for p in book.iterdir() if p.is_file() and
                    p.suffix.lower() in {".jpg",".jpeg",".png",".webp"}), key=natural)
    return [local(book,p) for p in files]


def choose(files, selection):
    if not selection:
        return list(enumerate(files,1))
    out = set()
    for part in selection.split(","):
        if not re.fullmatch(r"\d+(-\d+)?",part):
            raise ValueError("Укажите номера, например 1,3-5")
        a,*b=map(int,part.split("-"))
        end=b[0] if b else a
        if not 1<=a<=end<=len(files):
            raise ValueError("Страницы вне диапазона")
        out.update(range(a,end+1))
    return [(n,files[n-1]) for n in sorted(out)]


def recognize(root,files,config,cache,report=print):
    from contextlib import nullcontext
    assets = models.assets(root)
    scanner=scan.Scanner(root,assets)
    stamp=dict(scanner=scan.SCANNER,panels=scan.PANELS,
               files={x["path"]:x["sha256"] for x in config["assets"] if x["path"] in assets})
    scans=[]
    for number,path in files:
        report("OCR",number,path.name)
        sha=digest(path)
        data=cache.get("scan",[stamp,sha],lambda:scanner.scan(scan.image(path)))
        scans.append((number,path,dict(data,sha=sha)))
    del scanner
    pages=[]
    reader=models.worker(root,"vision") if config["reader"]=="auto" else nullcontext((None,{}))
    with reader as (run,vision):
        for number,path,lines in scans:
            rgb=scan.image(path)
            if digest(path)!=lines["sha"]:
                raise ValueError("Обновился исходник")
            transcript,cue={},""
            if run:
                report("Чтение сцены",number)
                try:
                    transcript=cache.get("read",[vision,align.VISION,lines["sha"]],
                                         lambda:align.transcribe(run,rgb))
                except (ValueError,TypeError):
                    report("Чтение по OCR без второй расшифровки",number)
                groups,_=grouped(lines,rgb)
                known=[a["text"] for a in groups]
                try:
                    cue=cache.get("cue",["cue/1",vision,lines["sha"],known],
                                  lambda:align.vision_cue(run,rgb,known))
                except (ValueError,TypeError,KeyError):
                    report("Недостаточно данных о говорящих",number)
            p=align.combine(lines,rgb,transcript,number,direction=config["direction"])
            p.update(cue=cue,file=path.name)
            pages.append(p)
    return pages,dict(ocr=stamp,vision=vision)


def run_book(root,book,selection,target,config,report=print):
    folder=local(root/"input/translate",book)
    files=choose(images(folder),selection)
    if not files or target not in {"ru","en"}:
        raise ValueError("Проверьте папку и язык перевода")
    if (config["reader"] not in {"auto","ocr"} or config["translator"] not in {"dual","qwen"}
            or config["direction"] not in {"auto","rtl","ltr"}):
        raise ValueError("Проверьте режим в Config/translation.json")
    cache=job.Cache(local(root,Path("Logs/translation-cache")))
    pages,recipe=recognize(root,files,config,cache,report)
    recipe.update(job.translate(root,[pages],target,cache,dual=config["translator"]=="dual",report=report))
    recipe["proof"]=job.proofread(root,[pages],target,cache,report)
    recipe.update(options=config,source={p.name:digest(p) for p in
                    [Path(__file__),root/"tools/translation.html",*sorted((root/"engine/mip").glob("translation_*.py"))]})
    dest=root/"Result/Translation"/folder.name/(datetime.now().strftime("%Y%m%d-%H%M%S")+"-"+target+"-"+uuid.uuid4().hex[:6])
    report("Сборка",len(pages))
    return publish(root,folder,pages,target,recipe,dest)


def main():
    parser=argparse.ArgumentParser(description="Перевод манги в отдельную папку")
    parser.add_argument("--book",help="Имя папки в input/translate")
    parser.add_argument("--pages",help="Номера со страницы 1, например 1,3-5")
    parser.add_argument("--target",choices=("ru","en"))
    parser.add_argument("--restore",action="store_true",help="Загрузить недостающие веса перевода")
    parser.add_argument("--no-open",action="store_true")
    args=parser.parse_args()
    if args.restore:
        restore(ROOT)
        return
    config=models.settings(ROOT)
    base=local(ROOT,Path("input/translate"))
    if not base.is_dir():
        raise ValueError("Поместите главы в папки внутри input/translate")
    books=sorted((local(base,b) for b in base.iterdir() if b.is_dir() and images(local(base,b))),key=natural)
    if args.book:
        book=next((x for x in books if x.name.casefold()==args.book.casefold()),None)
        if not book:
            raise ValueError("Не вижу такой главы в input/translate")
        target=args.target or config["default_target"]
    else:
        print("\n  ПЕРЕВОД МАНГИ    ·    Локальный режим\n")
        for i,b in enumerate(books,1):
            print(f"  {i:>2}   {b.name}   ·   стр. {len(images(b))}")
        if not books:
            raise ValueError("Создайте папку главы в input/translate")
        selected=input("\nГлава  ·  0 — выход  > ").strip()
        if selected in ("","0"):
            return
        if not selected.isdecimal() or not 1<=int(selected)<=len(books):
            raise ValueError("Нет такого номера")
        book=books[int(selected)-1]
        answer=args.target or input("1 — Русский    2 — English    0 — Выход    Enter — "+config["default_target"]+"  > ").strip()
        if answer=="0":
            return
        target={"1":"ru","2":"en","":config["default_target"]}.get(answer,answer)
    out=run_book(ROOT,book,args.pages,target,config,lambda *a:print(*a,flush=True))
    print("Готово",out)
    if not args.no_open:
        os.startfile(str(out))


if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Остановлено. Промежуточные расчёты сохранены.")
        sys.exit(130)
    except (ValueError,OSError,RuntimeError) as exc:
        print("Перевод остановлен.",exc)
        sys.exit(1)
