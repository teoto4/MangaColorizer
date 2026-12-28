"""Read-only comparison of Original with the accepted native RAW and local model receipts."""
from pathlib import Path
import numpy as np
from PIL import Image

import moss_editions as ed
from mip.cloth_book import child, ensure, route, variants
from mip.runtime import digest, fingerprint, local
from moss_author_set import entry, read


def recipe(root, adapter, setup, native, expected):
    """Match the actual loaded adapter and MOSS manifest, independent of the book schema."""
    receipt=native["receipt"]
    memory=receipt["memory"]
    profile=read(adapter/"author.json")
    proof=profile["proof"]
    ensure(setup["proof"]==proof and
           digest(child(adapter,proof["file"]))==proof["sha256"]==expected and
           setup["strength"]==profile["strength"]==memory["author_scale"]==1.0 and
           memory["author_layers"]==profile["layers"]>0,
           "Параметры Fan не совпали с установленным профилем.")
    ensure(receipt["manifest"]==native["weights"]["model"]==digest(root/"Config/moss-probe.json")
           and native["padding"]=="edge-right-bottom",
           "Не совпали сведения о модели MOSS или входном скане.")
    return dict(adapter=expected,step=proof["step"],scale=memory["author_scale"],
                layers=memory["author_layers"],model=receipt["manifest"],seed=receipt["seed"],
                sampler=receipt["sampler"],steps=receipt["steps"],cfg=receipt["cfg"],
                padded=native["padded"],prompt=receipt["text"]["sha256"])


def check_padding(run,accepted,native):
    # The receipt refers to the extended grid. Compare pixels after cropping, never resize.
    padded=child(run,"padded")
    if not padded.exists():
        return False
    scan,raw=child(padded,"scan.png"),child(padded,"raw.png")
    h=native["receipt"]
    ensure(digest(scan)==h["source"] and digest(raw)==h["sha256"],
           "Изменились файлы рабочего поля MOSS.")
    w,height=native["size"]
    pw,ph=native["padded"]
    ensure(0<=pw-w<16 and 0<=ph-height<16,"Недопустимый размер полей.")
    with Image.open(scan) as extended,Image.open(ed.checked(accepted["scan"],ed.ROOT/"Logs")) as source:
        ensure(extended.size==(pw,ph) and np.array_equal(np.asarray(extended),
               np.pad(np.asarray(source),((0,ph-height),(0,pw-w)),mode="edge")),
               "Поле входа не совпало со сканом.")
    with Image.open(raw) as extended,Image.open(ed.checked(accepted["raw"],run)) as out:
        ensure(extended.size==(pw,ph) and np.array_equal(np.asarray(extended)[:height,:w],np.asarray(out)),
               "RAW отличается после снятия полей.")
    return True


def verify(book,rows,i,path,*,audit_job=None):
    """The web handler takes a session index only. Isolated checks may use a separate job."""
    root=ed.ROOT
    ensure(type(i) is int and 0<=i<len(rows),"Неверный номер страницы.")
    page=rows[i]
    scan=page["scan"]
    src=child(child(root/"input",book),Path(scan["file"]).name)
    path=local(root/"Result",Path(path))
    ensure(digest(src)==scan["sha256"] and path.name==scan["name"]+".png",
           "Изменился исходник или имя результата. Обновите список страниц.")
    with Image.open(path) as out:
        ensure(out.format=="PNG" and list(out.size)==scan["size"] and getattr(out,"n_frames",1)==1,
               "Размер или формат Original не совпадает с записью.")
    output=entry(path)
    info=dict(name=src.name,size=scan["size"],source=scan["sha256"],sha=output["sha256"])
    if page["mode"]=="preserve":
        with Image.open(path) as out, Image.open(src) as orig:
            ensure(np.array_equal(np.asarray(out.convert("RGB")),np.asarray(orig.convert("RGB"))),
                   "Сохранённая цветная страница изменилась.")
        return dict(info,cover=True)
    adapter=ed.app.ADAPTER
    profile=digest(adapter/"author.json")
    job=child(root/"Logs",audit_job or route(rows,profile))
    series=read(job/"book.json")
    ensure(series["inputs"]==rows and series["book"]==book and series["author"]==profile,
           "Не подтверждена версия книги.")
    j=variants(rows,[i])[i]
    row=read(child(job,"routes")/f"{j}.json")
    ensure(row["index"]==j and row["size"]==scan["size"] and row["source"]["sha256"]==info["source"]
           and ed.app.routes_match(row["fields"],row["controls"]),
           "Маршрут относится к другой странице.")
    accepted=ed.app.accepted(job,row,series["adapter"])
    ensure(accepted and accepted["raw"]["sha256"]==info["sha"],
           "PNG отличается от сохранённого RAW. Возможно, файл был отредактирован.")
    folder=child(job,row["render"])
    native=read(child(folder,str(j))/"native.json")
    setup=read(folder/"setup.json")
    facts=recipe(root,adapter,setup,native,series["adapter"])
    facts["padding_checked"]=check_padding(child(folder,str(j)),accepted,native)
    for f in (job/"editions").glob("*.json"):
        item=read(f)
        if item.get("index")!=i or item.get("mode")!="original" or item.get("file")!=output:
            continue
        if (f.stem==fingerprint(item) and item["version"]==ed.VERSION and item["book"]==book
                and item["source"]==entry(src) and item["origin"]==j and item["size"]==scan["size"]
                and item["adapter"]==series["adapter"] and item["profile"]==profile
                and item["fan"]==item["result"]==accepted["raw"] and item["scan"]==accepted["scan"]
                and item["proof"]==item["fan_record"]==accepted["record"]
                and digest(path)==info["sha"]):
            return dict(info,**facts,cover=False)
    raise ValueError("Не нашёл подтверждённую запись о выпуске Original.")
