"""Local reading profiles and desktop delivery. Never start a model or the reader."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import book_pairs as bp
import sync_export as sync
import solace
from mip.cloth_book import child, ensure
from mip.runtime import digest, fingerprint
from story_release import lock

PLAN = "solace/1"
RECEIPT = "desktop-sync/1"


def library_path():
    from desktop_books import desktop_path

    return child(desktop_path(), "Манга для Manga Sync")


def _save(path, value):
    if path.exists():
        old = json.loads(path.read_bytes())
        ensure(old.get("version") == value["version"], "Файл уже занят. Проверьте " + path.name)
        if old == value:
            return
    bp.atomic(path, bp.serialize(value))


class Profile:
    """Keep stable scan positions even when only a range is selected."""

    def __init__(self, base, rows, pages, overview=()):
        self.path = child(base, "Solace.json")
        self.source = fingerprint([r["scan"] for r in rows])
        self.pages = [dict(context={}, cover=r["mode"] == "preserve") for r in rows]
        self.planned = set()
        for section in overview:
            for n in section["numbers"]:
                self.pages[n - 1]["context"] = dict(synopsis=section.get("summary", ""))
        for p in pages:
            i = p["scan"]["position"]
            if 0 <= i < len(rows) and rows[i]["scan"] == p["scan"]:
                self.pages[i] = p
                self.planned.add(i)

    def _inputs(self, policy=solace.POLICY):
        # Render settings, image hashes and adviser names do not affect playback.
        return fingerprint(
            [
                (
                    p["cover"],
                    policy,
                    p["context"].get("solace"),
                    [p["context"].get(k) for k in ("synopsis", "panels", "story", "overview")],
                    p["context"].get("analysis", {}).get("scene"),
                    p["context"].get("analysis", {}).get("frames", []),
                )
                for p in self.pages
            ]
        )

    def save(self):
        pending = [i + 1 for i in range(len(self.pages)) if i not in self.planned]
        inputs = self._inputs() if not pending else None
        if not pending and self.path.is_file():
            saved = json.loads(self.path.read_bytes())
            checksum = saved.pop("checksum", None)
            # Re-exporting a completed book must not silently regenerate its
            # earlier editorial profile just because the default policy changed.
            old_policy = saved.get("policy") == solace.PREVIOUS_POLICY
            expected = self._inputs(solace.PREVIOUS_POLICY) if old_policy else inputs
            if (
                saved.get("version") == PLAN
                and saved.get("source") == self.source
                and saved.get("inputs") == expected
                and checksum == fingerprint(saved)
            ):
                return saved["pages"]
        beats = sync.page_profile(self.pages)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        decisions = []
        for i,p in enumerate(self.pages):
            choice = solace.decision(p["context"].get("solace"))
            if i not in self.planned:
                decisions.append(dict(source="pending"))
            elif choice:
                decisions.append(dict(source="ai", provider=p["context"].get("provider",""),
                                      kind=choice["kind"], reason=choice["reason"], base_depth=choice["depth"]))
            else:
                decisions.append(dict(source="fallback"))
        doc = dict(version=PLAN, source=self.source, inputs=inputs, pages=beats, pending=pending,
                   policy=solace.POLICY, decisions=decisions)
        _save(self.path, dict(doc, checksum=fingerprint(doc)))
        return beats

    def before_render(self, index, context):
        self.pages[index]["context"] = context
        self.planned.add(index)
        self.save()


def _checked(base, pages):
    """Only completed audit selections whose receipts still match the active edition."""
    folder = child(base, "Quality")
    path = child(folder, "latest.json")
    if not path.is_file():
        return {}
    pointer = json.loads(path.read_bytes())
    ensure(pointer["version"] == "review-link/1", "Неверный указатель контроля цвета.")
    links = dict(pointer.get("by_page", {}))
    links.update({str(i): pointer["run"] for i in pointer["pages"]})
    manifests, checked = {}, {}
    for i, p in enumerate(pages):
        tag = links.get(str(i))
        if not tag:
            continue
        dest = child(folder, tag)
        if tag not in manifests:
            m = json.loads(child(dest, "run.json").read_bytes())
            ensure(
                m.pop("run") == tag == fingerprint(m)[:20]
                and m["book"] == base.name
                and m["version"] == sync.quality.VERSION
                and len(m["sources"]) == m["total"],
                "Повреждён отчёт контроля цвета.",
            )
            manifests[tag] = set(m["sources"])
        ensure(fingerprint(p) in manifests[tag], "Контроль цвета относится к другой паре.")
        row = sync.quality.load_page(dest, p)
        ensure(
            row
            and row["version"] == sync.quality.VERSION
            and row["page"] == i + 1
            and row["vision"]["status"] in ("ok", "uncertain", "off"),
            "Нет разрешённой проверенной копии листа " + p["name"],
        )
        for v in bp.VIEWS:
            ref = row["receipts"][v]
            ensure(
                ref["outside"] == ref["locked"] == 0 and bool(ref["changed"]) == (ref["sha256"] != p[v]),
                "Ошибка границ правки.",
            )
            if ref["changed"]:
                checked[i, v] = (dest, ref["sha256"])
    return checked


def _selection(base, pages):
    checked = _checked(base, pages)
    result = {}
    for i, p in enumerate(pages):
        alt = bp.latest_version(base, p["scan"])
        name = p["name"] + ".png"
        for v in bp.VIEWS:
            path = child(child(base, v), name)
            value = p[v]
            kind = "base"
            if (i, v) in checked:
                dest, value = checked[i, v]
                path = child(child(dest, v), name)
                kind = "checked"
            if alt:
                path = child(child(alt[0], v), name)
                value = alt[1][v]
                kind = "repeat"
            work = child(child(child(base, "Fixed"), v), name)
            if work.is_file():
                key = digest(work)
                if key != p[v]:
                    history = child(child(child(base, ".history"), v), p["name"])
                    rec = json.loads(child(history, key + ".json").read_bytes())
                    ensure(
                        rec["base"] == p[v]
                        and rec["after"] == key
                        and rec["page"] == p["name"]
                        and rec["view"] == v
                        and digest(child(history, key + ".png")) == key,
                        "Повреждена история Fix для " + name,
                    )
                    path, value, kind = work, key, "fixed"
            result[i, v] = path, value, kind
    return result


def _publish(base, library, pages, choices, beats):
    """Stage both views. Update only images we can prove we previously published."""
    receipt = child(base, "MangaSync.export.json")
    title = base.name
    slots = [f"{i + 1:04}.png" for i in range(len(pages))]
    prior = json.loads(receipt.read_bytes()) if receipt.is_file() else {}
    scope = fingerprint([str(library), title, [p["scan"] for p in pages]])
    if prior:
        ensure(
            prior["version"] == RECEIPT and prior["scope"] == scope,
            "Изменились книга или библиотека. Старые копии сохранены.",
        )
    hashes = {}
    kept = 0
    updates = []
    with TemporaryDirectory(dir=library, prefix=".sync-") as temp:
        stage = Path(temp)
        for v in bp.VIEWS:
            folder = child(library, title + " · " + v)
            work = child(stage, folder.name)
            work.mkdir()
            records = {folder.name + "/" + f: beat for f, beat in zip(slots, beats)}
            profile = dict(version=2, book=dict(title=folder.name, pageCount=len(slots)), pages=records)
            existing = folder.exists()
            if existing:
                try:
                    current = sync._existing(folder, profile, slots)
                except FileExistsError as exc:
                    raise ValueError(
                        "Конфликт имён или чужой профиль. Книга сохранена без изменений."
                    ) from exc
                kept += int(current != records)
            else:
                (work / sync.PROFILE).write_bytes(bp.serialize(profile))
            for i, f in enumerate(slots):
                path, value, _ = choices[i, v]
                data = sync._png(path, value, pages[i]["scan"]["size"])
                key = v + "/" + f
                hashes[key] = bp.sha(data)
                if existing:
                    target = child(folder, f)
                    previous = digest(target)
                    if previous == hashes[key]:
                        continue
                    ensure(
                        prior.get("hashes", {}).get(key) == previous,
                        "В библиотеке другая версия " + key + ". Файл сохранён.",
                    )
                    updates.append((work / f, target, previous))
                (work / f).write_bytes(data)
                ensure(digest(work / f) == hashes[key], "Ошибка записи страницы.")
            if not existing:
                updates.append((work, folder, None))
        ensure(
            not bp.attention(base) and bp.catalog(base) == pages and _selection(base, pages) == choices,
            "Книга изменилась. Повторите отправку.",
        )
        completed = []
        try:
            for j, (src, target, old) in enumerate(updates):
                if old is None:
                    ensure(not target.exists(), "Папка появилась во время отправки.")
                    src.rename(target)
                    completed.append((target, src))
                else:
                    backup = stage / f"old-{j}.png"
                    backup.write_bytes(target.read_bytes())
                    ensure(digest(backup) == old, "Страница изменилась во время отправки.")
                    os.replace(src, target)
                    completed.append((target, backup))
            _save(receipt, dict(version=RECEIPT, scope=scope, hashes=hashes))
        except Exception:
            for target, backup in reversed(completed):
                if target.is_dir():
                    target.rename(backup)
                else:
                    os.replace(backup, target)
            raise
    return dict(
        pages=len(pages),
        unchanged=not updates,
        preserved=kept,
        adjusted=len({i for (i, v), (_, _, kind) in choices.items() if kind != "base"}),
    )


def send(base, rows):
    """Explicit desktop action. No archive or additional generation."""
    ensure(rows and not bp.attention(base, rows), "В книге есть отложенные листы.")
    pages = bp.catalog(base, verify=True)
    ensure(
        [p["scan"] for p in pages] == [r["scan"] for r in rows],
        "Нужны все страницы этой книги в Original и Remake.",
    )
    ensure(
        all(
            p["context"].get("status", "ok") == p["context"].get("analysis", {}).get("status", "ok") == "ok"
            for p in pages
        ),
        "Не все страницы прошли разбор.",
    )
    library = library_path()
    library.mkdir(parents=True, exist_ok=True)
    with lock(base):
        choices = _selection(base, pages)
        beats = Profile(base, rows, pages).save()
        return _publish(base, library, pages, choices, beats)
