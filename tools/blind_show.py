"""Локальное слепое сравнение пяти вариантов с оригиналом. Изображения нужны для prepare и zoom."""
import argparse
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path, PureWindowsPath
import re
import secrets
import struct
import sys
import tempfile
import zlib

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from blind_stats import analyze, decode

METHODS = ("legacy", "precise", "context", "reference", "candidate")
COLS = ("scan",) + METHODS
LETTERS = "ABCDE"
WIDTH, HEIGHT, BAR = 285, 285, 28
HEX = re.compile("[0-9a-f]{64}")


class StudyError(ValueError):
    """A validation error that is safe to show to the observer."""


def need(ok, message):
    if not ok:
        raise StudyError(message)


def encode(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def create(path, obj):
    raw = encode(obj) + b"\n"
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return sha(raw)


def checked(path, expected):
    raw = path.read_bytes()
    need(sha(raw) == expected, "Sealed file changed")
    return decode(raw)


def runtime():
    return dict(python=sys.version, zlib=zlib.ZLIB_RUNTIME_VERSION,
                scripts={n: digest(ROOT / n) for n in ("blind_show.py", "blind_stats.py")})


def pillow_version():
    import PIL
    return PIL.__version__


def local_path(path):
    path = Path(path)
    need(not str(path).startswith(("\\\\", "//")), "Use a local path")
    path = path.resolve()
    need(not str(path).startswith(("\\\\", "//")), "Use a local path")
    return path


def image_path(folder, value):
    """Portable relative paths only. Prevent drive-relative and UNC escapes."""
    need(isinstance(value, str) and value and "\\" not in value and ":" not in value,
         "Use a relative image path with forward slashes")
    win = PureWindowsPath(value)
    need(not win.anchor and all(p not in ("", ".", "..") for p in value.split("/")),
         "Image must be inside the inputs folder")
    path = local_path(folder / value)
    need(path.is_relative_to(folder) and path.is_file(), "Missing or out-of-bounds image")
    return path


def assignments(plan):
    """Sample rotations without replacement. Multiples of five balance all positions globally."""
    need(0 < len(plan) <= 120, "Need 1..120 panels for unique permutations")
    rng = secrets.SystemRandom()
    orbits = [(METHODS[0],) + tail for tail in permutations(METHODS[1:])]
    rng.shuffle(orbits)
    pool = []
    for row in orbits:
        rotations = [row[i:] + row[:i] for i in range(5)]
        rng.shuffle(rotations)
        pool.extend(rotations)
    result = {}
    for series in sorted({p["series"] for p in plan}):
        keys = [p["key"] for p in plan if p["series"] == series]
        rng.shuffle(keys)
        for key in keys:
            result[key] = list(pool.pop())
    return result


def sheet_groups(n):
    need(n >= 2, "Need at least two panels")
    while n:
        k = 2 if n in (2, 4) else 3
        yield k
        n -= k


def check_plan(files, plan, n, seen):
    need(type(n) is int and 20 <= n <= 50, "--expected must be in 20..50")
    need(isinstance(plan, list) and len(plan) == n, "Unexpected panel count")
    for p in plan:
        need(isinstance(p, dict) and all(
            isinstance(p.get(k), str) and p[k] and p[k].strip() == p[k]
            for k in ("key", "series", "page", "file")), "Use non-empty text identifiers")
    need(isinstance(files, dict) and {p["file"] for p in plan} == set(files), "Incomplete page list")
    need(len({p["key"] for p in plan}) == n, "Repeated panel key")
    need(set(seen or []) <= {p["series"] for p in plan}, "Unknown --seen series")
    page_files, file_pages, rectangles = {}, {}, set()
    for p in plan:
        name, page, series = p["file"], p["page"], p["series"]
        need(HEX.fullmatch(page), "A scan SHA-256 is required")
        need(page_files.setdefault(page, (name, series)) == (name, series)
             and file_pages.setdefault(name, page) == page, "Page reused or split across series")
        rect = p.get("rect")
        need(isinstance(rect, list) and len(rect) == 4 and all(type(i) is int for i in rect),
             "Expected four integer coordinates")
        marker = (page, *rect)
        need(marker not in rectangles, "Repeated rectangle")
        rectangles.add(marker)
    return file_pages


def register(files, folder, page_hashes):
    records = {}
    for name, paths in files.items():
        need(isinstance(paths, dict) and set(paths) == set(COLS),
             "Each file requires exactly scan and five variants")
        records[name] = {m: digest(image_path(folder, paths[m])) for m in COLS}
        need(records[name]["scan"] == page_hashes[name], "Scan differs from locked plan")
    return records


def verify_files(paths, folder, expected):
    for method in COLS:
        need(digest(image_path(folder, paths[method])) == expected[method], "An input file changed")


def draw_label(canvas, x, y, w, text):
    from PIL import Image, ImageDraw, ImageFont
    with Image.new("RGB", (w, BAR), "#1b2331") as strip:
        ImageDraw.Draw(strip).text((7, 3), text, font=ImageFont.load_default(size=17), fill="#ffffff")
        canvas.paste(strip, (x, y))


def tiles(row, files, folder, order, work, canvas=None, line=0):
    """Decode one image at a time. Stash only six unscaled RGB crops temporarily."""
    from PIL import Image
    key, rect = row["id"], row["rect"]
    left, top, right, bottom = rect
    size = None
    hashes = []
    paths = []
    for col, method in enumerate(["scan", *order]):
        raw = work / f"{col}.rgb"
        h = hashlib.sha256()
        with Image.open(image_path(folder, files[method])) as im:
            if size is None:
                size = im.size
            need(im.size == size and 0 <= left < right <= im.width and 0 <= top < bottom <= im.height,
                 "Mismatched geometry or rectangle outside page")
            need(im.getexif().get(274, 1) == 1, "Unsupported input orientation")
            need(im.mode in ("L", "RGB", "RGBA", "P", "1") and getattr(im, "n_frames", 1) == 1,
                 "Use flat, single-frame images")
            with raw.open("wb") as target:
                for y in range(top, bottom, 32):
                    band = im.crop((left, y, right, min(y+32, bottom)))
                    if band.mode in ("P", "RGBA") or "transparency" in im.info:
                        need(band.convert("RGBA").getchannel("A").getextrema() == (255, 255),
                             "Flatten transparency first")
                    rgb = band.convert("RGB").tobytes()
                    target.write(rgb)
                    h.update(rgb)
                    band.close()
            if canvas is not None:
                # The crop boundary must not import colours from the next panel.
                with im.crop(rect) as preview:
                    if preview.mode != "RGB":
                        thumb = preview.convert("RGB")
                    else:
                        thumb = preview
                    thumb.thumbnail((WIDTH, HEIGHT), Image.Resampling.LANCZOS, reducing_gap=None)
                    x, y = col*WIDTH, line*(HEIGHT+BAR)
                    canvas.paste(thumb, (x+(WIDTH-thumb.width)//2, y+BAR+(HEIGHT-thumb.height)//2))
                    draw_label(canvas, x, y, WIDTH, key+"   "+("Original" if col == 0 else LETTERS[col-1]))
                    if thumb is not preview:
                        thumb.close()
        paths.append(raw)
        hashes.append(h.hexdigest())
    return paths, hashes


def large(paths, row, scale, output=None):
    """Stream lossless 3-by-2 PNG. Each panel is raw RGB or exact 2x pixel replication."""
    from PIL import Image
    need(scale in (1, 2), "Scale must be 1 or 2")
    x, y, r, b = row["rect"]
    w, h = r-x, b-y
    total_width = 3*w*scale
    result = hashlib.sha256()
    def emit(chunk):
        result.update(chunk)
        if output is not None:
            output.write(chunk)
    def png_chunk(kind, chunk):
        emit(struct.pack(">I", len(chunk)) + kind + chunk + struct.pack(">I", zlib.crc32(kind+chunk)))
    emit(b"\x89PNG\r\n\x1a\n")
    png_chunk(b"IHDR", struct.pack(">IIBBBBB", total_width, 2*(BAR+h*scale), 8, 2, 0, 0, 0))
    comp = zlib.compressobj(1)
    def write_band(band):
        buf = band.tobytes()
        step = 3*total_width
        packed = comp.compress(b"".join(b"\0"+buf[j:j+step] for j in range(0, len(buf), step)))
        if packed:
            png_chunk(b"IDAT", packed)
    for begin in (0, 3):
        with Image.new("RGB", (total_width, BAR)) as headers:
            for i in range(3):
                pos = begin+i
                draw_label(headers, i*w*scale, 0, w*scale,
                           row["id"]+"   "+("Original" if pos == 0 else LETTERS[pos-1]))
            write_band(headers)
        a, b1, c = paths[begin:begin+3]
        with a.open("rb") as f, b1.open("rb") as g, c.open("rb") as k:
            for start in range(0, h, 32):
                height = min(32, h-start)
                with Image.new("RGB", (3*w, height)) as band:
                    for col, stream in enumerate((f, g, k)):
                        band.paste(Image.frombytes("RGB", (w, height), stream.read(3*w*height)), (w*col, 0))
                    if scale == 1:
                        write_band(band)
                    else:
                        with band.resize((total_width, height*2), Image.Resampling.NEAREST) as doubled:
                            write_band(doubled)
    png_chunk(b"IDAT", comp.flush())
    png_chunk(b"IEND", b"")
    return result.hexdigest()


def equal_groups(hashes):
    groups = {}
    for letter, h in zip(LETTERS, hashes[1:]):
        groups[h] = groups.get(h, "") + letter
    return [s for s in groups.values() if len(s) > 1]



def prepare(files_path, labels_path, dest, seen=None, *, expected=50):
    from PIL import Image
    files_path, labels_path, dest = map(local_path, (files_path, labels_path, dest))
    raw_files, raw_labels = files_path.read_bytes(), labels_path.read_bytes()
    files, labels = decode(raw_files), decode(raw_labels)
    need(isinstance(labels, dict), "Pass a JSON object with a plan list")
    plan = labels.get("plan")
    pages = check_plan(files, plan, expected, seen)
    code = runtime()
    records = register(files, files_path.parent, pages)
    orders = assignments(plan)

    def relative(path):
        return Path(os.path.relpath(path, dest)).as_posix()

    # Do not expose the original order, panel IDs or source names in the public view.
    shuffled = plan[:]
    secrets.SystemRandom().shuffle(shuffled)
    selected = []
    for pos, panel in enumerate(shuffled, 1):
        row = {k: panel[k] for k in ("key", "file", "page", "rect", "series")}
        selected.append(dict(row, id=f"P{pos:02}"))
    private = dict(images=records, plan=selected, order={p["id"]: orders[p["key"]] for p in selected},
                   pixels={}, seen=seen, files=relative(files_path), labels=relative(labels_path))
    public = dict(panels={}, sheets={})
    dest.mkdir(parents=True, exist_ok=False)
    for name in ("public", "private", "votes", "zoom"):
        (dest / name).mkdir()
    pos = 0
    with tempfile.TemporaryDirectory(dir=dest/"private") as scratch:
        for i, count in enumerate(sheet_groups(len(plan)), 1):
            sheet = f"sheet-{i:02}.png"
            path = dest / "public" / sheet
            with Image.new("RGB", (6*WIDTH, count*(BAR+HEIGHT)), "#30394a") as grid:
                for line, row in enumerate(selected[pos:pos+count]):
                    key = row["id"]
                    paths, hashes = tiles(row, files[row["file"]], files_path.parent,
                                          private["order"][key], Path(scratch), grid, line)
                    private["pixels"][key] = hashes
                    zoom = {str(s): large(paths, row, s) for s in (1, 2)}
                    public["panels"][key] = dict(sheet=sheet, row=line+1, equal=equal_groups(hashes), zoom=zoom)
                with path.open("xb") as f:
                    grid.save(f, "PNG", compress_level=3)
            public["sheets"][sheet] = digest(path)
            pos += count
            print(f"Prepared {pos}/{len(plan)}", file=sys.stderr, flush=True)
    for page, page_hashes in records.items():
        verify_files(files[page], files_path.parent, page_hashes)
    need(runtime() == code and digest(labels_path) == sha(raw_labels) and digest(files_path) == sha(raw_files),
         "Inputs or code changed during preparation")
    lock = dict(runtime=code, pillow=pillow_version(), count=len(selected),
                labels_sha256=sha(raw_labels), files_sha256=sha(raw_files),
                public=create(dest/"public"/"manifest.json", public),
                private=create(dest/"private"/"seal.json", private))
    return create(dest/"lock.json", lock)


def open_study(dest, expected):
    need(isinstance(expected, str) and HEX.fullmatch(expected), "Supply the original lock SHA-256")
    lock = checked(dest/"lock.json", expected)
    need(lock["runtime"] == runtime(), "Code or runtime differs from sealed study")
    pub = checked(dest/"public"/"manifest.json", lock["public"])
    need(len(pub["panels"]) == lock["count"], "Panel count changed")
    need(digest(dest/"private"/"seal.json") == lock["private"], "Private seal changed")
    return lock, pub


def get_private(dest, lock):
    priv = checked(dest/"private"/"seal.json", lock["private"])
    files_path = local_path(dest/priv["files"])
    need(digest(local_path(dest/priv["labels"])) == lock["labels_sha256"], "Plan changed after sealing")
    return priv, checked(files_path, lock["files_sha256"]), files_path.parent


def check_sheets(dest, pub, keys):
    sheets = {pub["panels"][key]["sheet"] for key in keys}
    for sheet in sheets:
        need(digest(dest/"public"/sheet) == pub["sheets"][sheet], "Sheet changed")
    for key in keys:
        for scale, value in pub["panels"][key]["zoom"].items():
            png = dest / "zoom" / f"{key}-{scale}x.png"
            if png.exists():
                need(digest(png) == value, "Zoom image changed")


def zoom(dest, key, scale, expected):
    lock, pub = open_study(dest, expected)
    need(lock["pillow"] == pillow_version(), "Pillow version changed")
    need(key in pub["panels"] and scale in (1, 2), "Unknown panel or scale")
    check_sheets(dest, pub, [key])
    goal = pub["panels"][key]["zoom"][str(scale)]
    target = dest / "zoom" / f"{key}-{scale}x.png"
    private, files, folder = get_private(dest, lock)
    row = next(p for p in private["plan"] if p["id"] == key)
    paths = files[row["file"]]
    verify_files(paths, folder, private["images"][row["file"]])
    if target.exists():
        return target
    with tempfile.TemporaryDirectory(dir=dest/"private") as scratch:
        tmp = Path(scratch)
        crops, hashes = tiles(row, paths, folder, private["order"][key], tmp)
        need(hashes == private["pixels"][key], "Decoded region differs")
        png = tmp / "render.png"
        with png.open("xb") as f:
            need(large(crops, row, scale, f) == goal, "Zoom digest mismatch")
        need(digest(png) == goal, "Failed zoom verification")
        # No overwrite. Copy in bounded chunks on filesystems without hard links.
        try:
            target.hardlink_to(png)
        except FileExistsError:
            raise
        except OSError:
            from shutil import copyfileobj
            with png.open("rb") as src, target.open("xb") as dst:
                copyfileobj(src, dst, length=65536)
            need(digest(target) == goal, "Published zoom digest mismatch")
    return target


def validate_ballot(pub, prior, batch):
    need(isinstance(batch, list) and batch, "Empty ballot")
    pending = {}
    for pair in batch:
        need(isinstance(pair, (list, tuple)) and len(pair) == 2, "Use a public panel ID and five triples")
        key, scores = pair
        need(key in pub["panels"] and key not in prior and key not in pending,
             "Unknown or already rated panel: "+str(key))
        need(isinstance(scores, list) and len(scores) == 5 and all(
             isinstance(s, str) and re.fullmatch("[012]{3}", s) for s in scores),
             "Use five triples of digits 0..2 for "+key)
        by_letter = dict(zip(LETTERS, scores))
        for group in pub["panels"][key]["equal"]:
            need(len({by_letter[k] for k in group}) == 1, f"{key} identical crops require equal triples: {group}")
        pending[key] = scores
    return pending


def history(dest, h, pub):
    prior = {}
    last = h
    paths = sorted((dest/"votes").iterdir())
    for i, path in enumerate(paths, 1):
        need(path.name == f"{i:04}.json" and path.is_file() and not path.is_symlink(),
             "Missing or unexpected ballot file")
        raw = path.read_bytes()
        item = decode(raw)
        b = item["ballot"]
        need(raw == encode(item) + b"\n" and set(item) == {"ballot", "sha256"}
             and item["sha256"] == sha(encode(b)) and b["previous"] == last
             and b["lock"] == h and b["number"] == i, "Ballot integrity failure")
        prior.update(validate_ballot(pub, prior, b["scores"]))
        last = sha(raw)
    return prior, last, len(paths)


def record(dest, batch, expected, previous=None):
    _, pub = open_study(dest, expected)
    need(not (dest/"results").exists(), "Already revealed")
    prior, last, n = history(dest, expected, pub)
    need(previous is None or previous == last, "Previous receipt mismatch")
    new = validate_ballot(pub, prior, batch)
    check_sheets(dest, pub, pub["panels"])
    ballot = dict(lock=expected, previous=last, number=n+1, scores=batch)
    receipt = create(dest/"votes"/f"{n+1:04}.json", dict(ballot=ballot, sha256=sha(encode(ballot))))
    return dict(locked=len(prior)+len(new), total=len(pub["panels"]), receipt=receipt)


def status(dest, expected):
    _, pub = open_study(dest, expected)
    prior, last, _ = history(dest, expected, pub)
    check_sheets(dest, pub, pub["panels"])
    return dict(lock=expected, locked=len(prior), last=last,
                pending=[k for k in pub["panels"] if k not in prior])


def finish(dest, expected, receipt):
    lock, pub = open_study(dest, expected)
    votes, last, _ = history(dest, expected, pub)
    need(votes.keys() == pub["panels"].keys(), "Rate every panel before revealing")
    need(receipt == last, "Last receipt mismatch")
    check_sheets(dest, pub, pub["panels"])
    priv, files, folder = get_private(dest, lock)
    for page, page_hashes in priv["images"].items():
        verify_files(files[page], folder, page_hashes)
    rows = []
    for p in priv["plan"]:
        key = p["id"]
        need(equal_groups(priv["pixels"][key]) == pub["panels"][key]["equal"], "Equality list changed")
        order = priv["order"][key]
        scores = {m: list(map(int, s)) for m, s in zip(order, votes[key])}
        rows.append(dict(p, ratings=scores, order=order, rgb_sha256=priv["pixels"][key]))
    axes = {m: [sum(r["ratings"][m][j] for r in rows) for j in range(3)] for m in METHODS}
    output = dict(lock=expected, receipt=last, rows=rows, axes=axes, comparisons={})
    pairs = [("candidate", m) for m in METHODS if m != "candidate"]
    pairs += [(m, "precise") for m in METHODS if m not in ("candidate", "precise")]
    inputs = {}
    for contender, base in pairs:
        name = f"{contender}-vs-{base}"
        items = [dict(key=r["key"], series=r["series"], page=r["page"],
                      candidate=sum(r["ratings"][contender]), precise=sum(r["ratings"][base])) for r in rows]
        inputs[name] = items
        output["comparisons"][name] = dict(contender=contender, baseline=base,
            stats=analyze(items, plan=priv["plan"], seen=priv["seen"]))
    dest_results = dest / "results"
    need(not dest_results.exists(), "Results already exist")
    with tempfile.TemporaryDirectory(dir=dest/"private") as scratch:
        results = Path(scratch)/"results"
        results.mkdir()
        output["pair_sha256"] = {n: create(results/(n+".json"), data) for n, data in inputs.items()}
        final_hash = create(results/"analysis.json", output)
        results.rename(dest_results)
    return dict(revealed=len(rows), sha256=final_hash, analysis="results/analysis.json")


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    q = sub.add_parser("prepare", help="Проверить и зафиксировать входы, создать обезличенные листы")
    q.add_argument("files", type=Path)
    q.add_argument("labels", type=Path)
    q.add_argument("out", type=Path)
    q.add_argument("--seen", action="append", help="Знакомая серия, можно указывать несколько раз")
    q.add_argument("--expected", type=int, default=50, help="Зафиксированное количество панелей от 20 до 50, по умолчанию 50")
    actions = {"zoom": "Показать панель в масштабе 1× или 2×", "rate": "Зафиксировать одну оценку",
               "batch": "Зафиксировать пакет", "status": "Проверить целостность и остаток",
               "finish": "Раскрыть полностью оценённый комплект"}
    for action, description in actions.items():
        q = sub.add_parser(action, help=description)
        q.add_argument("out", type=Path)
        q.add_argument("--expect", required=True, help="Сохранённый SHA-256 файла lock.json")
        if action in ("rate", "batch"):
            q.add_argument("--previous", help="Предыдущая квитанция или начальный хеш")
        if action == "finish":
            q.add_argument("--receipt", required=True, help="Последняя отдельно сохранённая квитанция")
        if action in ("zoom", "rate"):
            q.add_argument("key")
        if action == "zoom":
            q.add_argument("scale", type=int, choices=[1, 2])
        elif action == "rate":
            q.add_argument("scores", nargs=5)
        elif action == "batch":
            q.add_argument("entries", nargs="+", help="P01=012,120,222,101,110 или @путь.json")
    a = p.parse_args()
    a.out = local_path(a.out)
    if a.action == "prepare":
        return dict(lock=prepare(a.files, a.labels, a.out, a.seen, expected=a.expected))
    if a.action == "zoom":
        return zoom(a.out, a.key, a.scale, a.expect).relative_to(a.out).as_posix()
    if a.action == "status":
        return status(a.out, a.expect)
    if a.action == "finish":
        return finish(a.out, a.expect, a.receipt)
    if a.action == "rate":
        batch = [[a.key, a.scores]]
    elif len(a.entries) == 1 and a.entries[0].startswith("@"):
        batch = list(decode(local_path(a.entries[0][1:]).read_bytes()).items())
    else:
        batch = []
        for item in a.entries:
            key, scores = item.split("=", 1)
            batch.append([key, scores.split(",")])
    return record(a.out, batch, a.expect, a.previous)


if __name__ == "__main__":
    try:
        print(json.dumps(cli(), ensure_ascii=False))
    except StudyError as exc:
        sys.exit(f"Проверка остановлена. {exc}")
    except OSError:
        sys.exit("Файл недоступен, изображение повреждено или результат уже существует.")
    except (ValueError, KeyError, AttributeError, IndexError, TypeError):
        sys.exit("Проверьте структуру JSON, относительные пути и формат ввода.")
    except Exception:
        # Never include a path, a decoder traceback or hidden role names in the observer's console.
        sys.exit("Сбой подготовки или чтения. Передайте проверку организатору.")
