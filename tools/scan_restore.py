"""Private, reproducible scan preparation for the reading pair. No network calls."""

import io
import json
import os
from pathlib import Path
import subprocess
from functools import lru_cache

import numpy as np
from PIL import Image

import book_pairs as bp
from mip.cloth_book import ensure, child
from mip.runtime import digest, local
from story_ink import _png
import story_release as release
import scan_regions as regions

MODES = ("off", "auto", "moss-black", "moss-v2")
DETECTOR = "detector.onnx"
LAMA = "lama-manga.onnx"
MOSS = "moss_i2i_decensor_v2.safetensors"
VERSION = "scan-restoration/1"


def settings():
    return json.loads((bp.ROOT / "Config/scan-restore.json").read_bytes())


@lru_cache(maxsize=3)
def _check(path, expected, mtime, size):
    ensure(digest(path) == expected, "Проверьте веса " + path.name)
    return path


def model_file(name):
    path = bp.ROOT / "models/scan-restoration" / name
    ensure(path.is_file(), "Отсутствует локальная модель " + name)
    stat = path.stat()
    return _check(path, settings()[name], stat.st_mtime_ns, stat.st_size)


def recipe(scan, mode):
    ensure(mode in MODES[1:], "Неизвестный режим восстановления.")
    code = [Path(__file__), Path(regions.__file__), bp.ROOT / "engine/restore_moss.py"]
    return dict(
        version=VERSION,
        mode=mode,
        source=scan["sha256"],
        weights=settings(),
        code={f.name: digest(f) for f in code},
    )


def folder(key):
    ensure(len(key) == 64 and all(c in "0123456789abcdef" for c in key), "Неверный ключ восстановления.")
    return local(bp.ROOT / "Logs", Path("restore-v1", key))


def read_cache(scan, record):
    plan = record["plan"]
    ensure(
        plan["source"] == scan["sha256"]
        and plan["mode"] in MODES[1:]
        and bp.sha(bp.serialize(plan)) == record["key"],
        "Восстановление от другого скана.",
    )
    home = folder(record["key"])
    data = child(home, "restored.png").read_bytes()
    mask = child(home, "mask.png").read_bytes()
    ensure(
        (bp.sha(data), bp.sha(mask)) == (record["restored"], record["mask"]),
        "Изменились файлы восстановления.",
    )
    return data, mask


def check_bounds(scan, source, data, mask):
    before, after, selected = [bp.pixels(v, "L", scan["size"]) for v in (source, data, mask)]
    ensure(not np.any((before != after) & (selected == 0)), "Правка вышла за маску.")


def moss_tiles(home, gray, selected, target, notify):
    model_file(MOSS)
    cases = child(home, "cases")
    jobs, patches = [], []
    for i, (rect, take) in enumerate(regions.windows(selected, 1024)):
        name = f"{i:04}"
        data = _png(regions.pad(gray[rect], 1024))
        bp.exclusive(child(cases, name + ".png"), data)
        jobs.append(dict(name=name, w=1024, h=1024, sha256=bp.sha(data)))
        patches.append((rect, take))
    bp.exclusive(child(home, "jobs.json"), bp.serialize(jobs))
    notify("message", f"MOSS I2I Decensor v2 · фрагментов {len(jobs)}")
    script = bp.ROOT / "engine/restore_moss.py"
    command = [str(release.STUDIO), "-B", "-u", "-X", "utf8", str(script), home.name]
    log = child(home, "worker.log")
    with log.open("ab") as stream:
        worker = subprocess.run(
            command,
            cwd=bp.ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        )
    ensure(
        worker.returncode == 0, "MOSS v2 не завершил восстановление. Проверьте свободную VRAM и " + str(log)
    )
    for job, (rect, take) in zip(jobs, patches):
        path = child(child(home, "raw"), job["name"] + ".png")
        proof = json.loads(path.with_suffix(".json").read_bytes())
        raw = path.read_bytes()
        ensure(
            proof["input"] == job["sha256"]
            and proof["output"] == bp.sha(raw)
            and proof["adapter"] == settings()[MOSS]
            and proof["script"] == digest(script),
            "Фрагмент MOSS v2 не прошёл проверку.",
        )
        h, w = take.shape
        target[rect][take] = bp.pixels(raw, "L", [1024, 1024])[:h, :w][take]
    return len(jobs)


def restore(home, gray, labels, mode, notify):
    out = gray.copy()
    black = labels == 2
    ensure(mode in MODES[1:], "Неизвестный режим восстановления.")
    lama = ((labels == 1) & (mode != "moss-v2")) | (black & (mode == "auto"))
    moss = (labels != 0) & ~lama
    counts = dict(lama=0, moss=0)
    if lama.any():
        notify("message", "Manga-LaMa · восстановление полос")
        session = regions.model(model_file(LAMA))
        for rect, take in regions.windows(lama, 512):
            gray_tile = regions.pad(gray[rect], 512)
            mask_tile = regions.pad(lama[rect], 512)
            tile = regions.inpaint(session, gray_tile, mask_tile)
            h, w = take.shape
            out[rect][take] = tile[:h, :w][take]
            counts["lama"] += 1
    if moss.any():
        counts["moss"] = moss_tiles(home, gray, moss, out, notify)
    ensure(not np.any((out != gray) & (labels == 0)), "Вышли за пределы маски.")
    return out, counts


def prepare(scan, mode, notify):
    plan = recipe(scan, mode)
    key = bp.sha(bp.serialize(plan))
    home = folder(key)
    home.mkdir(exist_ok=True, parents=True)
    source = bp.read_ref(dict(file="input/" + scan["file"], sha256=scan["sha256"]), ("input",))
    with release.lock(home):
        proof = child(home, "complete.json")
        if proof.exists():
            record = json.loads(proof.read_bytes())
            ensure(record["plan"] == plan, "Изменился рецепт восстановления.")
            check_bounds(scan, source, *read_cache(scan, record))
            return record
        with Image.open(io.BytesIO(source)) as im:
            ensure(
                "transparency" not in im.info
                and ("A" not in im.getbands() or im.getchannel("A").getextrema() == (255, 255)),
                "Нужен непрозрачный скан.",
            )
        gray = bp.pixels(source, "L", scan["size"])
        notify("message", "Поиск полос и мозаики · лист " + scan["name"])
        labels = regions.detect(regions.model(model_file(DETECTOR)), gray)
        if mode == "moss-black" and not np.any(labels == 2):
            raise ValueError("Чёрные полосы не обнаружены. Для мозаики и белых полос выберите «Авто».")
        out, tiles = restore(home, gray, labels, mode, notify)
        # Keep a bright, inspectable label map separate from the proposed restoration.
        mask = _png(labels * 85)
        data = _png(out)
        record = dict(
            plan=plan,
            key=key,
            mask=bp.sha(mask),
            restored=bp.sha(data),
            pixels={k: int((labels == i).sum()) for i, k in enumerate(("white", "black", "mosaic"), 1)},
            tiles=tiles,
            changed=int((gray != out).sum()),
            check_strips=regions.remaining_strips(gray, out, labels),
            hypothesis=True,
        )
        ensure(plan == recipe(scan, mode), "Во время обработки изменился рецепт восстановления.")
        check_bounds(scan, source, data, mask)
        bp.atomic(child(home, "restored.png"), data)
        bp.atomic(child(home, "mask.png"), mask)
        bp.atomic(proof, bp.serialize(record))
        return record
