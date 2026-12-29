"""Print a verified lab RAW with existing Direct geometry. No sampling or production output."""
import argparse
import json
from pathlib import Path
import re
import sys
import uuid

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"engine"), str(ROOT/"tools")]
import layout
from mip import color_panels, moss_direct, translation_scan as scanner
from mip.runtime import digest, fingerprint, local
from scene_tones import load


def inputs(root, scan, trial):
    if not re.fullmatch(r"[a-f0-9]{64}", trial):
        raise ValueError("Нужен идентификатор опыта")
    base = local(root/"Logs", Path("scene-moss")/trial)
    receipt = local(base, Path("trial.json"))
    record = json.loads(receipt.read_bytes())
    proof = local(base, Path("native.json"))
    native = json.loads(proof.read_bytes())
    recipe = record["recipe"]
    if (fingerprint(recipe) != trial or record["native"] != digest(proof)
            or native["source"] != recipe["source"] or native["sha256"] != record["sha256"]):
        raise ValueError("Изменился исходный опыт")
    gray = load(root/"Logs", scan, recipe["source"], "L")
    raw = load(base, "raw.png", record["sha256"], "RGB")
    if gray.shape != raw.shape[:2]:
        raise ValueError("RAW на другой сетке")
    return gray, raw, digest(receipt)


def run(root, scan, trial):
    gray, raw, source = inputs(root, scan, trial)
    path = local(root, Path("models/panels.onnx"))
    if digest(path) != scanner.PANELS or not moss_direct.press_bubbles.available(root):
        raise ValueError("Проверьте локальные детекторы")
    net = scanner.session(path)
    boxes = layout.layout(gray, session=net)
    job = dict(source_hash=digest(local(root/"Logs", Path(scan))), boxes=boxes)
    frames = color_panels.plan(gray, job, session=net)
    lock, count = moss_direct.paper(gray, boxes, root, lambda:False)
    recipe = dict(trial=trial, source=source, version=moss_direct.VERSION, panels=scanner.PANELS,
                  paper=moss_direct.press_bubbles.MODEL, frame_count=len(frames),
                  areas=count, protected=int(lock.sum()), code={
                      Path(m.__file__).name:digest(Path(m.__file__))
                      for m in (moss_direct, moss_direct.press_edges, moss_direct.moss_detail,
                                moss_direct.ml, moss_direct.registration, moss_direct.press_bubbles,
                                layout, color_panels, sys.modules[__name__])})
    home = local(root/"Logs", Path("scene-prints"))
    home.mkdir(exist_ok=True, parents=True)
    target = local(home, Path(fingerprint(recipe)))
    if target.exists():
        doc = json.loads(local(target, Path("print.json")).read_bytes())
        if doc["recipe"] != recipe:
            raise ValueError("Изменился протокол печати")
        painted = load(target, "page.png", doc["page"], "RGB")
        expected = load(target, "lock.png", doc["lock"], "L")
        if (not np.array_equal(expected, np.uint8(lock)*255) or painted.shape != raw.shape or
                np.any(painted[lock] != gray[lock, None])):
            raise ValueError("Изменилась маска или защищённая область")
        return target
    painted, info = moss_direct.render(gray, raw, lock, frames)
    pending = home/(".partial-"+uuid.uuid4().hex)
    pending.mkdir()
    Image.fromarray(painted).save(pending/"page.png")
    Image.fromarray(np.uint8(lock)*255).save(pending/"lock.png")
    page = digest(pending/"page.png")
    reread = load(pending, "page.png", page, "RGB")
    if (not np.array_equal(reread, painted) or np.any(reread[lock] != gray[lock, None])
            or digest(local(root/"Logs", Path(scan))) != job["source_hash"]):
        raise ValueError("Изменение защищённой области")
    doc = dict(recipe=recipe, lock=digest(pending/"lock.png"), page=page, checks=info)
    (pending/"print.json").write_text(json.dumps(doc, ensure_ascii=False, allow_nan=False), "utf8")
    pending.rename(target)
    return target


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Сохранить линии в опыте MOSS через Direct")
    cli.add_argument("--scan", required=True, help="Серый PNG относительно Logs")
    cli.add_argument("--trial", required=True, help="Значение SCENE_PROBE")
    print(run(ROOT, **vars(cli.parse_args())))
