"""Replay local annotated Fix clicks. Write a new private report, never a user image."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def measure(truth, changed, blocked):
    truth = truth & ~blocked
    intersection = np.count_nonzero(truth & changed)
    union = np.count_nonzero(truth | changed)
    return dict(iou=round(intersection / max(1, union), 5),
                coverage=round(intersection / max(1, truth.sum().item()), 5),
                outside=int((changed & ~truth).sum()), changed=int(changed.sum()))


def run(manifest, dest, engine):
    sys.path.insert(0, str(engine.resolve()))
    import layout, paint, semantic, repair, editor, object_mask
    from registration import protect_text
    # Compare an archived revision against the same local weights and job log.
    for module in (layout, paint, semantic, repair, editor, object_mask):
        if Path(module.__file__).resolve().parent != engine.resolve():
            raise ValueError("Mixed source revisions")
        module.ROOT = ROOT
    paint.MODEL = semantic.MODELS = ROOT / "models"
    from mip.runtime import local, digest
    dest = local(ROOT / "Logs", dest)
    dest.mkdir(parents=True, exist_ok=False)
    report = dict(cases=[], manifest=digest(manifest), artifacts=digest(ROOT / "artifacts.json"),
                  code={p.name: digest(p) for p in [*engine.glob("*.py"), *engine.glob("mip/*.py")]})
    settings = json.loads(manifest.read_text("utf-8-sig"))
    for entry in settings:
        file = local(ROOT / "Result", Path(entry["file"]))
        with Image.open(file) as im:
            rgb = np.asarray(im.convert("RGB"))
        gray, job = repair.context(file, ROOT / "Result", rgb)
        if not job or job["source_hash"] != entry["source"] or digest(file) != entry["rgb"]:
            raise ValueError("Inputs do not match the annotation")
        job["config"]["save_intermediates"] = False
        mono = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        blocked = protect_text(gray, paint.layout(gray)) | (mono <= 32)
        frames = editor.frames(mono)
        for case in entry["tests"]:
            frame = frames[case["frame"]]
            allowed = object_mask.place(gray, True, frame)
            gt = np.zeros_like(gray)
            cv2.fillPoly(gt, [np.array(case["outline"], np.int32)], 1)
            for point in case["points"]:
                dot = np.zeros_like(gray)
                cv2.circle(dot, tuple(point), max(3, round(min(gray.shape)*.005)), 1, -1)
                hints = dict(name=case["name"], mode="color", color="#efab93",
                             contextual=True, expand=True, frame=case["frame"])
                row = dict(id=case["id"], point=point, source=entry["source"])
                report["cases"].append(row)
                start = time.perf_counter()
                try:
                    output, meta = repair.suggest(gray, rgb, (dot > 0) & allowed, frames, job,
                                                  guide_hint=hints)
                except ValueError as error:
                    row["abstained"] = str(error)
                else:
                    diff = np.any(output != rgb, axis=2)
                    if (diff & (blocked | ~allowed)).any():
                        raise AssertionError("Protected pixels or another frame changed")
                    row.update(measure(gt > 0, diff, blocked), route=meta.get("route"),
                               evidence=meta.get("part"), output=hashlib.sha256(output.tobytes()).hexdigest())
                    Image.fromarray(output).save(dest / f"{len(report['cases']):03}.png")
                row["seconds"] = round(time.perf_counter() - start, 3)
                (dest / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf8")
                print(row["id"], point, row.get("iou", "abstained"), row["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("dest", type=Path, help="New folder under Logs")
    parser.add_argument("--engine", type=Path, default=ROOT / "engine")
    args = parser.parse_args()
    run(args.manifest, args.dest, args.engine)
