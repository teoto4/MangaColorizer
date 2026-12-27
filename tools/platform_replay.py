"""Check a saved chapter review with today's layout and review, without calling FLUX."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from mip.bridge import Panels, audit_png, printed_area
from mip.contracts import Context, execute
from mip.knowledge import Knowledge
from mip.runtime import Registry, Runtime, local
import paint
import review


def replay(folder, temp):
    ctx = Context("replay", Knowledge(temp / "audit.db"), Runtime(Registry(ROOT)))
    entries, targets = [], []
    items = sorted((p for p in folder.iterdir() if p.is_dir() and p.name.isdecimal()),
                   key=lambda p: int(p.name))
    if not items:
        raise ValueError("Empty run")
    for item in items:
        audit_png(ROOT, item / "run.json")
        job = json.loads((item / "draft.json").read_text("utf8"))
        previous = json.loads((item / "run.json").read_text("utf8"))
        for key in ("source_hash", "draft_hash", "source", "boxes"):
            if job[key] != previous[key]:
                raise ValueError(f"Different draft: {key}")
        local(ROOT / "Logs", Path(job["draft"]))
        page = local(ROOT / "input", Path(job["source"]))
        stage = Panels(page)
        req = stage.request()
        revision = execute(stage, ctx, req)
        result = ctx.knowledge.get(ctx.work, "layout", req.entity, version=revision).value
        boxes = [result["panels"], result["text"]]
        gray = paint.read(page)
        if boxes != job["boxes"] or boxes != json.loads(json.dumps(paint.layout(gray))):
            raise ValueError("Layout mismatch")
        job["boxes"] = boxes
        for scope in (job["chapter"], job["chapter"].get("guide", {})):
            if "frames" in scope:
                scope["frames"] = {int(k): v for k, v in scope["frames"].items()}
        record = temp / item.name
        record.mkdir()
        job["config"]["understanding_graph"] = False
        entries.append((record, job, temp / "outputs"))
        targets.append(Path(previous["output"]))
    if review.publish(entries, ROOT, paint.read):
        raise RuntimeError("Review failed")
    differences = False
    for (record, job, _), target in zip(entries, targets):
        warnings = [k for k in ("review_error", "surface_error", "scene_warning") if k in job]
        with Image.open(job["output"]) as image, Image.open(target) as saved:
            rgb, old = np.asarray(image.convert("RGB")), np.asarray(saved.convert("RGB"))
        gray = paint.read(Path(job["source"]))
        mask, released = printed_area(record, job, gray, rgb)
        if released is not None:
            mask = mask & ~released
        changed = int(np.any(rgb != old, axis=2).sum())
        bad = int(np.any(rgb[mask] != gray[mask, None], axis=1).sum())
        print(target.name, "RGB changes", changed, "protected errors", bad, "warnings", warnings)
        differences |= bool(changed or bad or warnings)
    return int(differences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="One completed chapter review directory relative to Logs")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=ROOT / "Logs") as name:
        sys.exit(replay(local(ROOT / "Logs", args.run), Path(name)))
