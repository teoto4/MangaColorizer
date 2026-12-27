"""Opt-in adapters for the current colorizer. Never write into a legacy run."""
import io
import json
from pathlib import Path
import hashlib

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, __version__ as pillow_version
import layout
import paint
import registration

from .contracts import Context, Module, Output, Request
from .runtime import digest, local


class Panels:
    module = Module.UNDERSTANDING
    version = "layout-v1"

    def __init__(self, path: Path):
        self.path = path

    def request(self):
        key = digest(self.path)
        return Request(key, {"page": key}, {"coordinates": "original-xyxy-half-open"}, None)

    def run(self, context: Context, request: Request) -> Output:
        raw = self.path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != request.inputs["page"] or request.entity != request.inputs["page"]:
            raise ValueError("Source changed")
        gray = paint.read(io.BytesIO(raw))
        with context.runtime.stage("layout") as (model, sessions):
            if model.backend != "onnx" or len(sessions) != 1:
                raise ValueError("The layout adapter expects one ONNX graph")
            panels, text = layout.layout(gray, session=sessions[0])
            version = model.version()
            version.update(onnxruntime=ort.__version__, providers=sessions[0].get_providers(),
                           opencv=cv2.__version__, numpy=np.__version__, pillow=pillow_version,
                           layout_sha256=digest(Path(layout.__file__)),
                           reader_sha256=digest(Path(paint.__file__)))
        return Output("layout", dict(size=list(gray.shape[::-1]), panels=panels, text=text), (version,))


def printed_area(record, job, gray, rgb):
    """Reuse the exact same audit for published and temporary replay PNGs."""
    original = registration.protect_text(gray, job['boxes'])
    if job.get('color_pass', {}).get('version') not in ('moss-plus-1.6','moss-plus-1.7','moss-plus-1.8','moss-plus-1.9'):
        return original, None
    from .press_review import verify_paper
    return original, verify_paper(record, job, gray, rgb, original)


def audit_png(root: Path, record: Path):
    """Check actual pixels. Do not assign current weights to a historical run."""
    file = local(root / "Logs", record)
    if file.name != "run.json":
        raise ValueError("Expected a run.json")
    raw = file.read_bytes()
    job = json.loads(raw.decode("utf-8-sig"))
    if job["config"]["mode"] != "chapter" or job.get("fast") or job.get("jpg"):
        raise ValueError("Only chapter PNG is supported")
    source = local(root / "input", Path(job["source"])).read_bytes()
    result = local(root / "Result", Path(job["output"])).read_bytes()
    for data, key in [(source, "source_hash"), (result, "output_hash")]:
        if hashlib.sha256(data).hexdigest() != job[key]:
            raise ValueError(f"Unverified {key}")
    gray = paint.read(io.BytesIO(source))
    with Image.open(io.BytesIO(result)) as image:
        if image.format != "PNG" or image.size != gray.shape[::-1]:
            raise ValueError("Expected a matching lossless PNG")
        rgb = np.asarray(image.convert("RGB"))
    mask, released = printed_area(file.parent, job, gray, rgb)
    changed = np.any(rgb != gray[:, :, None], axis=2)
    evidence = dict(source="legacy.audit-v1", record_hash=hashlib.sha256(raw).hexdigest(),
                    page=job["source_hash"], seed=job["config"].get("seed"), parameters=job["config"],
                    legacy_version=job.get("version"), artifacts=job.get("artifacts"),
                    models=None, adapters=None, protection_sha256=digest(Path(registration.__file__)))
    metrics = dict(output_hash=job["output_hash"], protected=int(mask.sum()),
                   protected_errors=int((mask & changed).sum()), ink_errors=int(((gray <= 32) & changed).sum()),
                   same_manifest=job.get("artifacts") == digest(root / "artifacts.json"))
    if released is not None:
        metrics.update(legacy_protected=metrics['protected'],
                       legacy_differences=metrics['protected_errors'],
                       reclassified=int(released.sum()))
        remaining = mask & ~released
        metrics.update(protected=int(remaining.sum()),
                       protected_errors=int((remaining & changed).sum()))
        evidence.update(source='moss-plus.audit-v2',lettering='verified')
    return metrics, evidence
