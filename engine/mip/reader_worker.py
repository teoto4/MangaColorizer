"""One original-page snapshot in RAM. Only the parent exports a redacted report."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import sys

import cv2
import numpy as np
import PIL
from PIL import Image

from .reader_ink import detect, iou, check_terminal_dots
from .reader_system import check, Deferred, LanguageUnavailable, MAX_PIXELS, recognize
from .reader_votes import choose, blocks
from .reader_recognizer import (
    Reader,
    recognize_lines,
    add_page_evidence,
    MODEL,
    REVISION,
    WEIGHTS,
    CONFIG,
)

SCHEMA = "local-text/v1"
VARIANTS = ((26, 1.0), (38, 1.0), (38, 0.82))
PADDINGS = (0.08, 0.22)


def _read_windows(gray, boxes):
    native = recognize(gray)
    for row in native["lines"]:
        matches = [(iou(row["box"], c["box"]), i) for i, c in enumerate(boxes)]
        overlap, index = max(matches, default=(0, None))
        if overlap >= 0.50:
            boxes[index]["evidence"].append(
                dict(source="windows.page", text=row["text"], iou=round(overlap, 4))
            )
    for height, stretch in VARIANTS:
        for item, text in zip(boxes, recognize_lines(gray, boxes, height, stretch)):
            if text:
                item["evidence"].append(
                    dict(source=f"windows.lines.h{height}.w{stretch}", text=text)
                )
    return native


def _read_eslav(gray, boxes, model, alphabet):
    reader = Reader(model, alphabet)
    for c in boxes:
        x0, t, r, b = c["box"]
        crop = gray[t:b, x0:r]
        for pad in PADDINGS:
            vote = reader.predict(crop, pad)
            c["evidence"].append(dict(source=f"eslav.pad{pad}", **vote))
    return dict(
        model=MODEL,
        revision=REVISION,
        weights_sha256=WEIGHTS,
        config_sha256=CONFIG,
        runtime=reader.version,
        provider="CPUExecutionProvider",
    ), reader


def _splice(gray, lines, grouped, reader):
    # No plugin search. Only a source already pinned and loaded by reader_process can run.
    addition = sys.modules.get(__package__ + ".reader_splice")
    if addition is None:
        return None
    try:
        if addition.VERSION != "splice-ru/1":
            raise ValueError("unsupported splice interface")
        rows = addition.audit(
            gray,
            deepcopy(lines),
            deepcopy(grouped),
            recognize=recognize,
            predict=reader.predict,
            check=check,
        )
        return dict(version=addition.VERSION, status="ok", rows=rows)
    except (MemoryError, Deferred, InterruptedError):
        raise
    except Exception:
        return dict(version="splice-ru/1", status="unavailable", rows=[])


def _run(raw, model, alphabet):
    check()  # CPU affinity was set before importing NumPy and OpenCV.
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    with Image.open(BytesIO(raw), formats=("JPEG", "PNG")) as image:
        if image.width * image.height > MAX_PIXELS:
            raise Deferred("Image too large")
        gray = np.asarray(image.convert("L"))
    boxes = detect(gray)
    if len(boxes) > 160:
        raise Deferred("Too many text proposals")
    for number, item in enumerate(boxes):
        item.update(id=f"l{number:03d}", evidence=[])
    # Both engines or none. Never promote votes from an incomplete engine.
    native = _read_windows(gray, boxes)
    if native["language"].lower() not in ("ru", "ru-ru"):
        raise LanguageUnavailable
    recognition, reader = _read_eslav(gray, boxes, model, alphabet)
    add_page_evidence(gray, boxes)
    lines = []
    for c in boxes:
        best = choose(c["evidence"], c.get("mark_hint"))
        if not best:
            continue
        line = dict(id=c["id"], box=c["box"], **best)
        if c["method"] == "singleton":
            line["stacked"] = True
        check_terminal_dots(gray, c["box"], line)
        if "parent_box" in c:
            line["parent_box"] = c["parent_box"]
        lines.append(line)
    check()
    grouped = blocks(lines)
    splice = _splice(gray, lines, grouped, reader)
    check()
    return dict(
        schema=SCHEMA,
        status="ok",
        source_sha256=sha256(raw).hexdigest(),
        sha_scope="file.bytes",
        width=gray.shape[1],
        height=gray.shape[0],
        bounds="pixel.xyxy.half-open",
        requested="hybrid",
        warnings=[],
        active=["windows", "eslav"],
        windows=native,
        eslav=recognition,
        versions=dict(
            python=sys.version.split()[0],
            opencv=cv2.__version__,
            numpy=np.__version__,
            pillow=PIL.__version__,
            windows=str(sys.getwindowsversion().build),
        ),
        proposals=boxes,
        lines=lines,
        blocks=grouped,
        splice=splice,
    )


def process(raw, model, alphabet):
    try:
        return _run(raw, model, alphabet)
    except InterruptedError:
        return dict(schema=SCHEMA, status="cancelled", reason="stop_requested")
    except (MemoryError, Deferred):
        return dict(schema=SCHEMA, status="deferred", reason="resource_limit")
    except LanguageUnavailable:
        return dict(schema=SCHEMA, status="unavailable", reason="language_unavailable")
    except Exception:
        return dict(schema=SCHEMA, status="unavailable", reason="ocr_unavailable")
