"""Recover small figure and lettering hypotheses for a specific page.

Use only a verified local RF-DETR session on the original black and white
scan. A box can veto a change. It cannot grant an edit, assign a material,
merge characters, or establish new canon.
"""

from hashlib import sha256
import numpy as np
from . import scene_layout as scene
from .runtime import digest

VERSION = "panel-evidence-1"
MAX_VIEWS = 10


def _poll(stop):
    if stop():
        raise InterruptedError("Проверка панелей приостановлена")


def windows(panels, available):
    h, w = available.shape
    scale = float(np.clip(min(h, w) / 1250.0, 0.65, 2.4))
    boxes = {}
    for index, row in enumerate(panels):
        x, y, r, b = map(int, row["rect"])
        x = max(0, x)
        y = max(0, y)
        r = min(w, r)
        b = min(h, b)
        if min(r - x, b - y) < 90 * scale:
            continue
        ww, hh = r - x, b - y
        if ww > 1.55 * hh:
            d = min(round(0.80 * ww), max(int(hh * 1.30), round(ww * 0.59)))
            areas = [(x, y, x + d, b), (r - d, y, r, b)]
        elif hh > 1.65 * ww:
            d = min(round(0.80 * hh), max(int(ww * 1.30), round(hh * 0.59)))
            areas = [(x, y, r, y + d), (x, b - d, r, b)]
        else:
            areas = [(x, y, r, b)]
        for a, t, c, e in areas:
            count = int(np.count_nonzero(available[t:e, a:c]))
            if count < 1300 * scale * scale:
                continue
            if (c - a) * (e - t) > 0.84 * available.size:
                continue
            boxes.setdefault((a, t, c, e), (count, index))
    chosen = sorted(boxes, key=lambda box: (-boxes[box][0], boxes[box][1], box))
    return [(boxes[box][1], list(box)) for box in chosen[:MAX_VIEWS]]


def inspect(root, page, available, stop):
    """Only revisit crops with plausible unassigned light. No page re-render."""
    panels = page.layout["panels"]
    views = windows(panels, available)
    log = dict(
        version=VERSION,
        status="not-needed",
        scan=sha256(np.ascontiguousarray(page.g)).hexdigest(),
        views=[],
        proposals=[],
    )
    if not views:
        return log
    _poll(stop)
    path = scene.back.weights(root, ("layout",), {}, pack="portraits")["layout"]
    stamp = path.stat()
    model = digest(path)
    net = scene.pc.detector(path)
    for panel, box in views:
        _poll(stop)
        x, y, r, b = box
        proposals = scene.predict(net, page.g[y:b, x:r])
        view = len(log["views"])
        log["views"].append(dict(rect=box, panel=panels[panel]["id"]))
        for kind, threshold in (("body", 0.52), ("text", 0.4)):
            for hit in scene.unique(proposals, kind, threshold)[:24]:
                rect = [t + v for t, v in zip(hit["rect"], (x, y, x, y))]
                log["proposals"].append(
                    dict(view=view, kind=kind, rect=rect, score=round(hit["score"], 4))
                )
    _poll(stop)
    after = path.stat()
    if (after.st_mtime_ns, after.st_size) != (stamp.st_mtime_ns, stamp.st_size):
        raise ValueError("Во время проверки панелей сменились веса")
    log.update(status="hypothesis", model_sha256=model)
    return log


def caution(g, rows):
    scale = np.clip(min(g.shape) / 1250.0, 0.65, 2.4)
    h, w = g.shape
    text = np.zeros((h, w), bool)
    figures = text.copy()
    for row in rows:
        left, t, r, b = row["rect"]
        if row["kind"] == "body":
            pad = int(np.ceil(max(4 * scale, min(24 * scale, 0.19 * min(r - left, b - t)))))
            area = figures
        else:
            pad = int(np.ceil(max(7 * scale, 0.22 * min(r - left, b - t))))
            area = text
        area[max(0, t - pad) : min(h, b + pad), max(0, left - pad) : min(w, r + pad)] = True
    return text, figures
