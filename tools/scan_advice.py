"""Join a checked reconstruction to its source at the vision boundary.

Only a small record per scan lives through the whole run. The two full frames
are decoded for the current page and never put into the story or MOSS prompt.
"""

from pathlib import Path
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw

import book_pairs as bp
from mip.cloth_book import ensure
from mip.runtime import fingerprint


@dataclass(frozen=True)
class Prepared:
    scan: dict
    record: dict
    published: Path | None = None

    def key(self):
        return fingerprint([self.record[k] for k in ("key", "restored", "mask")])

    def comparison(self):
        import scan_restore

        if self.published is None:
            data, mask = scan_restore.read_cache(self.scan, self.record)
        else:
            name = self.scan["name"]
            data = bp.restored_path(self.published, name).read_bytes()
            mask = bp.restored_path(self.published, name, True).read_bytes()
            ensure(
                bp.sha(data) == self.record["restored"] and bp.sha(mask) == self.record["mask"],
                "Изменилась восстановленная страница.",
            )
        source = bp.read_ref(
            dict(file="input/" + self.scan["file"], sha256=self.scan["sha256"]), ("input",)
        )
        before, after, mark = (bp.pixels(v, "L", self.scan["size"]) for v in (source, data, mask))
        changed = before != after
        ensure(
            self.record.get("hypothesis") is True
            and self.record["plan"]["source"] == self.scan["sha256"]
            and self.record["changed"] == int(changed.sum())
            and not np.any(changed & (mark == 0)),
            "Восстановление не соответствует исходнику или маске.",
        )
        return Image.fromarray(after).convert("RGB"), regions(mark)


def regions(mark):
    """Bounded set of hints in page coordinates. No extra mask attachment."""
    h, w = mark.shape
    # Merge closely spaced parallel strips. Bound memory on large scans.
    scale = min(1.0, 1024 / max(h, w))
    small = cv2.resize(
        (mark != 0).astype("float32"), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
    )
    groups = cv2.dilate(np.uint8(small > 0), np.ones((11, 11), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(groups)
    h, w = groups.shape
    boxes = sorted(
        [(int(x), int(y), int(x + a), int(y + b)) for x, y, a, b, _ in stats[1:]],
        key=lambda b: (b[1], b[0]),
    )
    if len(boxes) > 16:
        l, t, r, d = zip(*boxes[15:])
        boxes[15:] = [(min(l), min(t), max(r), max(d))]
    return [
        [round(x * 1000 / w), round(y * 1000 / h), round(r * 1000 / w), round(d * 1000 / h)]
        for x, y, r, d in boxes
    ]


def prepare(base, rows, selected, pending, notify, stop):
    """Re-check ready receipts locally. Only pending monochrome pages can run a model."""
    import scan_restore

    todo = set(pending)
    prepared = {}
    total = sum(i in todo and rows[i]["mode"] != "preserve" for i in selected)
    done = 0
    for i in selected:
        if stop():
            break
        row = rows[i]
        if row["mode"] == "preserve":
            continue
        scan = row["scan"]
        if i not in todo:
            item = bp.read_page(base, scan["name"], scan)
            record = item["context"].get("restoration")
            if record and record["changed"]:
                prepared[i] = Prepared(scan, record, base)
            continue

        def status(event, message):
            notify("scan_progress", dict(done=done, total=total, message=message))

        status("message", "Проверяю скан " + scan["name"])
        record = scan_restore.prepare(scan, "auto", status)
        prepared[i] = Prepared(scan, record)
        done += 1
        status("message", "Скан подготовлен · " + scan["name"])
    return prepared


def context_sheet(labels, frames):
    """Tile only the reduced context scans, never the originals or dialogue details."""
    cols = 2
    width = max(frame.width for frame in frames) + 8
    height = max(frame.height for frame in frames) + 26
    sheet = Image.new("RGB", (cols * width, ((len(frames) + 1) // cols) * height), "#262626")
    pen = ImageDraw.Draw(sheet)
    for i, (title, frame) in enumerate(zip(labels, frames)):
        x, y = i % cols * width, i // cols * height
        pen.text((x + 5, y + 4), title, fill="#ffffff")
        sheet.paste(frame, (x + (width - frame.width) // 2, y + 22))
    return sheet


def attach(data, images, number, reconstruction, boxes):
    """Called after the original-only detail readers. Preserve their indexing."""
    labels = list(data["images"])
    frames = list(images)
    ensure(
        len(frames) == len(labels) and frames[0].size == reconstruction.size, "Нарушена пара изображений."
    )
    if len(frames) >= 4:
        group = [j for j, label in enumerate(labels) if label.startswith(("context ", "color original "))]
        ensure(len(group) >= len(frames) - 2, "Не удалось поместить контекст рядом с парой сканов.")
        titles = [labels[j] for j in group]
        frames[group[0]] = context_sheet(titles, [frames[j] for j in group])
        labels[group[0]] = "context sheet, left to right then down: " + ", ".join(titles)
        for j in reversed(group[1:]):
            del frames[j], labels[j]
    frames.insert(1, reconstruction)
    labels[0] = f"PAGE {number}: ONLY TARGET"
    labels.insert(1, f"PAGE {number}: aligned reference layer only. SAME page, SAME panels")
    return dict(
        data, images=labels, restored_pages=[number], restored_boxes_1000=boxes, target_pages=1
    ), frames
