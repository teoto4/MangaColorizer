"""An opt-in, reviewed text layer. No OCR guess authorizes painting over an image."""
from pathlib import Path
import uuid

import numpy as np
from PIL import Image, ImageDraw

from . import translation_letter as letter
from . import translation_scan as scan
from .translation_export import store_png, verify
from .translation_job import put
from .runtime import digest, fingerprint, local


VERSION = "reading-plates/1"
STYLES = {
    # background, lettering, optional outline
    "paper": (None, (24, 21, 28), None),
    "rose": (None, (181, 24, 96), None),
    "caption": ((255, 254, 250), (18, 19, 26), (49, 42, 48)),
    "inset": ((25, 22, 32), (255, 251, 247), (236, 220, 228)),
    "night": ((10, 9, 15), (255, 253, 251), None),
    "title": ((174, 12, 72), (255, 255, 255), (255, 255, 255)),
}


def region(item, width, height):
    box = item.get("box")
    if (item.get("reviewed") is not True or not isinstance(box, list) or
            len(box) != 4 or any(type(i) is not int for i in box)):
        raise ValueError("Размещение требует сверки с оригиналом")
    x, y, r, b = box
    if not (0 <= x < r <= width and 0 <= y < b <= height and
            (r-x)*(b-y) <= width*height*.145):
        raise ValueError("Недопустимый размер или положение подписи")
    if (item.get("style") not in STYLES or not isinstance(item.get("text"), str)
            or not item["text"].strip() or len(item["text"]) > 1200):
        raise ValueError("Пустая реплика или неизвестный стиль")
    return box


def paper(tile):
    # A sampled paper tone avoids a pure-white strip on shaded bubbles.
    # No flood-fill or automatic mask extension outside approved rectangles.
    light = tile.min(axis=2)
    flat = tile[(light >= 193) & (np.ptp(tile, axis=2) < 44)]
    if len(flat) < light.size * .26:
        raise ValueError("Подпись на рисунке требует отдельного стиля")
    return np.median(flat, axis=0).round().astype("uint8")


def review_wrap(text, font, width, breaks):
    """Use only the optional break points approved for this edition."""
    words = []
    split = []
    for key in text.split():
        word = key
        offsets = sorted(set(breaks.get(key, [])), reverse=True)
        if any(type(x) is not int or x < 2 or x > len(word)-2 for x in offsets):
            raise ValueError("Недопустимый перенос")
        if not offsets and font.getlength(word) > width:
            return None
        while font.getlength(word) > width:
            cut = next((k for k in offsets if font.getlength(word[:k]+'-') <= width), None)
            if cut is None:
                return None
            split.append(len(words))
            words.append(word[:cut]+'-')
            word = word[cut:]
            offsets = [k-cut for k in offsets if k > cut+1]
        words.append(word)
    if not words or len(words) > 200:
        return None
    best = [None]*len(words)+[(0., [])]
    for i in reversed(range(len(words))):
        for j in range(i, len(words)):
            line = ' '.join(words[i:j+1])
            l, _, r, _ = font.getbbox(line)
            if r-l > width:
                break
            if best[j+1]:
                cost, tail = best[j+1]
                cost += .45 + (1.-(r-l)/width)**2
                if len(words[j]) < 3 and j+1 < len(words):
                    cost += .4
                if not best[i] or cost < best[i][0]:
                    best[i] = cost, [line]+tail
            if j in split:
                break
    return best[0][1] if best[0] else None


def typeset(text, width, height, fonts, max_size, breaks=None):
    """Choose real line breaks first. Condense only the type, never the source image."""
    tight = letter.fit(text, width, height, fonts, minimum=12, maximum=max_size)
    if tight and all(not s.endswith('-') for s in tight[1]["lines"]):
        return tight
    best, quality = None, float("-inf")
    for scale in (1., .90, .80):
        wide = round(width/scale)
        for font_name in ("PT_Sans-Narrow-Web-Bold.ttf", "BalsamiqSans-Bold.ttf"):
            for size in range(min(max_size, round(height*.92)), 11, -1):
                font = letter.typeface(fonts[font_name], size)
                lines = (review_wrap(text, font, wide-2, breaks) if breaks is not None
                         else letter.wrap(text, font, wide-2))
                if not lines:
                    continue
                boxes = [font.getbbox(t) for t in lines]
                pitch = max(round(size*1.10), max(b-y+2 for _, y, _, b in boxes))
                top = min(i*pitch+y for i, (_, y, _, _) in enumerate(boxes))
                end = max(i*pitch+b for i, (_, _, _, b) in enumerate(boxes))
                if end-top > height-1:
                    continue
                splits = [i for i, s in enumerate(lines) if s.endswith('-')]
                invalid = any(sum(c.isalpha() for c in lines[i+1].split()[0]) < 2
                              for i in splits if i+1 < len(lines))
                score = (size*(.84+.16*scale) - 7*(1.-scale)
                         - 7.5*len(splits) - 5.5*bool(splits) - 25*invalid)
                if score > quality:
                    layer = Image.new("L", (wide, height))
                    pen = ImageDraw.Draw(layer)
                    for i, (line, (x, _, r, _)) in enumerate(zip(lines, boxes)):
                        pen.text(((wide-r-x)//2, (height-end+top)//2-top+i*pitch), line,
                                 font=font, fill=255)
                    mask = layer.resize((width, height), Image.Resampling.LANCZOS)
                    best = np.asarray(mask), dict(font=font_name, px=size, lines=lines,
                                                  horizontal=width/wide)
                    quality = score
                if not splits:
                    break
    return best or (tight if breaks is None else None)


def compose(source, rows, fonts):
    h, w = source.shape[:2]
    canvas = source.copy()
    mask = np.zeros((h, w), dtype="uint8")
    metrics = []
    for i, row in enumerate(rows):
        try:
            x, y, r, b = region(row, w, h)
            if np.any(mask[y:b, x:r]):
                raise ValueError("Ложится поверх другой подписи")
            bg, fg, edge = STYLES[row["style"]]
            pad = 5 if edge else 2
            tile = canvas[y:b, x:r]
            rect = (r-x-2*pad, b-y-2*pad)
            if min(rect) < 12:
                raise ValueError("Слишком тесная область")
            placed = typeset(row["text"], *rect, fonts, max(22, round(w*(.027 if rect[0] > 420 else .023))), row.get("breaks"))
            if not placed:
                raise ValueError("Увеличьте область или сократите реплику")
            alpha, style = placed
            tile[:] = paper(tile) if bg is None else bg
            if edge:
                image = Image.fromarray(tile)
                ImageDraw.Draw(image).rectangle((0, 0, r-x-1, b-y-1), outline=edge, width=2)
                tile[:] = np.asarray(image)
            inner = tile[pad:-pad, pad:-pad]
            a = alpha[:, :, None].astype("f")/255
            inner[:] = np.rint(inner*(1-a)+np.asarray(fg)*a).astype("uint8")
            mask[y:b, x:r] = 255
            metrics.append(dict(position=i+1, box=row["box"], style=row["style"], **style))
        except ValueError as exc:
            raise ValueError(f"Реплика {i+1} · {exc}") from exc
    return canvas, mask, metrics


def export(root, files, manifest, folder, fonts):
    """Use the exact original order. Only publish a complete, verified new directory."""
    if not files or len(files) != len(manifest):
        raise ValueError("Неполная глава")
    dest = local(root/"Result", Path(folder))
    if dest.exists():
        raise FileExistsError(dest)
    stage = dest.parent/(".partial-"+uuid.uuid4().hex)
    for name in ("Reading", "Masks", "Details"):
        (stage/name).mkdir(parents=True, exist_ok=False)
    report = []
    for number, (path, record) in enumerate(zip(files, manifest, strict=True), 1):
        path = local(root/"input", path)
        sha = digest(path)
        if record.get("sha256") != sha or record.get("number") != number:
            raise ValueError(f"Подменена страница {number}")
        src = scan.image(path)
        rows = record["rows"]
        if not rows and not record.get("no_dialogue"):
            raise ValueError(f"Требуется сверить страницу {number}")
        dst, mask, layout = compose(src, rows, fonts)
        tag = f"{number:03}"
        image = stage/"Reading"/(tag+".png")
        marked = stage/"Masks"/(tag+".png")
        store_png(image, dst)
        store_png(marked, mask)
        checked = verify(image, src, mask)
        if digest(path) != sha:
            raise ValueError(f"Изменилась страница {number}")
        details = stage/"Details"/(tag+".json")
        put(details, dict(record=record, layout=layout))
        report.append(dict(page=number, source=sha, mask=digest(marked), count=len(layout),
                           details=digest(details), **checked))
    recipe = dict(version=VERSION, renderer=digest(Path(__file__)), fit=digest(Path(letter.__file__)),
                  fonts={p.name:digest(p) for p in fonts.values() if p.suffix.lower()==".ttf"})
    put(stage/"Edition.json", dict(edition=fingerprint([recipe, report]), recipe=recipe, pages=report))
    stage.rename(dest)
    return dest
