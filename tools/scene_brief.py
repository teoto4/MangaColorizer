"""An explicit bridge from a completed private notebook to an isolated MOSS experiment."""
import argparse
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"engine"))
from mip.runtime import digest, fingerprint, local
from mip.scene_notes import VERSION, clean, image, read


def colour_word(colour):
    """Approximate language for a generator. Never replace the sampled RGB in the book."""
    import colorsys
    r, g, b = bytes.fromhex(colour[1:])
    h, s, v = colorsys.rgb_to_hsv(r/255, g/255, b/255)
    hue = h*360
    if v < .12:
        return "чёрный"
    if s < .045:
        if v > .94:
            return "белый"
        return "светло-серый" if v > .72 else "тёмно-серый" if v < .42 else "серый"
    if s < .14:
        tone = ("бежевый" if 15 <= hue < 65 else "серо-зелёный" if 65 <= hue < 165
                else "серо-голубой" if 165 <= hue < 246 else "серо-сиреневый"
                if 246 <= hue < 300 else "серо-розовый")
        return ("светлый " if v > .78 else "тёмный " if v < .43 else "")+tone
    if 11 <= hue < 44 and v < .65:
        return "тёмно-коричневый" if v < .42 else "коричневый"
    if 10 <= hue < 38 and v > .83 and s < .42:
        return "светло-персиковый" if v > .93 else "персиковый"
    if (hue >= 332 or hue < 11) and v < .56:
        return "бордовый"
    if 56 <= hue < 92 and v < .7:
        return "оливково-зелёный"
    if 24 <= hue < 46 and .6 <= v < .84:
        return "охристый"
    if hue < 12 or hue >= 346:
        tone = "розовый" if s < .49 else "красный"
    else:
        tone = next(t for edge, t in [
            (37, "оранжевый"), (48, "золотистый"), (69, "жёлтый"),
            (91, "салатовый"), (159, "зелёный"), (188, "бирюзовый"),
            (214, "голубой"), (249, "синий"), (292, "фиолетовый"),
            (326, "пурпурный"), (346, "розовый")] if hue < edge)
    return ("тёмный " if v < .48 else "светлый " if s < .44 and v > .78 else "")+tone


def proposal(root, notebook, page, source, scan, named=False, palette_only=False):
    path = local(root/"Logs/scene-memory", Path(notebook))
    doc = read(path)
    book = doc["book"]
    if (path.stem != doc["id"] or doc["id"] != book["id"] or
            doc["checksum"] != fingerprint(book) or path.parent.name != book["work"]
            or not book["complete"] or book["version"] != VERSION or not book["grayscale"]):
        raise ValueError("Нет проверенной записи наблюдений")
    file = local(root/"input", Path(source))
    gray = local(root/"Logs", Path(scan))
    matches = [r for r in book["records"] if r["page"] == page]
    if len(matches) != 1 or digest(file) != matches[0]["sha256"]:
        raise ValueError("Другой исходник")
    expected = ImageOps.grayscale(Image.fromarray(image(file)))
    with Image.open(gray) as drawing:
        if (drawing.mode != "L" or drawing.format != "PNG" or drawing.size != expected.size
                or not np.array_equal(np.asarray(drawing), np.asarray(expected))):
            raise ValueError("Нужен оригинальный серый лист без изменения линий")
    if digest(file) != matches[0]["sha256"]:
        raise ValueError("Изменился исходник")
    prior = {r["page"]:r["sha256"] for r in book["records"] if r["page"] < page}
    colours = {}
    for item in book["measurements"]:
        if item["page"] not in prior:
            continue
        if (prior[item["page"]] != item["sha256"] or item["evidence"] != "sampled"
                or not re.fullmatch(r"#[\da-fA-F]{6}", item["colour"])):
            raise ValueError("Неизвестный образец")
        colours[clean(item["label"], 90)] = item["colour"]
    # Don't pass dialogue, raw image instructions or generated colour names as ground truth.
    data = matches[0]["hypothesis"]
    if palette_only and not colours:
        raise ValueError("Нет замеров с предыдущих страниц")
    scene = "" if palette_only else clean(data["story"], 1600)
    if not scene and not palette_only:
        raise ValueError("Нет описания")
    text = ("comic. Раскрась в естественных цветах. Сохрани кадры, позы, линии и текст. " + scene[:235]).rstrip()
    if colours:
        text += " Цвета повторяющихся объектов из прошлого кадра. "
        for label, colour in list(colours.items())[:12]:
            patch = label+" "+(colour_word(colour) if named else colour)+". "
            if len(text+patch) <= (600 if named else 480):
                text += patch
    else:
        text = ("comic. Раскрась в естественных цветах. Сохрани кадры, позы, линии и текст. "+
                clean(data["materials"], 1600)[:238]+" "+
                " ".join(clean(x, 680) for x in data["cast"][:1])[:160])
    if any(t in text for t in ("<|", "|>", "\0")):
        raise ValueError("Управляющие знаки в описании")
    return text.strip()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Собрать гипотезу для отдельного теста. Без генерации")
    cli.add_argument("--notebook", required=True, help="Запись относительно Logs/scene-memory")
    cli.add_argument("--page", required=True, type=int)
    cli.add_argument("--source", required=True, help="Страница относительно input")
    cli.add_argument("--scan", required=True, help="Серый PNG относительно Logs")
    cli.add_argument("--named", action="store_true", help="Заменить коды цветов приблизительными названиями")
    cli.add_argument("--palette-only", action="store_true", help="Исключить пересказ, передать только прошлые образцы")
    print(proposal(ROOT, **vars(cli.parse_args())))
