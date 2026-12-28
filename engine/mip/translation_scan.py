"""Offline line detection, CTC recognition and page geometry for the translation pilot."""
import re

import cv2
import numpy as np
from PIL import Image, ImageOps

from .runtime import digest, local

SCANNER = "manga-lines/2"
HAN = re.compile(r"[\u3400-\u9fff]")
KANA = re.compile(r"[\u3041-\u30fa]")
LATIN = re.compile(r"[A-Za-z]")
PANELS = "e66667bc6d5f00013ff27efc15d21e521825369d44dfd5d7f6e43cda2ca512b7"


def image(path):
    with Image.open(path) as im:
        if im.width * im.height > 32_000_000 or im.format not in ("JPEG", "PNG", "WEBP"):
            raise ValueError("Нужен PNG, JPG или WebP до 32 Мп")
        return np.array(ImageOps.exif_transpose(im).convert("RGB"))


def script(text):
    han = len(HAN.findall(text))
    kana = len(KANA.findall(text))
    latin = len(LATIN.findall(text))
    if latin > 3 * (han + kana) and latin >= 5:
        return "en"
    if kana > max(0, han // 10):
        return "ja"
    if len(re.findall(r"[\uac00-\ud7af]", text)) > max(1, han):
        return "ko"
    if han and han * 3 > latin:
        return "zh"
    if len(re.findall("[А-Яа-яЁё]", text)) > latin:
        return "ru"
    return "en" if latin else "und"


def union(rows):
    x, y, r, b = zip(*(a["box"] for a in rows))
    return [min(x), min(y), max(r), max(b)]


def session(path):
    import onnxruntime as rt
    opts = rt.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    return rt.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def decode(net, alphabet, crop):
    h, w = crop.shape[:2]
    width = max(16, min(1600, round(w * 48 / h)))
    img = cv2.resize(crop, (width, 48)).astype("f") / 127.5 - 1
    result = net.run(None, {net.get_inputs()[0].name: img.transpose(2, 0, 1)[None]})[0][0]
    if result.shape[-1] != len(alphabet) or not np.isfinite(result).all():
        raise ValueError("Некорректный результат OCR")
    ids = result.argmax(axis=1)
    pick = np.flatnonzero((ids != 0) & (ids != np.r_[-1, ids[:-1]]))
    return "".join(alphabet[ids[i]] for i in pick).strip(), (
        round(float(result[pick, ids[pick]].mean()), 4) if len(pick) else 0
    )


def detect(net, src, side=1280):
    h, w = src.shape[:2]
    scale = side / max(h, w)
    ww, hh = [max(32, round(v * scale / 32) * 32) for v in (w, h)]
    a = cv2.resize(src, (ww, hh)).astype("f") / 255.
    a = (a - np.float32([.485,.456,.406])) / np.float32([.229,.224,.225])
    m = net.run(None, {net.get_inputs()[0].name: a.transpose(2,0,1)[None]})[0][0,0]
    out = []
    for c in cv2.findContours(np.uint8(m > .15), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, dx, dy = cv2.boundingRect(c)
        if min(dx, dy) < 3 or dx * dy > .4 * m.size:
            continue
        mask = np.zeros((dy, dx), "uint8")
        cv2.fillPoly(mask, [c - [x, y]], 1)
        prob = cv2.mean(m[y:y+dy, x:x+dx], mask)[0]
        if prob < .25:
            continue
        pad = 1.48 * max(1,cv2.contourArea(c)) / max(1,cv2.arcLength(c, True))
        x0, y0, x1, y1 = [round(v * s) for v,s in zip((x-pad, y-pad, x+dx+pad, y+dy+pad),
                                                     (w/m.shape[1], h/m.shape[0])*2)]
        if min(x1-x0, y1-y0) < 8:
            continue
        out.append(([max(0,x0),max(0,y0),min(w,x1),min(h,y1)], round(prob,4)))
    return sorted(out, key=lambda a:a[0][1])[:600]


class Scanner:
    def __init__(self, root, paths):
        self.det = session(paths['det.onnx'])
        self.rec = session(paths['rec.onnx'])
        self.en = session(paths['en.onnx'])
        self.abc = [''] + paths['symbols.txt'].read_text('utf-8-sig').splitlines() + [' ']
        lines = paths['en.yml'].read_text("utf-8-sig").split("character_dict:")[-1].splitlines()
        values = [s[4:] for s in lines if s.startswith("  - ")]
        self.latin = [''] + [s[1:-1].replace("''","'") if s.startswith("'") else s for s in values] + [' ']
        path = local(root, root/"models/panels.onnx")
        if digest(path) != PANELS:
            raise ValueError("Неверная версия детектора панелей")
        self.panels = session(path)

    def scan(self, rgb):
        from .panel_structure import recover
        import layout
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        frames, captions = layout.layout(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY), session=self.panels)
        panel_map = recover(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),frames,session=self.panels)
        rows = []
        proposals = detect(self.det, img, 1280) + detect(self.det, img, 960)
        for box, score in proposals:
            x,y,r,b = box
            patch = img[y:b,x:r]
            vert = (b-y) > (r-x) * 1.18
            if vert:
                patch = cv2.rotate(patch,cv2.ROTATE_90_COUNTERCLOCKWISE)
            text, conf = decode(self.rec,self.abc,patch)
            en, quality = decode(self.en,self.latin,patch)
            if not (text or en):
                continue
            rows.append(dict(box=box,score=score,vertical=vert,text=text,conf=conf,
                             en=en,quality=quality))
        return dict(scanner=SCANNER, size=[rgb.shape[1],rgb.shape[0]],panels=frames,
                    captions=captions, panel_map=panel_map, lines=rows)
