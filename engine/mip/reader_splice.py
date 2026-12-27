"""Cross-read whole printed Russian words split at line ends. Worker only.

The image remains read-only. Keep the printed dash and any terminal
punctuation. Do not repair characters using a dictionary, return text, or
infer that the object mentioned in a word is visibly present.
"""

import math
import re
import unicodedata

import cv2
import numpy as np

VERSION = "splice-ru/1"
LIMIT = 8
HEIGHT = 38
GAP = 3
HYPHENS = str.maketrans({ch: "-" for ch in "‐‑‒–—―"})


def _token(text):
    if not isinstance(text, str) or not 1 <= len(text) <= 64:
        return ""
    text = unicodedata.normalize("NFC", text.strip()).upper().translate(HYPHENS)
    return text.replace("…", "...")


def _chains(block):
    chain = []
    for join in block["joins"]:
        if join["rule"] != "line_end_hyphen":
            continue
        a, b = join["left"], join["right"]
        if chain and chain[-1] != a:
            yield chain
            chain = []
        if not chain:
            chain.append(a)
        chain.append(b)
    if chain:
        yield chain


def _adjacent(a, b):
    h, k = a[3] - a[1], b[3] - b[1]
    return (
        0.72 * h <= k <= 1.4 * h
        and 0 <= b[1] - a[3] < max(h, k)
        and max(a[0], b[0]) < min(a[2], b[2])
    )


def _strip(gray, pieces):
    parts = []
    previous = None
    h, w = gray.shape
    for piece in pieces:
        rect = piece["box"]
        x, y, r, b = rect
        if not (0 <= x < r <= w and 0 <= y < b <= h and 9 <= b - y <= 172):
            return None
        if previous is not None and not _adjacent(previous, rect):
            return None
        previous = rect
        width = round(HEIGHT * (r - x) / (b - y))
        if not 14 <= width <= 410:
            return None
        view = cv2.resize(gray[y:b, x:r], (width, HEIGHT), interpolation=cv2.INTER_CUBIC)
        ink = np.flatnonzero(view.min(axis=0) < 140)
        if ink.size < 8:
            return None
        parts.append(view[:, ink[0] : ink[-1] + 1])
    width = sum(view.shape[1] for view in parts) + (len(parts) - 1) * GAP
    if width > 680:
        return None
    strip = np.full((HEIGHT, width), 255, dtype=np.uint8)
    x = 0
    for view in parts:
        strip[:, x : x + view.shape[1]] = view
        x += view.shape[1] + GAP
    return strip


def _assess(strip, expected, *, recognize, predict, check):
    check()
    native = recognize(cv2.copyMakeBorder(strip, 17, 17, 17, 17, cv2.BORDER_CONSTANT, value=255))
    lines = native.get("lines") or []
    russian = native.get("language", "").lower() in {"ru", "ru-ru"}
    win = _token(lines[0].get("text")) if russian and len(lines) == 1 else ""
    variants = []
    for padding in (0.08, 0.22):
        check()
        vote = predict(strip, pad=padding)
        score = vote.get("ctc_mean")
        if type(score) in (float, int) and math.isfinite(score) and 0.8 <= score <= 1:
            variants.append(_token(vote.get("text")))
    check()
    # The two paddings are perturbations within one family, not two votes.
    windows = win == expected
    eslav = variants == [expected, expected]
    if windows and eslav:
        verdict = "corroborated"
    elif any(value and value != expected for value in (win, *variants)):
        verdict = "conflict"
    else:
        verdict = "uncertain"
    return dict(windows=windows, eslav=eslav, verdict=verdict)


def audit(gray, lines, blocks, *, recognize, predict, check):
    """Emit only IDs and support for an isolated, complete hyphenation chain."""
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("Expected a grayscale scan")
    items = {line["id"]: line for line in lines}
    if len(items) != len(lines):
        raise ValueError("Duplicate line")
    result, used = [], set()
    for block in blocks:
        seq = block["line_ids"]
        for ids in _chains(block):
            check()
            if not (
                2 <= len(ids) <= 3
                and not used.intersection(ids)
                and len(ids) == len(set(ids))
                and ids[0] in seq
            ):
                continue
            start = seq.index(ids[0])
            if seq[start : start + len(ids)] != ids:
                continue
            pieces = [items[i] for i in ids]
            if any(
                p.get("ambiguous")
                or p.get("stacked")
                or p.get("parent_box")
                or p.get("confidence") not in ("medium", "high")
                for p in pieces
            ):
                continue
            words = [_token(p["text"]) for p in pieces]
            if not all(re.fullmatch(r"[А-ЯЁ]{2,12}-", s) for s in words[:-1]):
                continue
            if not re.fullmatch(r"[А-ЯЁ]{2,12}[.!?,]{0,3}", words[-1]):
                continue
            strip = _strip(gray, pieces)
            if strip is None:
                continue
            vote = _assess(strip, "".join(words), recognize=recognize, predict=predict, check=check)
            used.update(ids)
            result.append(dict(ids=ids, **vote))
            if len(result) >= LIMIT:
                return result
    return result
