"""Verified in-memory eslav recognizer and Russian line votes. Worker only."""

from collections import defaultdict
from hashlib import sha256
import math
import re

import cv2
import numpy as np

from .reader_system import check, MAX_PIXELS, recognize
from .reader_votes import LETTER, canonical


MODEL = "PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx"
REVISION = "9a32171fc5718746875e1a261818884517975013"
WEIGHTS = "b3018ef2b09a0250b6e0c8e871c927098363e5fd4df890cc68e8358eb0aaf1bd"
CONFIG = "025039bac23eb4a308efcefa4d58eab3af440767815c6ba6938468bf6353ee5a"


def _alphabet(data):
    # Only the single-character list in the pinned file. No general YAML parser.
    rows = data.decode("utf-8").split("character_dict:\n", 1)[1].splitlines()
    values = []
    for row in rows:
        if not row.startswith("  - "):
            raise ValueError("Invalid alphabet")
        value = row[4:]
        if len(value) > 1 and value[0] == value[-1] == "'":
            value = value[1:-1].replace("''", "'")
        if len(value) != 1:
            raise ValueError("Invalid character")
        values.append(value)
    return [""] + values + [" "]


class Reader:
    def __init__(self, data, alphabet):
        check()
        if sha256(data).hexdigest() != WEIGHTS or sha256(alphabet).hexdigest() != CONFIG:
            raise ValueError("Untrusted model")
        self.symbols = _alphabet(alphabet)
        if len(self.symbols) != 519:
            raise ValueError("Unexpected character table")
        import onnxruntime as rt

        opts = rt.SessionOptions()
        opts.log_severity_level = 3
        opts.inter_op_num_threads = opts.intra_op_num_threads = 1
        opts.execution_mode = rt.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        self.session = rt.InferenceSession(
            data, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.version = rt.__version__
        self.key = self.session.get_inputs()[0].name
        if self.session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError("Unexpected ONNX provider")
        if self.session.get_outputs()[0].shape[-1] != len(self.symbols):
            raise ValueError("Unexpected output alphabet")
        check()

    def predict(self, crop, pad=0.15, stretch=1.0):
        """One grayscale line. Score is the mean retained CTC step, uncalibrated."""
        check()
        h, w = crop.shape
        margin = max(0, round(pad * h))
        pixels = cv2.copyMakeBorder(
            crop, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255
        )
        width = min(960, max(8, math.ceil(48 * stretch * pixels.shape[1] / pixels.shape[0])))
        small = cv2.resize(pixels, (width, 48), interpolation=cv2.INTER_LINEAR)
        x = np.zeros((1, 3, 48, max(320, width)), np.float32)
        x[:, :, :, :width] = small.astype(np.float32) / 127.5 - 1.0
        result = self.session.run(None, {self.key: x})[0][0]
        if not np.isfinite(result).all():
            raise ValueError("Non-finite model output")
        best = result.argmax(axis=1)
        keep = (best != 0) & np.r_[True, best[1:] != best[:-1]]
        letters = "".join(self.symbols[i] for i in best[keep])
        scores = result[keep, best[keep]]
        return dict(
            text=letters.strip(),
            ctc_mean=round(float(scores.mean()), 5) if len(scores) else 0.0,
            ctc_min=round(float(scores.min()), 5) if len(scores) else 0.0,
        )


def recognize_lines(gray, proposals, height=38, stretch=1.0):
    """Return one raw hypothesis per candidate, independent of global layout."""
    if not proposals:
        return []
    size = int(round(1.70 * height))
    top = (size - height) // 2
    border = max(20, height // 2)
    max_width = 1000 - 2 * border
    crops = []
    for item in proposals:
        left, t, r, b = item["box"]
        crop = gray[t:b, left:r]
        if item.get("negative", False):
            crop = 255 - crop
        width = min(max_width, max(1, round(height * stretch * (r - left) / (b - t))))
        crops.append((crop, width))
    size_x = 2 * border + max(w for _, w in crops)
    chunk = min(3200 // size, MAX_PIXELS // (size * size_x))
    if chunk < 1:
        raise ValueError("Text-line scale too large")
    result = []
    for start in range(0, len(crops), chunk):
        check()
        batch = crops[start : start + chunk]
        canvas = np.full((size * len(batch), size_x), 255, np.uint8)
        for index, (crop, w) in enumerate(batch):
            y = index * size + top
            x = (size_x - w) // 2
            canvas[y : y + height, x : x + w] = cv2.resize(
                crop, (w, height), interpolation=cv2.INTER_CUBIC
            )
        rows = [[] for _ in batch]
        for line in recognize(canvas)["lines"]:
            for word in line["words"]:
                left, t, r, b = word["box"]
                i = (t + b) // (2 * size)
                if (
                    0 <= i < len(rows)
                    and b - t <= size * 1.1
                    and t >= i * size - 2
                    and b <= (i + 1) * size + 2
                ):
                    rows[i].append((left, word["text"]))
        result += [" ".join(text for _, text in sorted(row)) for row in rows]
    return result


def _glyphs(gray, box):
    left, t, r, b = box
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (gray[t:b, left:r] < 135).astype(np.uint8)
    )
    # Restrict to full-height, separated glyphs. Skip dots, hyphens and short stems.
    components = [
        k for k in range(1, n) if stats[k, 3] >= 0.72 * (b - t) and stats[k, 2] >= 0.16 * (b - t)
    ]
    shapes = []
    for k in sorted(components, key=lambda i: stats[i, 0]):
        x, y, w, h, area = stats[k].tolist()
        samples = (labels[y : y + h, x : x + w] == k).astype(np.float32)
        shapes.append(cv2.resize(samples, (20, 24), interpolation=cv2.INTER_AREA))
    return shapes


def _words(item, count):
    options = defaultdict(list)
    for vote in item["evidence"]:
        token = canonical(vote["text"])
        chars = "".join(LETTER.findall(token))
        if len(chars) == count and re.fullmatch(r"[А-ЯЁ ]+[-.,!?]*", token):
            options[chars].append(token)
    return dict(options)


def add_page_evidence(gray, items):
    """One pass. Never use a derived prediction as a source for another."""
    check()
    entries = []
    examples = []
    for item in items:
        if item.get("mark_hint"):
            continue
        masks = _glyphs(gray, item["box"])
        if not (1 <= len(masks) <= 24):
            continue
        words = _words(item, len(masks))
        entries.append((item, masks, words))
        for index, col in enumerate(zip(*words.keys())):
            # Only anchor characters on which all valid-length hypotheses agree.
            if len(set(col)) == 1 and len(masks) >= 2:
                examples.append((item["id"], index, col[0], masks[index]))
    if len(examples) < 6 or len(examples) > 1024:
        return
    for item, masks, words in entries:
        check()
        if len(words) == 1:
            continue
        if not words and len(masks) > 5:
            continue
        if (
            not words
            and item["method"] != "singleton"
            and not any(
                v["text"].isalpha() and len(v["text"]) == len(masks) for v in item["evidence"]
            )
        ):
            continue
        nearest = []
        pattern = []
        for i, mask in enumerate(masks):
            possible = {candidate[i] for candidate in words}
            if len(possible) == 1:
                pattern.append(next(iter(possible)))
                continue
            pool = sorted(
                (float(np.mean((mask - ref) ** 2)), glyph, src, index)
                for src, index, glyph, ref in examples
                if src != item["id"]
            )
            if not pool:
                break
            dist, found, anchor, anchor_index = pool[0]
            other = next((d for d, ch, _, _ in pool if ch != found), 1.0)
            if (possible and found not in possible) or dist > 0.072 or other - dist < 0.027:
                break
            nearest.append(
                dict(
                    position=i,
                    glyph=found,
                    anchor=anchor,
                    anchor_index=anchor_index,
                    mse=round(dist, 5),
                    gap=round(other - dist, 5),
                )
            )
            pattern.append(found)
        if len(pattern) != len(masks) or not nearest:
            continue
        word = "".join(pattern)
        if words and word not in words:
            continue
        token = words[word][0] if words else word
        item["evidence"].append(
            dict(
                text=token,
                source="glyph.page",
                anchors=nearest,
                mode="tie_break" if words else "shape_only",
            )
        )
