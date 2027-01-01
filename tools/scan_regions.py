"""Detect local monochrome scan damage. 1 = white, 2 = black, 3 = grid."""

from functools import lru_cache
import os
from pathlib import Path

import cv2 as cv
import numpy as np
import onnxruntime as ort


@lru_cache(maxsize=2)
def model(path):
    so = ort.SessionOptions()
    # Detection now runs on the whole selection before reading starts.
    # Keep LaMa at its original setting and reserve half the logical CPUs.
    budget = max(1, (os.cpu_count() or 4) // 2)
    so.intra_op_num_threads = min(8, budget) if Path(path).name == "detector.onnx" else 2
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


@lru_cache(maxsize=1)
def anchors():
    boxes = []
    r = np.sqrt([0.5, 1, 2])
    for step in (4, 8, 16, 32, 64):
        axis = np.arange(0, 1024, step)
        y, x = np.meshgrid(axis, axis, indexing="ij")
        centers = np.stack([y, x], axis=-1).reshape(-1, 1, 2)
        half = step * 4 * np.stack([1 / r, r], axis=-1)
        boxes.append(np.concatenate([centers - half, centers + half - 1], axis=2).reshape(-1, 4))
    return np.vstack(boxes).astype("f")[None] / 1023


def _starts(length):
    # Even spacing avoids a tiny final strip. Interior neighbours overlap >=128 px.
    if length <= 1024:
        return [0]
    span = length - 1024
    steps = (span + 895) // 896
    return [round(i * span / steps) for i in range(steps + 1)]


def predict(sess, g):
    """Use only native pixels. Return each detection in the source coordinate system."""
    for y in _starts(g.shape[0]):
        for x in _starts(g.shape[1]):
            tile = g[y : y + 1024, x : x + 1024]
            for kind, left, top, mask in _detect_tile(sess, tile):
                yield kind, x + left, y + top, mask


def _detect_tile(sess, g):
    h, b = g.shape
    j, i = (1024 - h) // 2, (1024 - b) // 2
    raw = np.zeros((1, 1024, 1024, 3), np.float32)
    raw[0, j : j + h, i : i + b, :] = g[:, :, None]
    raw -= np.array([123.7, 116.8, 103.9], np.float32)
    meta = np.array([[0, h, b, 3, 1024, 1024, 3, j, i, j + h, i + b, 1, 0, 0, 0]], "f")
    det, masks = sess.run(None, dict(zip([x.name for x in sess.get_inputs()], [raw, meta, anchors()])))
    for k, (y, x, y2, x2, c, conf) in enumerate(det[0]):
        if c not in (1, 2) or conf < 0.88:
            continue
        # The box is normalized to the padded tensor. Undo padding, then clip to the scan.
        top, left, bottom, right = (
            np.rint(np.array([y, x, y2, x2]) * 1023 - [j, i, j - 1, i - 1]).astype(int).tolist()
        )
        y0, x0, y1, x1 = max(0, top), max(0, left), min(h, bottom), min(b, right)
        if y0 >= y1 or x0 >= x1:
            continue
        # The detector outputs a coarse mask in box coordinates. Only its logits
        # are projected, never the input pixels. Clip after mapping to avoid a stretch.
        mask = cv.resize(masks[0, k, :, :, int(c)], (right - left, bottom - top)) > 0.5
        mask = mask[y0 - top : y1 - top, x0 - left : x1 - left]
        yield int(c), x0, y0, mask


def bar(gray, mask):
    # Require both a detector hit and an elongated, almost uniform interior.
    values = gray[mask]
    light = (values >= 218).mean()
    dark = (values <= 37).mean()
    if max(light, dark) < 0.54:
        return None
    island = gray >= 202 if light > dark else gray <= 53
    core = np.uint8(island & mask)
    n, labels, stats, _ = cv.connectedComponentsWithStats(core)
    keep = np.zeros_like(core)
    for i in range(1, n):
        if stats[i, 4] < max(22, values.size * 0.055):
            continue
        points = cv.findNonZero(np.uint8(labels == i))
        w, h = cv.minAreaRect(points)[1]
        if min(w, h) >= 2 and max(w, h) >= 1.48 * min(w, h):
            keep[labels == i] = 1
    if keep.sum() < values.size * 0.34:
        return None
    # Cover compression fringes, prevent expansion into connected gutters.
    kernel = np.ones((3, 3), np.uint8)
    near = cv.dilate(keep, kernel, iterations=3)
    fill = cv.morphologyEx(near & island, cv.MORPH_CLOSE, kernel)
    return (1 if light > dark else 2), cv.dilate(fill, kernel).astype(bool)


def has_grid(gray, mask):
    # Pixelation produces aligned steps in *both* directions.
    if min(gray.shape) < 14 or mask.sum() < 130:
        return False
    inside = cv.erode(mask.astype("uint8"), np.ones((3, 3), np.uint8))
    for axis in (0, 1):
        diff = np.minimum(55, abs(np.diff(gray.astype("f"), axis=axis)))
        weights = (diff * np.take(inside, range(1, gray.shape[axis]), axis=axis)).sum(axis=1 - axis)
        if weights.sum() < 100:
            return False
        periods = np.arange(4, min(49, len(weights) * 0.45), 0.2)
        waves = np.exp(2j * np.pi * np.arange(len(weights)) / periods[:, None])
        if np.max(abs((waves * weights).sum(axis=1))) / weights.sum() < 0.08:
            return False
    return True


def classify(g, detections):
    labels = np.zeros_like(g)
    for cls, x, y, mask in detections:
        if mask.sum() < 32:
            continue
        h, w = mask.shape
        rect = np.s_[y : y + h, x : x + w]
        if cls == 1:
            part = bar(g[rect], mask)
            if part:
                kind, pixels = part
                labels[rect][pixels] = kind
        elif cls == 2 and has_grid(g[rect], mask):
            labels[rect][mask & (labels[rect] == 0)] = 3
    return labels


def _protect_ink(gray, labels):
    # At native scale, high-confidence dark ink is sometimes mistaken for a bar.
    # Require either a clean rectangle or a nearby parallel strip for ambiguous ink.
    contours, _ = cv.findContours(np.uint8(labels == 2), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    bars = []
    for contour in contours:
        (x, y), (a, b), angle = cv.minAreaRect(contour)
        bars.append((x, y, max(a, b), angle + (90 if b > a else 0)))
    for index, contour in enumerate(contours):
        x, y, length, angle = bars[index]
        if any(
            i != index
            and abs((angle - theta + 90) % 180 - 90) <= 25
            and (x - cx) ** 2 + (y - cy) ** 2 <= (1.5 * max(length, span)) ** 2
            for i, (cx, cy, span, theta) in enumerate(bars)
        ):
            continue
        l, t, w, h = cv.boundingRect(contour)
        area = labels[t : t + h, l : l + w]
        inside = np.zeros_like(area)
        cv.drawContours(inside, [contour], 0, 1, cv.FILLED, offset=(-l, -t))
        dark = (area == 2) & (inside != 0)
        core = dark & (gray[t : t + h, l : l + w] <= 53)
        points = cv.findNonZero(np.uint8(core))
        if points is not None:
            a, b = cv.minAreaRect(points)[1]
            if core.sum() >= 0.8 * (a + 1) * (b + 1):
                continue
        area[dark] = 0


def _check_grid(session, gray, labels):
    # A grid can be split by the window boundary. Check those regions again with
    # a recentered, reflected view. Invert x exactly. The page itself never flips.
    confirmed = labels == 3
    if not confirmed.any():
        return
    for rect, _ in windows(confirmed, 1024):
        patch = gray[rect]
        for kind, x, y, mask in _detect_tile(session, patch[:, ::-1]):
            if kind != 2 or mask.sum() < 130:
                continue
            h, w = mask.shape
            left = patch.shape[1] - x - w
            candidate = mask[:, ::-1]
            area = np.s_[y : y + h, left : left + w]
            overlap = confirmed[rect][area] & candidate
            if overlap.sum() < 0.25 * candidate.sum() or not has_grid(patch[area], candidate):
                continue
            target = labels[rect][area]
            target[candidate & (target == 0)] = 3


def detect(session, gray):
    labels = classify(gray, predict(session, gray))
    _protect_ink(gray, labels)
    _check_grid(session, gray, labels)
    return labels


def remaining_strips(gray, restored, labels):
    """Flag nearly unchanged solid cores, one connected strip at a time."""
    suspect = []
    for kind, name in ((1, "white"), (2, "black")):
        selected = np.uint8(labels == kind)
        contours, _ = cv.findContours(selected, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv.boundingRect(contour)
            if w * h < 64:
                continue
            rect = np.s_[y : y + h, x : x + w]
            region = np.zeros((h, w), np.uint8)
            cv.drawContours(region, [contour], 0, 1, cv.FILLED, offset=(-x, -y))
            before, after = gray[rect], restored[rect]
            core = (selected[rect] & region) != 0
            core &= (before >= 235) if kind == 1 else (before <= 20)
            if core.sum() < 64:
                continue
            solid = (after[core] >= 235) if kind == 1 else (after[core] <= 20)
            if solid.mean() >= 0.85:
                suspect.append(name)
                break
    return suspect


def windows(mask, side):
    """Cover sparse marks together. Never scale the source to match a model."""
    h, w = mask.shape
    pending = mask.astype(np.uint8)
    limit = side - side // 8
    while pending.any():
        _, _, boxes, _ = cv.connectedComponentsWithStats(pending)
        x, y, a, b, _ = max(boxes[1:], key=lambda box: box[4])
        l, t, r, d = x, y, x + min(a, limit), y + min(b, limit)
        for x, y, a, b, _ in sorted(boxes[1:], key=lambda box: abs(box[0] - l) + abs(box[1] - t)):
            if max(max(r, x + a) - min(l, x), max(d, y + b) - min(t, y)) <= limit:
                l, t, r, d = min(l, x), min(t, y), max(r, x + a), max(d, y + b)
        x = max(0, min((l + r - side) // 2, w - side))
        y = max(0, min((t + d - side) // 2, h - side))
        patch = np.s_[y : y + side, x : x + side]
        if not pending[patch].any():
            # A large diagonal or L-shaped island need not touch its top-left corner.
            point = int(pending.argmax())
            py, px = divmod(point, w)
            x = max(0, min(px - side // 2, w - side))
            y = max(0, min(py - side // 2, h - side))
            patch = np.s_[y : y + side, x : x + side]
        # Hold a small margin back on interior tile edges for the next window.
        edge = side // 24
        inner = np.s_[
            y + (edge if y else 0) : y + side - (edge if y + side < h else 0),
            x + (edge if x else 0) : x + side - (edge if x + side < w else 0),
        ]
        if not pending[inner].any():
            inner = patch
        take = np.zeros_like(pending[patch])
        iy, ix = inner
        take[iy.start - y : iy.stop - y, ix.start - x : ix.stop - x] = pending[inner]
        pending[inner] = 0
        yield patch, take.astype(bool)


def pad(patch, side):
    h, w = patch.shape
    return np.pad(patch, ((0, side - h), (0, side - w)), mode="edge")


def inpaint(session, gray, mask):
    src = np.repeat(gray[None, None], 3, axis=1).astype("f") / 255.0
    feeds = dict(zip([x.name for x in session.get_inputs()], (src, mask[None, None].astype("f"))))
    out = session.run(None, feeds)[0][0]
    if out.shape != (3, 512, 512) or not np.isfinite(out).all():
        raise ValueError("Некорректный результат Manga-LaMa.")
    return np.clip(np.rint(out.mean(axis=0) * 255), 0, 255).astype("uint8")
