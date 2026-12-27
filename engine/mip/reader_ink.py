"""Find near-horizontal Russian text on the original. No dictionary or trained detector."""

from collections import defaultdict
import re
from statistics import median

import cv2
import numpy as np

from .reader_system import check, MAX_PIXELS, Deferred
from .reader_votes import union


def empty_frames(components):
    # Three or more identical hollow rectangles are common screen decoration.
    if len(components) < 3 or len({piece.shape for piece in components}) != 1:
        return False
    first = components[0]
    h, w = first.shape
    return (
        h > 5
        and w > 5
        and first[[0, -1], :].all()
        and first[:, [0, -1]].all()
        and not first[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3].any()
        and all(np.array_equal(first, part) for part in components[1:])
    )


def refine(gray, labels, stats, item):
    """Match detached dots to nearby thin stems. Return False for empty frames."""
    left, t, r, b = item["box"]
    h = b - t
    ids = np.unique(labels[t:b, left:r])
    stems, pieces = [], []
    for k in ids[ids != 0]:
        x, y, w, hh, area = stats[k].tolist()
        if x >= left and y >= t and x + w <= r and y + hh <= b and hh >= 0.60 * h:
            stems.append((x, y, w, hh))
            pieces.append(labels[y : y + hh, x : x + w] == k)
    if empty_frames(pieces):
        return False
    if not (2 <= len(stems) <= 3 and r - left <= 1.90 * h):
        return True
    pad = round(0.25 * h)
    search = np.unique(
        labels[t + round(0.60 * h) : b + round(0.60 * h), max(0, left - pad) : r + pad]
    )
    dots = []
    for k in search[search != 0]:
        x, y, w, hh, area = stats[k].tolist()
        if (
            0.09 * h <= w <= 0.37 * h
            and 0.13 * h <= hh <= 0.44 * h
            and area >= 0.33 * w * hh
            and 0.36 <= w / hh <= 1.45
        ):
            dots.append((x, y, w, hh))
    if len(dots) != len(stems):
        return True
    marks = ""
    for (x, y, w, hh), (dx, dy, dw, dh) in zip(sorted(stems), sorted(dots)):
        if not (
            0 <= dy - y - hh <= 0.39 * hh
            and x - 0.35 * hh <= dx + dw / 2 <= x + w
            and 0.24 <= w / hh <= 1.34
        ):
            return True
        marks += "!" if w / hh <= 0.63 else "?"
    if "!" in marks:
        item["box"] = [
            min(left, min(x for x, _, _, _ in dots)),
            t,
            max(r, max(x + w for x, _, w, _ in dots)),
            max(b, max(y + hh for _, y, _, hh in dots)),
        ]
        item["mark_hint"] = marks
    return True


def check_terminal_dots(gray, box, reading):
    """Only recount dots beside an OCR-supported exclamation mark."""
    token = reading["text"]
    if not re.search(r"\.+!$", token):
        return
    left, t, r, b = box
    h = b - t
    _, _, stats, _ = cv2.connectedComponentsWithStats((gray[t:b, left:r] < 135).astype(np.uint8))
    marks, stems = [], []
    for x, y, w, hh, area in stats[1:].tolist():
        if x < 0.4 * (r - left):
            continue
        if (
            0.07 * h <= w <= 0.30 * h
            and 0.13 * h <= hh <= 0.35 * h
            and y + hh >= 0.91 * h
            and area >= 0.43 * w * hh
        ):
            marks.append((x, y, w, hh))
        if 0.50 * h <= hh <= 0.82 * h and w < 0.6 * hh and x + w >= r - left - 0.16 * h:
            stems.append((x, y, w, hh))
    if not 2 <= len(marks) <= 4 or len(stems) != 1:
        return
    marks.sort()
    gaps = [p[0] - q[0] for p, q in zip(marks[1:], marks)]
    x, y, w, hh = stems[0]
    if (
        min(gaps) < 0.14 * h
        or max(gaps) > 0.43 * h
        or max(gaps) - min(gaps) > 0.12 * h
        or abs(marks[-1][0] - x) > 0.25 * h
        or not (0 < marks[-1][1] - y - hh < 0.31 * h)
    ):
        return
    suffix = "." * (len(marks) - 1) + "!"
    amended = re.sub(r"\.+!$", suffix, token)
    if amended != token:
        reading.update(
            text=amended,
            confidence="low",
            before_dot_count=token,
            dot_boxes=[[left + x, t + y, left + x + w, t + y + hh] for x, y, w, hh in marks],
        )
        reading["supported_by"].append("geometry.dot_count")


def ellipses(labels, stats, item):
    """Look below a text line for three aligned dots on an otherwise empty row."""
    left, t, r, b = item["box"]
    h = b - t
    cx = (left + r) / 2
    region = labels[b + round(0.55 * h) : b + round(1.7 * h), max(0, round(cx - h)) : round(cx + h)]
    dots = []
    for k in np.unique(region):
        x, y, w, hh, area = stats[k].tolist()
        if (
            0.07 * h <= w <= 0.27 * h
            and 0.11 * h <= hh <= 0.33 * h
            and 0.38 <= w / hh <= 1.34
            and area >= 0.43 * w * hh
            and b + 0.57 * h < y < b + 1.6 * h
        ):
            dots.append((x, y, w, hh))
    if not (3 <= len(dots) <= 8):
        return
    aligned = {tuple(sorted(q for q in dots if abs(q[1] - p[1]) <= 0.06 * h)) for p in dots}
    triples = [row for row in aligned if len(row) == 3]
    if len(triples) != 1:
        return
    dots = triples[0]
    a, d, z = sorted(dots)
    if not (
        0.14 * h <= d[0] - a[0] <= 0.43 * h
        and 0.14 * h <= z[0] - d[0] <= 0.43 * h
        and abs(a[0] + z[0] - 2 * d[0]) <= 0.09 * h
        and abs(cx - d[0] - d[2] / 2) <= 0.34 * h
    ):
        return
    if max(p[1] for p in dots) - min(p[1] for p in dots) > 0.06 * h:
        return
    yield dict(
        box=[a[0], min(q[1] for q in dots), z[0] + z[2], max(q[1] + q[3] for q in dots)],
        glyphs=3,
        method="isolated_marks",
        mark_hint="...",
        parent_box=item["box"],
    )


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return w * h / max(1, area - w * h)


def _extend(labels, stats, core):
    """Include dots, accents, punctuation, and neighboring low glyphs."""
    left, t, r, b = union(core)
    h = b - t
    margin = max(2, round(0.29 * h))
    extra = round(h * 2.45)
    patch = labels[max(0, t - margin) : b + margin, max(0, left - extra) : r + extra]
    pieces = []
    for k in np.unique(patch):
        if not k:
            continue
        x, y, w, height, area = stats[k].tolist()
        if (
            height <= 1.4 * h
            and w <= 1.85 * h
            and area >= max(2, 0.006 * h * h)
            and y >= t - margin
            and y + height <= b + margin
            and y < b
            and y + height > t - margin
        ):
            pieces.append([x, y, x + w, y + height])
    for _ in range(4):
        take = [v for v in pieces if max(left - v[2], v[0] - r) <= 0.51 * h]
        if not take:
            break
        nl, nt, nr, nb = union([[left, t, r, b]] + take)
        if (nl, nt, nr, nb) == (left, t, r, b):
            break
        left, t, r, b = nl, nt, nr, nb
    return [left, t, r, b]


def _halo(gray, box):
    h, w = gray.shape
    x, y, r, b = box
    gap = max(2, round((b - y) * 0.17))
    if min(x, y, w - r, h - b) < gap:
        return 0.0
    strips = (
        gray[y - gap : y, x:r],
        gray[b : b + gap, x:r],
        gray[y:b, x - gap : x],
        gray[y:b, r : r + gap],
    )
    score = min(float((strip > 201).mean()) for strip in strips)
    if score >= 0.8 or gap < 3:
        return score
    # The ink threshold can leave one grey antialiased pixel attached
    # to the stem. Discount it only when the rest is clean and that
    # fringe contains no other ink or detached grey object.
    borders = (
        (strips[0][::-1], gray[y, x:r]),
        (strips[1], gray[b - 1, x:r]),
        (strips[2].T[::-1], gray[y:b, x]),
        (strips[3].T, gray[y:b, r - 1]),
    )
    for edge, inside in borders:
        soft = edge[0] <= 201
        if (edge[1:] <= 201).any() or (edge[0] < 135).any() or (soft & (inside >= 135)).any():
            return score
    return 1.0


def _chains(letters):
    rows = sorted(letters, key=lambda a: a[0])
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (x, y, r, b) in enumerate(rows):
        if i % 256 == 0:
            check()
        h = b - y
        for j in range(i + 1, len(rows)):
            x2, y2, r2, b2 = rows[j]
            if x2 - r > 1.15 * h:
                break
            if (
                x2 - r >= -0.20 * h
                and 0.57 * h <= b2 - y2 <= 1.75 * h
                and abs(y2 + b2 - y - b) <= 0.47 * max(b2 - y2, h)
            ):
                parent[find(j)] = find(i)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[find(i)].append(row)
    return list(groups.values())


def _outlined(gray, labels, stats, letters):
    """Alternative for typeset black letters with white stroke over line art."""
    for group in _chains(letters):
        if len(group) < 2:
            continue
        heights = [v[3] - v[1] for v in group]
        left, t, r, b = union(group)
        h = b - t
        if max(heights) > 1.29 * min(heights) or h > max(heights) * 1.17:
            continue
        ink = gray[t:b, left:r] < 135
        if not (0.15 <= ink.mean() <= 0.65):
            continue
        black = float((gray[t:b, left:r][ink] < 25).mean())
        white = float((gray[t:b, left:r][~ink] > 225).mean())
        if black < 0.60 or white < 0.6:
            continue
        # Keep small terminal punctuation. Do not expand into neighboring artwork.
        extension = []
        for k in np.unique(
            labels[t : b + round(h * 0.5), max(0, left - round(0.25 * h)) : r + round(1.3 * h)]
        ):
            x, y, w, height, area = stats[k].tolist()
            if (
                k == 0
                or y < t
                or y + height > b + 0.50 * h
                or x < left - 0.20 * h
                or not (0.075 * h <= w <= 0.80 * h and 0.13 * h <= height <= 0.58 * h)
                or area < 0.011 * h * h
            ):
                continue
            pixels = gray[y : y + height, x : x + w][labels[y : y + height, x : x + w] == k]
            if (pixels < 25).mean() > 0.58 and (
                x >= r - 0.22 * h or h / median(v[2] - v[0] for v in group) > 1.2 and y >= b
            ):
                extension.append([x, y, x + w, y + height])
        box = [left, t, r, b]
        for piece in sorted(extension):
            if max(piece[0] - box[2], box[0] - piece[2]) <= 0.32 * h:
                box = union([box, piece])
        yield dict(
            box=box,
            glyphs=len(group),
            halo=round(_halo(gray, box), 3),
            ink=round(float(ink.mean()), 3),
            method="outline",
        )


def detect(gray):
    check()
    height, width = gray.shape
    if not (0 < height * width <= MAX_PIXELS and gray.dtype.name == "uint8"):
        raise ValueError("Invalid input shape")
    minimum = max(7, round(max(height, width) / 245))
    maximum = max(42, round(max(height, width) / 20))
    # Bound the workspace before allocating per-component statistics on a noisy page.
    ink_map = (gray < 135).astype(np.uint8)
    if cv2.countNonZero(ink_map[:, 1:] & (1 - ink_map[:, :-1])) > 650_000:
        raise Deferred("Too many ink runs")
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink_map)
    check()
    if n > 100_000:
        raise Deferred("Excessive number of ink components")
    letters, printed = [], []
    for k in np.where((stats[:, 3] >= minimum) & (stats[:, 3] <= maximum))[0]:
        x, y, w, h, area = stats[k].tolist()
        if not (0.11 * h <= w <= 1.60 * h and 0.12 * w * h <= area <= w * h * 0.97):
            continue
        margin = max(2, round(h * 0.14))
        if min(x, y, width - x - w, height - y - h) < margin:
            continue
        if 0.16 * h <= w <= 1.5 * h and 0.15 * w * h <= area <= 0.94 * w * h:
            printed.append([x, y, x + w, y + h])
        upper = gray[y - margin : y, x : x + w]
        lower = gray[y + h : y + h + margin, x : x + w]
        if min((upper > 200).mean(), (lower > 200).mean()) < 0.81:
            continue
        letters.append([x, y, x + w, y + h])
    if max(len(letters), len(printed)) > 4000:
        raise Deferred("Too many glyph proposals")
    candidates = []
    for group in _chains(letters):
        if len(group) < 2:
            continue
        box = _extend(labels, stats, group)
        left, t, r, b = box
        text_height = median(v[3] - v[1] for v in group)
        if b - t > text_height * 1.72 or r - left > 22 * text_height:
            continue
        ink = float((gray[t:b, left:r] < 135).mean())
        halo = _halo(gray, box)
        if halo >= 0.80 and 0.075 <= ink <= 0.72:
            candidates.append(
                dict(
                    box=box,
                    method="halo",
                    glyphs=len(group),
                    halo=round(halo, 3),
                    ink=round(ink, 3),
                )
            )
    candidates.extend(_outlined(gray, labels, stats, printed))
    if len(candidates) > 800:
        raise Deferred("Too many candidate lines")
    results = []
    for item in sorted(candidates, key=lambda v: -v["glyphs"]):
        if not refine(gray, labels, stats, item):
            continue
        x, y, r, b = item["box"]
        if r - x < (b - y) and item["glyphs"] == 2 and "mark_hint" not in item:
            continue
        if all(iou(item["box"], other["box"]) < 0.5 for other in results):
            results.append(item)
    # Stacked one-letter lines are allowed only as part of a vertical run.
    singles = []
    for group in _chains(printed):
        if len(group) != 1:
            continue
        left, t, r, b = box = group[0]
        h = b - t
        if not (0.4 * h <= r - left <= 1.33 * h and _halo(gray, box) > 0.85):
            continue
        ink = gray[t:b, left:r] < 135
        if not 0.16 <= ink.mean() <= 0.58:
            continue
        if (gray[t:b, left:r][ink] < 25).mean() < 0.55:
            continue
        if all(iou(box, c["box"]) == 0 for c in results):
            singles.append(box)
    if len(singles) <= 500:
        for box in singles:
            x, y, r, b = box
            h = b - y
            if any(
                abs(x + r - xx - rr) < 0.7 * h
                and 0.8 * h <= bb - yy <= 1.25 * h
                and 1.05 * h <= abs(yy - y) <= 1.9 * h
                for xx, yy, rr, bb in singles
            ):
                results.append(dict(box=box, method="singleton", glyphs=1))
    for item in tuple(results):
        if "mark_hint" in item:
            continue
        for mark in ellipses(labels, stats, item):
            if all(iou(mark["box"], entry["box"]) == 0 for entry in results):
                results.append(mark)
    return sorted(results, key=lambda c: (c["box"][1], c["box"][0]))
