"""Evidence fusion and reversible layout. No vocabulary or semantic guesses."""

import re
import unicodedata
from collections import defaultdict

# Intended for a Russian text layer only. Retain the raw hypothesis separately.
HOMOGLYPHS = str.maketrans("ABCEHKMOPTX", "АВСЕНКМОРТХ")
HYPHENS = str.maketrans({ch: "-" for ch in "‐‑‒–—―"})
LETTER = re.compile("[А-ЯЁ]")


def canonical(raw):
    token = unicodedata.normalize("NFC", raw).strip().upper()
    token = token.replace("…", "...").translate(HYPHENS)
    token = re.sub(r"\s+", " ", token)
    token = re.sub(r" +([,.!?])", r"\1", token)
    return token.translate(HOMOGLYPHS)


def has_russian(value):
    return bool(LETTER.search(value)) and not re.search("[A-Z]", value)


def choose(evidence, mark_hint=None):
    """Vote by engine and variants. CTC scores are diagnostics, not probabilities."""
    if mark_hint:
        support = [item["source"] for item in evidence if canonical(item["text"]) == mark_hint]
        return dict(
            text=mark_hint,
            confidence="medium" if support else "low",
            supported_by=["geometry.mark"] + support,
            ambiguous=not bool(support),
            review_required=True,
        )
    votes = defaultdict(list)
    for v in evidence:
        token = canonical(v["text"])
        if has_russian(token):
            votes[token].append(v)
    ranked = []
    for token, hits in votes.items():
        full = any(v["source"] == "windows.page" for v in hits)
        packed = sum(v["source"].startswith("windows.lines") for v in hits)
        paddle = [v for v in hits if v["source"].startswith("eslav.")]
        ctc = max([v["ctc_mean"] for v in paddle], default=0.0)
        rank = (
            (1.95 if full else 0)
            + min(1.35, 0.60 * packed)
            + (0.58 + 1.15 * ctc + 0.16 * (len(paddle) - 1) if paddle else 0.0)
        )
        if (full or packed) and paddle:
            rank += 1.35
        if any(v["source"] == "glyph.page" for v in hits):
            rank += 2.45
        if re.search(r"\d", token):
            rank -= 1.0
        ranked.append((rank, token, full, packed, ctc, len(paddle)))
    if not ranked:
        return None
    ranked.sort(reverse=True)
    rank, token, full, packed, ctc, n = ranked[0]
    if rank < 0.65:
        return None
    disputed = len(ranked) > 1 and rank - ranked[1][0] < 0.6
    level = "low"
    if not disputed and (full or packed > 1 or ctc >= 0.85 and n > 1):
        level = "medium"
    if not disputed and (full or packed) and ctc >= 0.78:
        level = "high"
    if any(v.get("mode") == "shape_only" for v in votes[token]):
        level, disputed = "low", True
    return dict(
        text=token,
        confidence=level,
        supported_by=[item["source"] for item in votes[token]],
        ambiguous=disputed,
        review_required=True,
    )


def union(rects):
    return [fn(col) for fn, col in zip((min, min, max, max), zip(*rects))]


def _center(box):
    x0, t, r, b = box
    return (x0 + r) / 2, (t + b) / 2, b - t


def _adjacent(a, b):
    x, y, h = _center(a)
    cx, cy, ch = _center(b)
    size = max(h, ch)
    return (
        0.65 <= h / ch <= 1.55
        and 0.74 * size <= cy - y <= 1.92 * size
        and abs(cx - x) <= 1.10 * size
        and -0.1 * size <= b[1] - a[3] < 1.02 * size
    )


def blocks(lines):
    groups = []
    for line in sorted(lines, key=lambda a: a["box"][1]):

        def follows(previous):
            if line.get("parent_box") == previous["box"]:
                return True
            if previous.get("parent_box"):
                x, y, h = _center(line["box"])
                px, py, ph = _center(previous["box"])
                return abs(px - x) < h and 0.3 * h < y - py < 1.65 * h
            return _adjacent(previous["box"], line["box"])

        eligible = [g for g in groups if follows(g[-1])]
        if eligible:
            selected = min(
                eligible, key=lambda g: abs(_center(g[-1]["box"])[0] - _center(line["box"])[0])
            )
            selected.append(line)
        else:
            groups.append([line])
    results = []
    for group in groups:
        tokens = [item["text"] for item in group]
        text = tokens[0]
        joins = []
        for i, token in enumerate(tokens[1:]):
            if group[i].get("stacked") and group[i + 1].get("stacked"):
                joins.append(
                    dict(left=group[i]["id"], right=group[i + 1]["id"], rule="stacked_letters")
                )
                text += token
            elif re.fullmatch(r"[.!?]+", token):
                text += token
            elif re.search(r"[А-ЯЁ]-$", text) and re.match(r"[А-ЯЁ]", token):
                prefix = text[:-1].split()[-1]
                repeated = len(prefix) >= 2 and token.startswith(prefix)
                rule = "possible_repetition" if repeated else "line_end_hyphen"
                joins.append(dict(left=group[i]["id"], right=group[i + 1]["id"], rule=rule))
                text = (text if repeated else text[:-1]) + token
            else:
                text += " " + token
        level = min((v["confidence"] for v in group), key=("low", "medium", "high").index)
        results.append(
            dict(
                box=union(v["box"] for v in group),
                text=text,
                printed_lines=tokens,
                line_ids=[v["id"] for v in group],
                confidence=level,
                joins=joins,
                review_required=True,
            )
        )
    return results
