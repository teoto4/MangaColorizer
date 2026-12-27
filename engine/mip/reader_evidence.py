"""Rebuild votes and line groups before binding them to the verified original grid."""

from hashlib import sha256
import json
import re

from . import reader_assets as files, reader_ru as ru, reader_votes as votes
from .reader_assets import Refused, need
from .reader_process import MAX_REPLY, SOURCES as PINNED

BOUNDS = "pixel.xyxy.half-open"
SOURCES = {
    "windows.page",
    "windows.lines.h26.w1.0",
    "windows.lines.h38.w1.0",
    "windows.lines.h38.w0.82",
    "eslav.pad0.08",
    "eslav.pad0.22",
    "glyph.page",
}
PANEL_METHODS = {
    "rf-detr",
    "context-retained",
    "framed-recovery",
    "detector",
    "open-lower-row",
    "thin-strip",
    "page-fallback",
    "open-page",
}


def _fingerprint(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(encoded.encode()).hexdigest()


def _box(box, size):
    need(
        type(box) is list
        and len(box) == 4
        and all(type(v) is int for v in box)
        and 0 <= box[0] < box[2] <= size[0]
        and 0 <= box[1] < box[3] <= size[1],
        "invalid_box",
    )
    return list(box)


def geometry(layout, digest, size):
    """Snapshot only the fields used for linkage. All coordinates are on the input raster."""
    need(type(layout) is dict, "layout_required")
    need(layout.get("status", "hypothesis") in ("hypothesis", "confirmed"), "layout_status")
    version = layout.get("version")
    need(
        (version == "scene-layout-1" and layout.get("source") == digest)
        or (
            version == "page-understanding-v1"
            and layout.get("source_hash") == digest
            and "size" in layout
        ),
        "layout_mismatch",
    )
    need(all(layout.get(k, digest) == digest for k in ("source_hash", "source")), "layout_mismatch")
    grid = layout.get("size", size)
    need(type(grid) is list and grid == size and all(type(v) is int for v in grid), "layout_size")
    rows = layout["panels"]
    need(type(rows) is list and len(rows) <= 300, "layout_panels")
    panels = {}
    for entry in rows:
        rect = _box(entry["rect"], size)
        key = "p-" + _fingerprint([digest, rect])[:20]
        need(entry["id"] == key and key not in panels, "panel_identity")
        need(entry["method"] in PANEL_METHODS, "panel_method")
        need(entry.get("status", "hypothesis") in ("hypothesis", "confirmed"), "panel_status")
        panels[key] = dict(rect=rect, method=entry["method"])
    return dict(version=version, source=digest, size=list(size), panels=panels)


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _intersection(one, other):
    return max(0, min(one[2], other[2]) - max(one[0], other[0])) * max(
        0, min(one[3], other[3]) - max(one[1], other[1])
    )


def _panel(box, layout):
    hits = []
    for key, entry in layout["panels"].items():
        cover = _intersection(box, entry["rect"]) / _area(box)
        if cover > 0.1:
            w, h = layout["size"]
            if (
                entry["method"] in ("page-fallback", "open-page")
                or _area(entry["rect"]) >= 0.9 * w * h
            ):
                return None
            hits.append((key, cover))
    return hits[0][0] if len(hits) == 1 and hits[0][1] >= 0.9 else None


def _near(box, other, height):
    x, y, r, b = box
    a, t, u, v = other
    dx, dy = max(x - u, a - r), max(y - v, t - b)
    return (
        (dx < 0 and dy <= 1.15 * height)
        or (dy < 0 and dx <= 0.8 * height)
        or (dx <= 0.5 * height and dy <= 0.5 * height)
    )


def _unique(items):
    result = dict(items)
    need(len(result) == len(items), "duplicate_field")
    return result


def _reject(_):
    raise Refused("invalid", "invalid_number")


def _decode(raw, layout):
    need(type(raw) is bytes and 0 < len(raw) <= MAX_REPLY, "bad_response_size")
    obj = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique, parse_constant=_reject)
    need(type(obj) is dict and obj.get("schema") == "local-text/v1", "ocr_schema")
    status = obj.get("status")
    if status == "cancelled":
        raise Refused("cancelled", "stop_requested")
    if status in ("unavailable", "deferred", "degraded", "invalid"):
        reason = obj.get("reason")
        if reason not in ("resource_limit", "language_unavailable", "ocr_unavailable"):
            reason = "incomplete_ocr"
        raise Refused("unavailable" if status == "degraded" else status, reason)
    need(
        status == "ok"
        and obj["requested"] == "hybrid"
        and obj["warnings"] == []
        and obj["active"] == ["windows", "eslav"],
        "incomplete_ocr",
    )
    need(
        obj["source_sha256"] == layout["source"]
        and obj["sha_scope"] == "file.bytes"
        and obj["bounds"] == BOUNDS
        and [obj["width"], obj["height"]] == layout["size"]
        and all(type(obj[k]) is int for k in ("width", "height")),
        "ocr_source_mismatch",
    )
    need(obj["windows"]["language"].lower() in ("ru", "ru-ru"), "wrong_language")
    model = obj["eslav"]
    need(
        model["model"] == files.MODEL
        and model["revision"] == files.REVISION
        and model["provider"] == "CPUExecutionProvider"
        and model["weights_sha256"] == files.WEIGHTS
        and model["config_sha256"] == files.ALPHABET,
        "wrong_recognizer",
    )
    for key in ("lines", "proposals", "blocks"):
        need(type(obj[key]) is list and len(obj[key]) <= 160, "oversize_record")
    return obj


def _native(obj, size):
    lines = obj["windows"]["lines"]
    need(type(lines) is list and len(lines) <= 2048, "native_lines")
    words = []
    for line in lines:
        need(
            type(line["words"]) is list and 0 < len(line["words"]) <= 2048 - len(words),
            "native_count",
        )
        rects = [_box(word["box"], size) for word in line["words"]]
        need(votes.union(rects) == _box(line["box"], size), "native_bounds")
        need(type(line["text"]) is str and len(line["text"]) <= 2048, "native_text")
        words.extend(rects)
    return words


def _proposals(obj, size):
    proposals = {}
    for i, proposal in enumerate(obj["proposals"]):
        key = f"l{i:03d}"
        need(
            proposal["id"] == key
            and proposal["method"] in ("outline", "halo", "singleton", "isolated_marks"),
            "proposal_identity",
        )
        box = _box(proposal["box"], size)
        if "parent_box" in proposal:
            _box(proposal["parent_box"], size)
        if "mark_hint" in proposal:
            need(re.fullmatch(r"[!?.]{2,3}", proposal["mark_hint"]), "bad_punctuation")
        evidence = proposal["evidence"]
        need(type(evidence) is list and len(evidence) <= 8, "oversize_evidence")
        seen = set()
        for v in evidence:
            src = v["source"]
            need(
                src in SOURCES
                and src not in seen
                and type(v["text"]) is str
                and len(v["text"]) <= 256,
                "invalid_vote",
            )
            seen.add(src)
            if src.startswith("eslav."):
                need(
                    all(type(v[k]) in (int, float) for k in ("ctc_mean", "ctc_min"))
                    and 0 <= v["ctc_min"] <= v["ctc_mean"] <= 1.00001,
                    "invalid_ctc",
                )
            if src == "windows.page":

                def native_support(line):
                    inter = _intersection(line["box"], box)
                    iou = inter / (_area(line["box"]) + _area(box) - inter)
                    return iou >= 0.5 and round(iou, 4) == v["iou"] and line["text"] == v["text"]

                need(
                    any(native_support(line) for line in obj["windows"]["lines"]),
                    "invalid_native_vote",
                )
        need({"eslav.pad0.08", "eslav.pad0.22"} <= seen, "missing_votes")
        proposals[key] = proposal
    return proposals


def _lines(obj, proposals, size):
    rows = {}
    for key, p in proposals.items():
        chosen = votes.choose(p["evidence"], p.get("mark_hint"))
        if not chosen:
            continue
        row = dict(id=key, box=list(p["box"]), **chosen)
        if p["method"] == "singleton":
            row["stacked"] = True
        if "parent_box" in p:
            row["parent_box"] = list(p["parent_box"])
        need(len(rows) < len(obj["lines"]), "missing_line")
        recorded = obj["lines"][len(rows)]
        _box(recorded["box"], size)
        need(
            type(recorded["ambiguous"]) is bool and recorded["review_required"] is True,
            "invalid_line",
        )
        if "before_dot_count" in recorded:
            dots = recorded["dot_boxes"]
            need(
                type(dots) is list
                and 2 <= len(dots) <= 4
                and re.search(r"\.+!$", row["text"])
                and all(_intersection(_box(d, size), row["box"]) == _area(d) for d in dots),
                "invalid_dots",
            )
            amended = re.sub(r"\.+!$", "." * (len(dots) - 1) + "!", row["text"])
            row.update(before_dot_count=row["text"], text=amended, confidence="low", dot_boxes=dots)
            row["supported_by"].append("geometry.dot_count")
        need(recorded == row, "unverified_line")
        rows[key] = row
    need(len(rows) == len(obj["lines"]), "extra_line")
    blocks = votes.blocks(list(rows.values()))
    need(
        blocks == obj["blocks"]
        and all(0 < len(b["text"]) <= 1024 for b in blocks)
        and sum(len(b["text"]) for b in blocks) <= 8192,
        "invalid_groups",
    )
    return rows, blocks


def _group(number, block, rows, proposals, missed, layout):
    ids, box = block["line_ids"], block["box"]
    boxes = [rows[k]["box"] for k in ids]
    panel = _panel(box, layout)
    match = "unique_overlap" if panel else "unresolved"
    if panel and any(_panel(rect, layout) != panel for rect in boxes):
        panel, match = None, "line_crosses_panel"
    height = max(b - t for _, t, _, b in boxes)
    flags = []
    if not panel:
        flags.append(match)
    if any(rows[k]["ambiguous"] for k in ids) or block["confidence"] == "low":
        flags.append("weak_ocr")
    if any(link["rule"] != "line_end_hyphen" for link in block["joins"]):
        flags.append("uncertain_join")
    if any(k not in ids and _near(box, p["box"], height) for k, p in proposals.items()):
        flags.append("nearby_fragment")
    if any(_near(box, other, height) for other in missed):
        flags.append("unmatched_native_word")
    return dict(
        group=number,
        line_ids=ids,
        text_rect=box,
        line_rects=boxes,
        panel=panel,
        panel_match=match,
        panel_rect=layout["panels"][panel]["rect"] if panel else None,
        ocr_confidence=block["confidence"],
        flags=flags,
        review_required=True,
    )


def _check_native_context(signals, block, boxes, native):
    # A full-page OCR line can have low IoU with the expanded crop even though
    # every native word lies inside it. Do not lose a negative or a question.
    if not any(s["panel_query"] or s["geometry_review"] for s in signals):
        return
    context = " " + votes.canonical(" ".join(block["printed_lines"])) + " "
    known = set(ru.SCOPE_MARKER.findall(context))
    changed = added_scope = False
    for line in native:
        if not any(
            _intersection(word["box"], box) * 2 >= _area(word["box"])
            for word in line["words"]
            for box in boxes
        ):
            continue
        printed = votes.canonical(line["text"])
        added_scope |= bool(set(ru.SCOPE_MARKER.findall(printed)) - known)
        changed |= not printed or " " + printed + " " not in context
    for signal in signals:
        plain = len(signal["trigger_lines"]) == 1
        if (changed and (signal["panel_query"] or (plain and signal["geometry_review"]))) or (
            signal["geometry_review"] and added_scope
        ):
            signal["flags"].append("conflicting_native_context")
            signal.update(
                panel_query=False,
                geometry_review=False,
                strength="withheld",
                reason="conflicting_native_context",
            )


def _chains(blocks):
    chains = set()
    for block in blocks:
        current = []
        for join in block["joins"]:
            if join["rule"] != "line_end_hyphen":
                continue
            if current and current[-1] == join["left"]:
                current.append(join["right"])
            else:
                if current:
                    chains.add(tuple(current))
                current = [join["left"], join["right"]]
        if current:
            chains.add(tuple(current))
    return chains


def _splices(obj, blocks, signals):
    """Optional cross-line letter check. It cannot grant an independent scene query."""
    result = obj.get("splice")
    pin = dict(PINNED).get("reader_splice")
    if result is None:
        return dict(status="not_enabled" if pin is None else "unavailable", rows=[])
    need(
        pin is not None
        and type(result) is dict
        and result.get("version") == "splice-ru/1"
        and result.get("status") in ("ok", "unavailable"),
        "unverified_splice",
    )
    rows = result["rows"]
    chains = _chains(blocks)
    need(
        type(rows) is list
        and len(rows) <= min(8, len(chains))
        and (result["status"] == "ok" or not rows),
        "invalid_splice",
    )
    accepted = {}
    for row in rows:
        need(
            type(row) is dict
            and set(row) == {"ids", "windows", "eslav", "verdict"}
            and type(row["ids"]) is list
            and type(row["windows"]) is bool
            and type(row["eslav"]) is bool
            and row["verdict"] in ("corroborated", "uncertain", "conflict"),
            "invalid_splice",
        )
        ids = tuple(row["ids"])
        need(2 <= len(ids) <= 3 and ids in chains and ids not in accepted, "unverified_chain")
        need(
            (row["verdict"] == "corroborated") == (row["windows"] and row["eslav"]),
            "one_sided_splice",
        )
        accepted[ids] = row
    for s in signals:
        hit = accepted.get(tuple(s["trigger_lines"]))
        if hit is None:
            continue
        s["splice_verdict"] = hit["verdict"]
        if hit["verdict"] == "corroborated" and s["geometry_review"]:
            # The spelling merits a look at panel geometry. A question remains a question.
            s["primary_reason"] = s["reason"]
            s["flags"] = [
                flag
                for flag in s["flags"]
                if flag
                not in ("no_engine_read_whole_word", "word_not_corroborated", "joined_token")
            ]
            s["reason"] = "question" if s["speech_act"] == "question" else "word_only"
            s["panel_query"] = False
        if hit["verdict"] in ("conflict", "uncertain"):
            reason = "splice_" + hit["verdict"]
            s["flags"].append(reason)
            s.update(panel_query=False, geometry_review=False, strength="withheld", reason=reason)
    return dict(status=result["status"], version=result["version"], code_sha256=pin, rows=rows)


def _review(raw, layout):
    """Pure reduction of one reply. The public entry point checks the image on both sides."""
    obj = _decode(raw, layout)
    size = layout["size"]
    native = _native(obj, size)
    proposals = _proposals(obj, size)
    rows, blocks = _lines(obj, proposals, size)
    missed = [
        box
        for box in native
        if not any(_intersection(box, p["box"]) >= 0.50 * _area(box) for p in proposals.values())
    ]
    missing = [dict(id=k, rect=p["box"]) for k, p in proposals.items() if k not in rows]
    groups, signals = [], []
    retractions = {}
    for line in obj["windows"]["lines"]:
        contrary = ru.objections(votes.canonical(line["text"]))
        if contrary:
            key = _panel(line["box"], layout)
            retractions.setdefault(key, set()).update(contrary)
    for number, block in enumerate(blocks, 1):
        group = _group(number, block, rows, proposals, missed, layout)
        retractions.setdefault(group["panel"], set()).update(ru.objections(block["text"]))
        groups.append(group)
        mentions = ru.mentions(group, block, proposals)
        _check_native_context(mentions, block, group["line_rects"], obj["windows"]["lines"])
        signals.extend(mentions)
    ru.reconcile(signals)
    for s in signals:
        if (s["geometry_review"] or s["panel_query"]) and (
            retractions[s["panel"]] & {"*", s["concept"]}
        ):
            s["flags"].append("possible_retraction")
            s.update(
                panel_query=False,
                geometry_review=False,
                strength="withheld",
                reason="possible_retraction",
            )
    splice = _splices(obj, blocks, signals)
    for signal in signals:
        signal.update(
            source_sha256=layout["source"],
            panel_source=layout["version"] if signal["panel"] else None,
            trigger_rects=[list(rows[k]["box"]) for k in signal["trigger_lines"]],
        )
        signal["review_target"] = (
            "panel_geometry"
            if signal["geometry_review"]
            and (
                signal.get("splice_verdict") == "corroborated"
                or (
                    len(signal["trigger_lines"]) == 1 and signal["direct_form"] == "action_question"
                )
            )
            else "original_letters"
            if signal["geometry_review"]
            else None
        )
    versions = {k: obj["versions"][k] for k in ("python", "opencv", "numpy", "pillow")}
    versions["onnxruntime"] = obj["eslav"]["runtime"]
    if "windows" in obj["versions"]:
        versions["windows"] = obj["versions"]["windows"]
    need(
        all(re.fullmatch(r"[0-9]{1,6}(?:\.[0-9]{1,6}){0,3}", v) for v in versions.values()),
        "runtime_versions",
    )
    return dict(
        status="ok",
        reason="no_accepted_lines"
        if not rows
        else "no_supported_mentions"
        if not signals
        else None,
        active=["windows", "eslav"],
        language="ru",
        provider="CPUExecutionProvider",
        model=files.MODEL,
        revision=files.REVISION,
        weights_sha256=files.WEIGHTS,
        alphabet_sha256=files.ALPHABET,
        versions=versions,
        source_sha256=layout["source"],
        size=size,
        sha_scope="file.bytes",
        bounds=BOUNDS,
        layout=layout["version"],
        geometry_sha256=_fingerprint(layout),
        ocr=obj["schema"],
        ocr_sha256=sha256(raw).hexdigest(),
        accepted_lines=len(rows),
        groups=groups,
        signals=signals,
        objections=[
            dict(panel=key, concepts=sorted(terms)) for key, terms in retractions.items() if terms
        ],
        splice=splice,
        unread_proposals=missing,
        unmatched_windows_words=missed,
    )
