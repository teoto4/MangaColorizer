"""Short range, reversible links between panel observations and independent shapes.

No text, identity or cross-page cache. A link is a hypothesis, never an edit
instruction. A question may refer back to the immediately preceding drawing.
"""

import numpy as np
from . import reader, reader_evidence, reader_process, press_chroma as color


VERSION = "panel-link-1"


def eligible(page, report):
    """Check that the two inputs refer to the same grid and one present action."""
    if not report or report.get("status") != "ok":
        return None, "no-reading"
    key = page.layout["source"]
    size = list(page.g.shape[::-1])
    if (
        page.reports["source"] != key
        or report.get("version") != reader.VERSION
        or report.get("worker_sha256") != reader_process.WORKER_SHA
        or report.get("allow_automatic_action") is not False
        or report.get("source_sha256") != key
        or report.get("size") != size
        or report.get("geometry_sha256")
        != reader_evidence._fingerprint(reader_evidence.geometry(page.layout, key, size))
    ):
        return None, "stale-reading"
    mentions = [r for r in report["signals"] if r["kind"] == "material"]
    if len(mentions) != 1:
        return None, "ambiguous-dialogue" if mentions else "no-material"
    s = mentions[0]
    if (
        s.get("status") != "hypothesis"
        or s.get("source_sha256") != key
        or s.get("allow_automatic_action") is not False
        or s.get("region") is not None
        or s.get("panel_match") != "unique_overlap"
        or s.get("scope") != "present"
        or s.get("polarity") != "positive"
        or not s.get("panel")
        or s.get("basis") not in ("action", "flow", "noun")
    ):
        return None, "no-local-action"
    if s["speech_act"] == "question" and s["direct_form"] == "action_question":
        if not s["geometry_review"] or s["review_target"] != "panel_geometry":
            return None, "weak-question"
        allowed = {"outside_literal_phrases", "question"}
        if len(s["trigger_lines"]) > 1:
            if s.get("splice_verdict") != "corroborated":
                return None, "unconfirmed-break"
            allowed.update(("ocr_disagreement", "below_high"))
        elif s.get("trigger_support") != ["eslav", "windows"]:
            return None, "unconfirmed-word"
        if set(s["flags"]) - allowed:
            return None, "disputed"
    elif s["speech_act"] == "statement" and s["direct_form"] == "literal":
        if not s["panel_query"] or s["flags"]:
            return None, "weak-statement"
    else:
        return None, "outside-action"
    return s, "reading"


def _scope(page, s, report):
    panels = page.layout["panels"]
    if not panels or len(panels) > 32:
        return [], "layout-budget"
    index = {x["reading_order"]: x for x in panels}
    if set(index) != set(range(1, len(panels) + 1)) or any(type(n) is not int for n in index):
        return [], "order"
    here = next((i for i, q in index.items() if q["id"] == s["panel"]), None)
    if here is None:
        return [], "missing-frame"
    order = [here]
    # Do not propagate an identity from an off-panel conversation. Check only
    # a visible action, and only backward to the immediately preceding panel.
    if s["basis"] in ("action", "flow") and here > 1 and s["speech_act"] == "question":
        order.append(here - 1)
    target = [index[i] for i in order]
    nearby = {index[i]["id"] for i in (here - 1, here, here + 1) if i in index}
    if any(t["kind"] == "time_of_day" and t["panel"] in nearby for t in report["signals"]):
        target = target[:1]
    for obj in report.get("objections", []):
        terms = set(obj["concepts"])
        # A specific denial applies to the material even across the cut.
        # An isolated reply can retract a preceding question, not a future one.
        if (obj["panel"] is None or obj["panel"] in nearby) and (
            s["concept"] in terms
            or (
                "*" in terms
                and (
                    obj["panel"] in (None, s["panel"])
                    or (here + 1 in index and obj["panel"] == index[here + 1]["id"])
                )
            )
        ):
            return [], "denial"
    if any(q.get("method") != "rf-detr" or not 0.72 <= q.get("score", 0.0) <= 1.0 for q in target):
        return [], "weak-layout"
    if any(q.get("overlay") for q in target) or page.layout.get("overlays"):
        return [], "overlay"
    return target, "bounded"


def _patch(frame):
    x, y, r, b = frame["rect"]
    return np.s_[y:b, x:r]


def visibility(page, target):
    """Only coordinates that belong to a single frame participate in matching."""
    seen = np.zeros_like(page.g, "u1")
    for frame in page.layout["panels"]:
        seen[_patch(frame)] += 1
    return [seen[_patch(t)] == 1 for t in target]


def _signature(page, frame, clear, draft):
    # Compare pigment in two independently separated surfaces: hair and skin.
    # Absolute positions and the shape of the pose need not match.
    sl = _patch(frame)
    g = page.g[sl]
    usable = clear & ~page.lock[sl] & (g > 28) & (g < 210)
    if usable.sum() < max(g.size * 0.075, 1000):
        return
    rows = []
    for category in (1, 3):
        m = (page.mat[sl] == category) & (page.prior[sl] == category) & usable
        k = np.flatnonzero(m)
        if k.size < max(500, g.size * 0.012):
            return
        idx = np.unravel_index(k[:: max(1, k.size // 8192)], g.shape)
        orig = np.percentile(g[idx], (20, 50, 80))
        samples = color.lab(draft[sl][idx])
        ab = np.median(samples[:, 1:], axis=0)
        if np.percentile(color.norm(samples[:, 1:] - ab), 60) > 19:
            return
        rows.append((orig, ab))
    if color.norm(rows[0][1] - rows[1][1]) < 8:
        return
    return rows


def _match(left, right):
    if left is None or right is None:
        return dict(matched=False, reason="weak-materials")
    shift = [float(np.mean(np.abs(a[0] - b[0]))) for a, b in zip(left, right)]
    distance = [float(color.norm(a[1] - b[1])) for a, b in zip(left, right)]
    # Conservative continuity evidence. Neither hue nor class proves identity.
    consistent = max(distance) < 10 and np.mean(distance) < 7 and max(shift) < 24
    return dict(
        matched=bool(consistent),
        tone=[round(x, 2) for x in shift],
        chroma=[round(x, 2) for x in distance],
    )


def correspond(page, report, draft, candidates, stop):
    """Search the original without providing any location from the text to a detector.

    candidates is a detector returning a list of independent objects, each
    exposing a local mask under 'confidence'. The text box cannot seed an object.
    """
    s, cause = eligible(page, report)
    log = dict(version=VERSION, status="abstained", reason=cause, frames=[])
    if not s:
        return None, log
    log.update(
        concept=s["concept"], speech_act=s["speech_act"], source=s["panel"], group=s["group"]
    )
    window, log["reason"] = _scope(page, s, report)
    if not window:
        return None, log
    clear = visibility(page, window)
    choices = []
    for j, frame in enumerate(window):
        if stop():
            raise InterruptedError
        sl = _patch(frame)
        g = page.g[sl]
        marks, note = candidates(g, min(page.g.shape), stop)
        log["frames"].append(dict(id=frame["id"], **note))
        for obj in marks:
            mask = obj["confidence"]
            if mask.shape != g.shape or mask.dtype != np.uint8 or not mask.any():
                raise ValueError("unbound visual evidence")
            if mask[~clear[j]].any():
                log["reason"] = "seen-in-two-frames"
                return None, log
            choices.append((j, obj))
    if len(choices) != 1:
        log["reason"] = "competing-shapes" if choices else "shape-not-found"
        return None, log
    j, obj = choices[0]
    if j:
        continuity = _match(*(_signature(page, f, z, draft) for f, z in zip(window, clear)))
        log.update(continuity=continuity)
        if not continuity["matched"]:
            log["reason"] = "scene-break"
            return None, log
    dst = window[j]
    log.update(
        status="hypothesis", target=dst["id"], reason="previous" if j else "within", identity=None
    )
    return (dst["rect"], obj), log
