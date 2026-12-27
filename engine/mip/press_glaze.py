"""An explicitly provisional, transparent chroma layer on one measured film.

The scan supplies the mask and the existing print supplies luminance. No
colour proposal on a skin/hair claim, lettering, highlight or heavy ink.
"""

from types import SimpleNamespace
import numpy as np
from . import press_exposure as exposure, press_chroma as color, press_light as pl
from . import press_slope as slope, moss_light as ml
from . import press_stream_sam, press_stream_film, press_panel_link, press_spatial, press_finish
from hashlib import sha256

VERSION = "story-glaze-1"


def _taper(gray, base, old, target, stop):
    """Keep enough budget for rounding to the exact input luma."""
    limits = slope.budget(gray)
    constraints = [v.copy() for v in limits]
    changed = np.flatnonzero(np.any(target != old, 2)).astype("i")
    level = ml.luma(old)
    for _ in range(8):
        out = target.copy()
        if len(changed):
            slope.soften(old, target, out, np.ones(gray.size, "f"), constraints, stop, changed)
        out = pl.exact(out, level)
        out = color.protect_edges(SimpleNamespace(g=gray), old, out, base, stop)
        faults = slope.glitches(old, out, limits)
        if not any(map(len, faults)):
            break
        for row, idx in zip(constraints, faults):
            row[idx] = np.maximum(1, row[idx] - 2)
    else:
        raise ValueError("unresolved film edge")
    if not np.array_equal(level, ml.luma(out)):
        raise ValueError("glaze changed detail")
    return out


def _limits(p, field, protect, at):
    keep = (p.g[at] > 105) & (p.g[at] < 220) & ~protect[at] & ~p.lock[at]
    keep &= (p.owners[at] == 0) & (p.claims[at] == 0)
    keep &= (p.prior[at] <= 1) & (p.mat[at] <= 1) & (field[at] < 0.25)
    return keep


def tint(p, before, base, protect, field, mask, stop):
    y, x = np.nonzero(mask > 0)
    keep = _limits(p, field, protect, (y, x))
    if keep.sum() < 250 or keep.mean() < 0.88 or len(y) > min(100_000, 0.04 * p.g.size):
        return before, dict(status="abstained", reason="size-or-occlusion")
    y, x = y[keep], x[keep]
    left, top = max(0, int(x.min()) - 3), max(0, int(y.min()) - 3)
    sl = np.s_[top : y.max() + 4, left : x.max() + 4]
    scan = p.g[sl]
    pdf = np.ascontiguousarray(before[sl])
    xy = y - top, x - left
    old = pdf[xy]
    yy = ml.luma(old[None])[0]
    ab = color.lab(old)[:, 1:]
    median = np.median(ab, axis=0)
    chroma = color.norm(ab)
    if not (-5 <= median[0] <= 21 and -10 <= median[1] <= 17 and np.percentile(chroma, 85) < 24):
        return before, dict(status="abstained", reason="prior-pigment")
    a, b = ab.T
    # In a warm or neutral scene allow a pale, straw-coloured thin film.
    # Preserve surface variation and stop on supported existing saturation.
    dest = np.column_stack([0.20 * a + 0.6, 0.39 * b + 28.0])
    w = (mask[y, x] / 255.0) ** 0.58
    w *= np.clip((27.0 - chroma) / 8.0, 0, 1) * np.clip((20.0 - b) / 8.0, 0, 1)
    w *= np.clip((242.0 - yy) / 18.0, 0, 1) * np.clip((yy - 68.0) / 35.0, 0, 1)
    target = pdf.copy()
    target[xy] = exposure.reflect(yy, ab + (dest - ab) * w[:, None])
    result = _taper(scan, np.ascontiguousarray(base[sl]), pdf, target, stop)
    count = int(np.any(result != pdf, 2).sum())
    if not count:
        return before, dict(status="abstained", reason="edges")
    out = before.copy()
    out[sl] = result
    counts = np.any(out != before, 2)
    if np.any((protect | p.lock | (mask == 0)) & counts):
        raise ValueError("glaze escaped geometry")
    return out, dict(
        status="hypothesis",
        changed=count,
        changed_y=0,
        box=[int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1],
    )


def proposal(root, p, original, base, protect, field, draft, reading, stop):
    """The dialogue only narrows the search. No action on text alone."""
    info = dict(version=VERSION, status="abstained", changed=0)
    signal, reason = press_panel_link.eligible(p, reading)
    if signal is None:
        return original, dict(info, reason=reason)
    if signal["concept"] != "urine":
        return original, dict(info, reason="no-supported-visual-model")
    if (
        draft.shape != original.shape
        or draft.dtype != np.uint8
        or p.g.size > 3900000
        or press_spatial._free() < 3000 * 1024**2
    ):
        return original, dict(info, reason="grid-or-memory")
    if field.shape != p.g.shape or not np.isfinite(field).all():
        return original, dict(info, reason="field")
    hit, link = press_panel_link.correspond(
        p, reading, draft, press_stream_sam.Detector(root), stop
    )
    if hit is None:
        return original, dict(info, link=link, reason=link["reason"])
    box, trace = hit
    x, y, r, b = box
    sl = np.s_[y:b, x:r]
    main = trace["confidence"]
    # Recheck the envelope after the isolated visual decision. Never apply
    # a colour to an overlapping frame, previous edit, text or claimed area.
    panel = next(t for t in p.layout["panels"] if t["id"] == link["target"])
    unique = press_panel_link.visibility(p, [panel])[0]
    blocked = protect | p.lock | press_finish.text_mask(p) | np.any(base != original, 2)
    extra, tail = press_stream_film.nearby(
        p.g[sl], main, trace["stats"], trace["rough"], blocked[sl] | ~unique
    )
    mask = np.zeros_like(p.g)
    mask[sl] = main if extra is None else np.maximum(main, extra)
    if np.any((mask[sl] > 0) & ~unique):
        return original, dict(info, link=link, reason="cross-panel")
    out, report = tint(p, original, base, blocked, field, mask, stop)
    evidence = dict(
        info,
        link=link,
        anchor=trace["anchor"],
        extension=tail,
        material="provisional",
        support=int((mask > 0).sum()),
        geometry=sha256(mask).hexdigest(),
        prior=sha256(np.ascontiguousarray(original)).hexdigest(),
    )
    evidence.update(report)
    if evidence["changed"]:
        evidence.update(rgb_sha256=sha256(np.ascontiguousarray(out)).hexdigest())
    return out, evidence
