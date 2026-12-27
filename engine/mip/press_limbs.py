"""Local pigment proposals for a visible limb which has lost its own colour.

There are three routes. Large foreshortened arms need a palm, an actual
whole-body pose and a continuous original component. Small figures can use
an uninterrupted printed tone plus independent elbow and wrist evidence.
A broad band can interrupt the contour in both views. There we require
material and ownership on both sides, paired crossing tests, a closed
silhouette and repeatable hardware. The colour always comes from a measured
area on the same scan. No manual examples or previous edits are inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from types import SimpleNamespace
import cv2
import numpy as np

from . import moss_light as ml, press_chroma as color, press_exposure as exposure
from . import press_light as light, press_relief_guard as guard, press_pigment
from . import press_islands, press_spatial, press_finish, skin_conflicts as sc
from . import press_arm_segments as segments, press_arm_trace as trace
from . import press_cuffs as cuffs, press_hand_pose as pose
from .runtime import local

VERSION = "limb-continuity-2"


@dataclass(frozen=True, eq=False)
class Transfer:
    at: tuple
    source: tuple
    actor: int
    evidence: dict
    sheen: np.ndarray | None = None  # optional one-dimensional, aligned with at


def _bounds(at):
    y, x = at
    return [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]


def _one_panel(region, at):
    ids = region[at]
    return int(ids[0]) if len(ids) and ids[0] and np.all(ids == ids[0]) else 0


def _warm_curve(rgb):
    """Estimate a robust chroma curve from light, mid-tone and shadow pixels."""
    if len(rgb) < 98:
        return None
    ab = color.lab(rgb)[:, 1:]
    y = ml.luma(rgb[None])[0]
    valid = (ab[:, 0] > 3) & (ab[:, 1] > 7) & (ab[:, 0] < 38) & (ab[:, 1] < 48) & (y > 87)
    ab, y = ab[valid], y[valid]
    if len(ab) < 98 or len(ab) < 0.44 * len(rgb):
        return None
    mid = np.median(ab, 0)
    if not (mid[0] > 7 and mid[1] > 9):
        return None
    steps = np.arange(100, 256, 12)
    table = []
    for level in steps:
        dist = np.abs(y - level)
        use = dist <= max(14, np.percentile(dist, 7))
        table.append(np.median(ab[use], 0))
    return np.float32(table), steps, float(np.percentile(y, 93))


def _tones(source, pixels, sheen):
    fit = _warm_curve(source)
    if fit is None:
        return None
    table, levels, high = fit
    value = ml.luma(pixels[None])[0]
    # At exactly paper white there is no RGB headroom for skin chroma.
    # Limit the shift by the upper end of the measured reference. Keep
    # ink and low original tones. Projection checks each printable step.
    offset = float(np.clip(np.percentile(value, 92) - high, 0, 23))
    lightness = light.ramp(value, 95, 162)
    gain = 1.0 if sheen is None else 1.0 - 0.35 * sheen.astype("f") / 255.0
    target = np.rint(value - lightness * offset * gain).astype("f")
    palette = np.column_stack([np.interp(target, levels, b) for b in table.T]).astype("f")
    ab = color.lab(pixels)[:, 1:]
    w = (0.94 * gain * light.ramp(value, 55, 125))[:, None]
    return target, ab + w * (palette - ab), offset


def _band_source(p, field, region, frame, stats):
    x, y = stats["center"]
    nx, ny = stats["normal"]
    width, height = stats["band_width"], stats["band_height"]
    radius = 2.2 * max(width, height)
    y0, x0 = max(0, int(y - radius)), max(0, int(x - radius))
    y1, x1 = min(p.g.shape[0], int(y + radius) + 1), min(p.g.shape[1], int(x + radius) + 1)
    sl = np.s_[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    v = -((xx - x) * nx + (yy - y) * ny)
    u = (xx - x) * ny - (yy - y) * nx
    inside = (v > 0.78 * height) & (v < 1.73 * height) & (np.abs(u) < 0.46 * width)
    inside &= (p.owners[sl] == stats["proximal_owner"]) & (p.claims[sl] == 0)
    inside &= (p.mat[sl] == 1) & (p.prior[sl] == 1) & (field[sl] > 0.25)
    inside &= (p.g[sl] > 121) & ~p.lock[sl] & (region[sl] == frame)
    a, b = np.nonzero(inside)
    return a + y0, b + x0


def _fold(p, hit, actor, blocked):
    """Complete a short interruption inside the skin, never a metal part.

    Closing and re-eroding the supported area supplies evidence from both
    sides of an internal crease. Insist on agreement of owner and material
    and leave the silhouette, line drawing and bright hardware untouched.
    """
    body = hit["support"] > 0
    y, x = np.nonzero(body)
    if not len(y):
        return body
    radius = max(2, min(7, round(hit["stats"]["band_width"] * 0.032)))
    pad = 2 * radius + 3
    sl = np.s_[max(0, y.min() - pad) : y.max() + pad + 1, max(0, x.min() - pad) : x.max() + pad + 1]
    near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    closed = cv2.morphologyEx(body[sl].astype("u1"), cv2.MORPH_CLOSE, near)
    inner = cv2.erode(closed, np.ones((3, 3), "u1")) != 0
    known = (p.prior[sl] == 1) & (p.mat[sl] == 1) & (p.owners[sl] == actor) & (p.claims[sl] == 0)
    body[sl] |= inner & known & (p.g[sl] > 82) & ~blocked[sl]
    return body


def _bands(p, old, held, field, mate, regions, stop):
    if mate is None or not p.portraits:
        return
    for hit in cuffs.detect(p.g, p.prior, p.mat, field, p.lock, p.claims, p.owners, stop=stop):
        pose.poll(stop)
        stats = hit["stats"]
        core = hit["mask"] > 0
        actor = stats.get("proximal_owner", 0)
        if not (0 < actor <= len(p.portraits)) or held[core].mean() > 0.2:
            continue
        if not stats["samples"] or stats["owner_support"] < 0.90:
            continue
        if min(segments.bright(v[core]).mean() for v in (p.precise, p.context, mate)) < 0.55:
            continue
        a, b = color.lab(old[core])[:, 1:].T
        if (
            np.mean((a > 6) & (b > 7)) > 0.51
            or abs(np.median(b)) > 11
            or np.median(np.hypot(a, b)) > 15
            or np.mean((a < -12) | (b < -16)) > 0.2
        ):
            continue
        # The spot colour of a loop or a stud is never evidence for skin.
        veto = (hit["hardware"] | hit["outside"] | hit["glints"]) > 0
        at = np.nonzero(_fold(p, hit, actor, veto | held) & ~veto & ~held)
        if not len(at[0]):
            continue
        corroborated, _ = segments.corroborate((p.precise[at], p.context[at], mate[at]))
        ok = corroborated & (field[at] > -0.58)
        at = tuple(t[ok] for t in at)
        frame = _one_panel(regions, at)
        if not frame or np.mean(p.owners[at] == actor) < 0.9:
            continue
        source = _band_source(p, field, regions, frame, stats)
        if len(source[0]) < 350:
            continue
        points = [
            (v["y"], v["x"])
            for v in stats["samples"]
            if v["owner"] == actor and v["weight"] >= 0.45
        ]
        if len(points) < 3:
            continue
        witness = tuple(np.int32(points).T)
        dots = color.lab(old[witness])[:, 1:]
        if not np.all(np.median(dots, axis=0) > [4, 6]):
            continue
        note = dict(
            reason="band-crossing",
            center=stats["center"],
            transects=stats["transects"],
            paired=stats["paired_transects"],
            repeat=stats["repeated_disks"],
            veto=int(veto.sum()),
            anchor_checks=len(points),
        )
        yield Transfer(at, source, actor, note, hit["sheen"][at])


def _arms(root, p, old, held, field, mate, regions, log, stop):
    labels, wide = segments.request(p, old, held, field, mate, stop)
    boxes = list(dict.fromkeys(r[0] for r in wide))
    small = []
    if len(boxes) <= pose.MAX_WINDOWS:
        for sheet in trace.windows(p, old, held, field, mate, regions, stop):
            if sheet.box not in boxes:
                boxes.append(sheet.box)
            if len(boxes) > pose.MAX_WINDOWS or len(small) >= 32:
                log.update(windows=len(boxes), candidates=len(wide) + len(small) + 1, pose="budget")
                return
            small.append(sheet)
    log.update(windows=len(boxes), candidates=len(wide) + len(small))
    if not boxes:
        return
    if len(boxes) > pose.MAX_WINDOWS or not press_spatial._reserve("rtmw", 768 * 1024**2):
        log["pose"] = "budget"
        return
    path = local(root, press_spatial.MODEL)
    if not path.is_file():
        log["pose"] = "unavailable"
        return
    observations = pose.infer(path, p.g, boxes, stop)
    log.update(pose="verified", pose_sha256=pose.DIGEST)

    def group(box):
        return [v for v in observations if v.person == box]

    for box, actor, rect, cells, seeds, frame in wide:
        pose.poll(stop)
        for surface, palm, details in segments.identify(
            labels, group(box), rect, cells, seeds, gray=p.g
        ):
            target = segments.inner_edges(p, held, surface)
            # Whole-arm votes can conceal a disagreeing cuff or patch.
            # Exclude it locally even if coarse masks both called it skin.
            primary = segments.bright(p.precise[target]) | segments.bright(p.context[target])
            secondary = segments.bright(mate[target])
            votes, neutral = segments.corroborate(
                (p.precise[target], p.context[target], mate[target])
            )
            match = (p.mat[target] == 1) | (primary & secondary)
            weak = neutral & (field[target] > -0.50) & (p.mat[target] == 1) & ~votes
            keep = ((field[target] > -0.58) & votes & match) | segments.isolated(target, weak)
            target = tuple(t[keep] for t in target)
            linked = _one_panel(regions, target)
            if not linked:
                continue
            at = palm.positions()
            source = tuple(
                i[
                    (regions[at] == linked)
                    & (p.owners[at] == actor)
                    & (p.claims[at] == 0)
                    & (p.prior[at] == 1)
                    & (p.mat[at] == 1)
                    & ~held[at]
                ]
                for i in at
            )
            note = dict(details, frame=frame, hand=list(rect), evidence=surface.votes)
            yield Transfer(target, source, actor, note)
    for sheet in small:
        pose.poll(stop)
        views = group(sheet.box)
        for record in trace.lines(sheet, views):
            at = trace.fingertip(p, held, sheet, record, views, mate)
            if _one_panel(regions, at) != sheet.frame:
                continue
            note = {k: v for k, v in record.items() if k not in ("area", "base")}
            yield Transfer(at, record["base"], sheet.actor, dict(note, reason="continuous-tone"))


def _refit(g, start, base, resolved, edit, goal, stop):
    """Refine the hue at fixed luminance inside the existing ink budget.

    Large changes in lightness can be held back by one dark stroke. Solve
    for the nearest feasible colour without paying this cost a second time.
    Red/black steps change no two adjacent pixels in one pass. Each site
    uses the original signed slope allowance and the previous intact edges.
    """
    budget = guard.taper.budget(g)
    level = ml.luma(resolved)
    Y, X = np.nonzero(edit & np.any(goal != resolved, axis=2) & (level < 234))
    if not len(Y) or len(Y) > 135000:
        return resolved
    src = start.astype("i2")
    h, w = g.shape
    work = resolved.copy()
    sites = []
    for phase in (0, 1):
        m = ((X + Y) & 1) == phase
        y, x = Y[m], X[m]
        at = y, x
        edges = []
        if not len(y):
            continue
        for dy, dx, k in ((1, 0, 1), (0, 1, 0), (-1, 0, 1), (0, -1, 0)):
            v = np.clip(y + dy, 0, h - 1)
            u = np.clip(x + dx, 0, w - 1)
            ids = np.minimum(v, y) * w + np.minimum(u, x)
            limit = budget[k][ids]
            limit[(y == v) & (x == u)] = 515
            span = src[at] - src[v, u]
            same = (np.abs(g[at].astype("i2") - g[v, u]) < 5) & (
                np.max(np.abs(base[at].astype("i2") - base[v, u]), 1) < 6
            )
            upper = np.maximum(span, 0) + limit[:, None]
            lower = np.minimum(span, 0) - limit[:, None]
            lower[same] = np.maximum(lower[same], -11)
            upper[same] = np.minimum(upper[same], 11)
            edges.append(((v, u), lower, upper))
        sites.append((at, edges, goal[at].astype("i2")))
    for _ in range(12):
        pose.poll(stop)
        n = 0
        for at, edges, target in sites:
            now = work[at].astype("i2")
            delta = target - now
            lo = np.zeros_like(now)
            hi = np.full_like(now, 255)
            for nbr, lower, upper in edges:
                current = work[nbr]
                np.maximum(lo, current + lower, out=lo)
                np.minimum(hi, current + upper, out=hi)
            room = np.where(delta > 0, hi - now, now - lo)
            ratio = np.where(delta == 0, 1.0, room.astype("f") / np.maximum(np.abs(delta), 1))
            amount = np.clip(ratio.min(1), 0, 1)
            fitted = np.rint(now + amount[:, None] * delta).astype("u1")
            # Rounding a valid fractional move can miss Y by one. Try the
            # nearest green code while staying inside the same edge limits.
            err = level[at].astype("i2") - ml.luma(fitted[None])[0].astype("i2")
            fitted[:, 1] = np.clip(fitted[:, 1] + err, lo[:, 1], hi[:, 1])
            ok = np.any(fitted != now, 1) & (ml.luma(fitted[None])[0] == level[at])
            error = target - fitted.astype("i2")
            ok &= np.square(error.astype("i")).sum(1) < np.square(delta.astype("i")).sum(1)
            work[at] = np.where(ok[:, None], fitted, now)
            n += int(ok.sum())
        if not n:
            break
    if not np.array_equal(ml.luma(work), level):
        raise ValueError("Нарушена яркость на границе материала")
    guard.taper.check(g, start, work)
    return work


def _project_patch(p, old, prior, base, at, pixels, stop):
    """Solve brightness first, then fit pigment at the attainable brightness.

    Reducing RGB in one step left patches of the old blue hue wherever a tiny
    stroke vetoed a luminance change. All three checks see actual 8-bit RGB.
    Nine scan pixels cover the finite stroke and blur stencils.
    """
    y, x = at
    top, left = max(0, int(y.min()) - 9), max(0, int(x.min()) - 9)
    sl = np.s_[top : y.max() + 10, left : x.max() + 10]
    xy = y - top, x - left

    def crop(a):
        return np.ascontiguousarray(a[sl])

    start, existing, initial = crop(old), crop(prior), crop(base)
    sample = SimpleNamespace(g=crop(p.g), context=crop(p.context))
    edit = np.zeros(sample.g.shape, bool)
    edit[xy] = True
    desired = start.copy()
    desired[xy] = pixels
    shade = light.exact(start.copy(), ml.luma(desired))
    shade, first = guard.project(sample, start, shade, initial, ~edit, stop)
    yy = ml.luma(shade)[xy]
    ab = color.lab(pixels)[:, 1:]
    raw = start.copy()
    raw[xy] = exposure.reflect(yy, ab)
    painted, second = guard.project(sample, start, raw, initial, ~edit, stop)
    # Merge two independent solutions against the same starting print.
    # Retraction can only move an editable pixel toward the preceding proof.
    chosen = existing.copy()
    chosen[xy] = painted[xy]
    resolved, final = guard.project(sample, existing, chosen, initial, ~edit, stop, anchor=start)
    # Refit hue on the actual print. Every pixel keeps the accepted
    # brightness. Check the same slope budget against the original.
    refit = resolved.copy()
    refit[xy] = exposure.reflect(ml.luma(resolved)[xy], ab)
    resolved = _refit(sample.g, start, initial, resolved, edit, refit, stop)
    if np.any(~edit & np.any(resolved != existing, 2)):
        raise ValueError("Цвет вышел за пределы конечности")
    audits = [v["full_checks"] for v in (first, second, final)]
    return resolved[xy], audits


def _develop(p, old, prior, base, protect, action, regions, stop):
    at = action.at
    source = action.source
    frame = _one_panel(regions, at)
    if not frame or not len(source[0]) or _one_panel(regions, source) != frame:
        return None
    if action.actor:
        panels = sorted(
            p.layout["panels"],
            key=lambda row: -(row["rect"][2] - row["rect"][0]) * (row["rect"][3] - row["rect"][1]),
        )
        if (
            not 0 < action.actor <= len(p.portraits)
            or frame > len(panels)
            or p.portraits[action.actor - 1].get("frame") != panels[frame - 1]["id"]
        ):
            return None
    if np.any(p.owners[source] != action.actor) or np.any(p.claims[source] != 0):
        return None
    if np.any((p.mat[source] != 1) | (p.prior[source] != 1) | p.lock[source]):
        return None
    if np.any(prior[source] != old[source]):
        # A first-pass reference can lose pigment in the accepted proof. In
        # that case neither colour is a safe witness for the missing part.
        a, b = [np.median(color.lab(v[source])[:, 1:], 0) for v in (old, prior)]
        if np.linalg.norm(a - b) > 5 or b[0] < 5 or b[1] < 7:
            return None
    if np.any((p.owners[at] != 0) & (p.owners[at] != action.actor)):
        return None
    ok = ~protect[at] & (p.claims[at] == 0)
    ok &= (p.owners[at] == action.actor) & (p.prior[at] == 1)
    if action.evidence["reason"] not in ("shoulder-to-wrist", "paired-shoulder"):
        ok &= p.mat[at] == 1
    # A vivid emblem within the contour is not missing skin.
    if action.evidence["reason"] == "continuous-tone":
        # A new tone cannot replace a prior accepted pigment, even where
        # local geometry would have allowed recolouring an untreated draft.
        ok &= np.all(prior[at] == old[at], axis=1)
    else:
        ok &= color.norm(color.lab(prior[at])[:, 1:]) < 30
    if ok.sum() < 60 or np.mean(ok) < 0.88:
        return None
    at = tuple(u[ok] for u in at)
    # A missing arm should not be inferred on top of a saturated tattoo,
    # trim, or a separately protected colour correction.
    kind = action.evidence["reason"]
    if kind == "continuous-tone":
        at, yy, ab = trace.tint(prior, source, at)
        offset = 0.0
    else:
        sheen = action.sheen[ok] if action.sheen is not None else None
        values = _tones(prior[source], old[at], sheen)
        if values is None:
            return None
        yy, ab, offset = values
    if len(yy) < 60:
        return None
    target = exposure.reflect(yy, ab)
    fitted, audits = _project_patch(p, old, prior, base, at, target, stop)
    changed = np.any(prior[at] != fitted, 1)
    if changed.mean() < 0.45 or changed.sum() < 50:
        return None
    intended = np.median(color.lab(prior[source])[:, 1:], axis=0)
    before = color.lab(prior[at])[:, 1:]
    after = color.lab(fitted)[:, 1:]
    a, b = (float(np.median(np.linalg.norm(v - intended, axis=1))) for v in (before, after))
    if not np.isfinite(a + b) or b + 2.0 > a or b > 0.86 * a:
        return None
    y, x = (i[changed] for i in at)
    result = fitted[changed]
    ref = np.uint32(np.column_stack((y, x))).astype("<u4", copy=False)
    note = dict(
        action.evidence,
        owner=action.actor,
        panel=frame,
        rect=_bounds(at),
        source_rect=_bounds(source),
        samples=int(len(source[0])),
        source_ab=[round(float(t), 2) for t in intended],
        exposure=round(offset, 2),
        sites=len(yy),
        changed=int(changed.sum()),
        before_ab_distance=round(a, 2),
        after_ab_distance=round(b, 2),
        full_checks=audits,
        coordinates_yx_sha256=sha256(ref).hexdigest(),
    )
    return (y, x), result, note


def propose(root, p, old, prior, base, held, field, mate, stop):
    """Return one alternative to the material proposal. Never mutate the inputs."""
    log = dict(version=VERSION, status="abstained", changed=0)
    pose.poll(stop)
    if not p.layout.get("panels") or field is None or min(p.g.shape) < 96 or p.g.size > 6500000:
        return prior, dict(log, reason="no-layout-or-budget")
    if press_spatial._free() < 1024**3 + 320 * p.g.size:
        return prior, dict(log, reason="insufficient-memory")
    if field.shape != p.g.shape or field.dtype != np.float32 or not np.isfinite(field).all():
        raise ValueError("Некорректная оценка материала")
    if mate is not None and (mate.shape != old.shape or mate.dtype != np.uint8):
        raise ValueError("Дополнительный слой не совпадает с сеткой")
    regions = sc._panels(p.g.shape, p.layout["panels"], p.g.shape[::-1])
    marks, _ = press_islands.outlined_marks(p.g, stop)
    keep = (
        held
        | p.lock
        | marks
        | press_finish.text_mask(p)
        | (p.g <= 32)
        | (regions == 0)
        | sc._boundaries(regions)
    )
    proposals = list(_arms(root, p, old, keep, field, mate, regions, log, stop))
    proposals.extend(_bands(p, old, keep, field, mate, regions, stop))
    log["proposed"] = len(proposals)
    if len(proposals) > 10:
        return prior, dict(log, reason="ambiguous-crowd")
    budget = sum(len(a.at[0]) for a in proposals)
    if budget > min(320000, p.g.size * 0.135):
        return prior, dict(log, reason="surface-budget")
    if not proposals:
        return prior, dict(log, reason="no-evidence")
    occupied = np.zeros_like(p.g, bool)
    updates = []
    for action in proposals:
        pose.poll(stop)
        result = _develop(p, old, prior, base, keep, action, regions, stop)
        if result is None:
            continue
        at = result[0]
        if occupied[at].any():
            return prior, dict(log, reason="competing-claims")
        occupied[at] = True
        updates.append(result)
    if not updates:
        return prior, dict(log, reason="no-improvement")
    new = prior.copy()
    for at, rgb, _ in updates:
        new[at] = rgb
    pose.poll(stop)
    if (
        np.any(occupied & keep)
        or np.any(occupied & (p.claims != 0))
        or not np.array_equal(occupied, np.any(prior != new, axis=2))
    ):
        raise ValueError("Нарушена принадлежность области")
    if press_pigment._seams(p.g, old, new).any() or press_pigment._seams(p.g, base, new).any():
        raise ValueError("Лишняя граница после проверки конечности")
    guard.taper.check(p.g, old, new)
    log.update(status="proposal", changed=int(occupied.sum()), views=[v for _, _, v in updates])
    return new, log
