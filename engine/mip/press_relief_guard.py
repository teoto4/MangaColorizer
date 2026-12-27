"""Retract only the contribution that fails an earlier drawing or panel test.

Use the actual quantized RGB each time. Strong and soft strokes have distinct
tests. For thin grey ink also check polarity at each original edge. Do not
permit a seam even if two individually legal proposals meet. Failure is
transactional at the outer layer, never publish an unverified partial result.
"""

import cv2
import numpy as np
import registration

from . import moss_light as ml, press_chroma as color, press_edges as pe, press_pigment as pg
from . import press_slope as taper


def retained(g, context, old, base):
    x, y, a, b = pe.geometry(g, context, old)
    _, _, c, d = pe.geometry(g, context, base)
    ox, oy = pe.md._sobel(ml.luma(old))
    e = x * x + y * y
    fine = (e >= 76.0**2) & (x * ox + y * oy > 0.46 * e)
    np.maximum(a, np.where(fine, 0.46 * e, -np.inf), out=a)
    np.maximum(a, c, out=a)
    np.maximum(b, d, out=b)
    return x, y, a, b


def reference(g, old, base):
    # Use the same signed and normalized gradients as the final page check.
    a = registration.gradients(g)
    n = np.sqrt((a * a).sum(2))

    def projected(u):
        return (a * registration.gradients(u.astype("u1"))).sum(2)

    recent = projected(old)
    earlier = projected(base)
    valid = (n > 0.27) & ((recent > 0.61 * n) | ((earlier > 0.61 * n) & (recent >= 0.41 * n)))
    return valid, a, n


def kernel(weak):
    X = np.float32([-1, 0, 1])
    Y = np.float32([1, 2, 1])
    if weak:
        f = cv2.getGaussianKernel(5, 0.95).astype("f")[:, 0]
        X, Y = np.convolve(f, X), np.convolve(f, Y)
    r = len(X) // 2
    dy, dx = np.mgrid[-r : r + 1, -r : r + 1].reshape(2, -1)
    return np.outer(Y, X).ravel(), np.outer(X, Y).ravel(), dy, dx


def reduce_stencil(delta, weights, ids, ux, uy, gap, weak):
    h, w = delta.shape
    kx, ky, dy, dx = kernel(weak)
    y, x = ids
    for s in range(0, len(y), 8192):
        sel = slice(s, s + 8192)
        yy = np.abs(y[sel, None] + dy)
        xx = np.abs(x[sel, None] + dx)
        ids = np.minimum(yy, 2 * h - 2 - yy) * w + np.minimum(xx, 2 * w - 2 - xx)
        gain = (ux[sel, None] * kx + uy[sel, None] * ky) * delta.ravel()[ids]
        feasible = np.maximum(gain, 0).sum(axis=1)
        gap_here = gap[sel] + (3.1 if weak else 4.1)
        factor = 1.0 - np.minimum(1.0, gap_here / np.maximum(feasible, 0.01))
        possible = gain > 0
        # If rounding leaves no directional budget retract the entire stencil
        possible |= (feasible < 0.01)[:, None]
        np.minimum.at(
            weights, ids[possible], np.broadcast_to(factor[:, None], possible.shape)[possible]
        )


def reduce_ink(ref, old, current, above, weights):
    gx, gy, bound, energy = ref
    sx, sy = pe.md._sobel(current)
    weak = (sx * gx + sy * gy <= bound) | (sx * sx + sy * sy < energy)
    if not weak.any():
        return 0
    z = np.where(weak)
    ox, oy = pe.md._sobel(old)
    n = np.maximum(1.0, np.hypot(gx[z], gy[z]))
    m = np.maximum(1.0, np.hypot(ox[z], oy[z]))
    a, b = gx[z] / n, gy[z] / n
    x, y = ox[z] / m, oy[z] / m
    gap1 = bound[z] / n - a * sx[z] - b * sy[z]
    gap2 = np.sqrt(energy[z]) - x * sx[z] - y * sy[z]
    primary = gap1 > gap2
    reduce_stencil(
        above,
        weights,
        z,
        np.where(primary, a, x),
        np.where(primary, b, y),
        np.maximum(gap1, gap2),
        False,
    )
    return len(z[0])


def reduce_soft(ref, current, above, weights):
    valid, orientation, n = ref
    patch = cv2.GaussianBlur(current.astype("uint8"), (5, 5), 0.95)
    sx, sy = pe.md._sobel(patch)
    m = np.sqrt(sx * sx + sy * sy)
    target = np.maximum(m, 130.0)
    # Match the release audit in its original units even exactly at a threshold.
    bias = (sx / target) * orientation[:, :, 0] + (sy / target) * orientation[:, :, 1]
    bad = valid & (bias < 0.41 * n)
    if not bad.any():
        return 0
    z = np.where(bad)
    scale = np.where(m[z] > 130.0, 0.41 / target[z], 0.0)
    ux = orientation[z][:, 0] / n[z] - scale * sx[z]
    uy = orientation[z][:, 1] / n[z] - scale * sy[z]
    gap = target[z] * (0.41 - bias[z] / n[z])
    reduce_stencil(above, weights, z, ux, uy, gap, True)
    return len(z[0])


def stroke_pairs(g, old, changing):
    # A thin grey line can retain Sobel *energy* while becoming a white stripe.
    # Preserve the polarity of actual ink on each individual original edge.
    w = g.shape[1]
    pairs = []
    for axis, stride in ((0, w), (1, 1)):
        a, b = (np.s_[:-1], np.s_[1:]) if axis == 0 else (np.s_[:, :-1], np.s_[:, 1:])
        diff = cv2.absdiff(g[a], g[b])
        # A low-contrast stroke may sit entirely inside the editable area.
        # Keep its sign also on both shoulders of the exposure curve.
        lo_scan = np.minimum(g[a], g[b])
        highlight = np.maximum(g[a], g[b]) >= 240
        sel = (changing[a] | changing[b]) & (
            (diff >= 3) | ((diff >= 1) & ((lo_scan < 170) | highlight))
        )
        if np.count_nonzero(sel) > 2000000:
            raise ValueError("Слишком много тонких штрихов")
        y, x = np.where(sel)
        pos = (y * w + x).astype("i")
        next_ = pos + stride
        brighter = g.ravel()[pos] > g.ravel()[next_]
        hi = np.where(brighter, pos, next_)
        lo = np.where(brighter, next_, pos)
        prior = old.ravel()[hi] - old.ravel()[lo]
        contrast = (g.ravel()[hi] - g.ravel()[lo]).astype("f")
        keep = prior >= np.maximum(1.0, contrast * 0.40)
        threshold = np.where(contrast < 3, 1.0, np.ceil(np.minimum(contrast, prior) * 0.64))
        pairs.append((hi[keep], lo[keep], threshold[keep]))
    return pairs


def direct(pairs, y, delta, weights):
    count = 0
    z = delta.ravel()
    t = y.ravel()
    for hi, lo, bound in pairs:
        deficit = bound - (t[hi] - t[lo])
        cut = deficit > 0
        if not cut.any():
            continue
        hi = hi[cut]
        lo = lo[cut]
        left = np.maximum(0, z[hi])
        right = np.maximum(0, -z[lo])
        factor = np.clip(1.0 - (deficit[cut] + 1.0) / np.maximum(left + right, 1.0), 0.0, 1.0)
        np.minimum.at(weights, hi, np.where(left > 0, factor, 1.0))
        np.minimum.at(weights, lo, np.where(right > 0, factor, 1.0))
        count += len(hi)
    return count


def project(p, image, proposed, base, locked, stop, *, anchor=None):
    """Project onto stroke limits, withdrawing only the proposed edit.

    By default the accepted print defines both the limits and the fallback.
    When combining alternative colours, use their common anchor for the
    limits and the verified first alternative as the fallback. In this case
    'image' must already pass the anchor's tests, and all locked sites agree.
    """
    g = p.g
    if np.count_nonzero(~locked) > 1600000:
        raise ValueError("Превышен размер области светотени")
    old = ml.luma(image)
    master = image if anchor is None else anchor
    if anchor is not None and (
        anchor.shape != image.shape
        or anchor.dtype != image.dtype
        or np.any(locked & np.any(proposed != image, axis=2))
    ):
        raise ValueError("Нарушена область согласования цвета")
    level = old if anchor is None else ml.luma(anchor)
    ink = retained(p.g, p.context, master, base)
    soft = reference(g, level, ml.luma(base))
    result = proposed.copy(order="C")
    data = result.reshape(-1, 3)
    start = image.reshape(-1, 3)
    dest = proposed.reshape(-1, 3)
    first = base.reshape(-1, 3)
    weight = np.ones(g.size, "f")
    pairs = stroke_pairs(g, level, ~locked)
    waves = []
    retracted = []
    limits = taper.budget(g)
    relief_count = relief_depth = 0
    touched = None
    short = passes = 0
    for step in range(92):
        pg._poll(stop)
        count, depth = taper.soften(
            image, proposed, result, weight, limits, stop, touched, reference=anchor
        )
        relief_count += count
        relief_depth = max(relief_depth, depth)
        y = ml.luma(result)
        available = old - y
        cut = np.ones_like(weight)
        count = direct(pairs, y, available, cut)
        # When only one-pixel strokes are left to reconcile, handle several
        # successive steps along their gradients between full-page checks.
        if short and count:
            short -= 1
            sites = np.empty(0, np.intp)
            waves.append((None, int(count), None))
        else:
            passes += 1
            strong = reduce_ink(ink, old, y, available, cut)
            fine = reduce_soft(soft, y, available, cut)
            fault = pg._seams(g, base, result) | pg._seams(g, master, result)
            sites = np.flatnonzero(fault)
            waves.append((int(strong), int(fine + count), int(len(sites))))
            if not (strong or fine or count or len(sites)):
                return result, dict(
                    waves=waves,
                    retracted=retracted,
                    full_checks=passes,
                    residual_pairs=relief_count,
                    deepest_wave=relief_depth,
                )
            short = 5 if count and not (strong or fine or len(sites)) else 0
        update = weight * cut
        for s in range(0, len(sites), 16384):
            color._reduce(g, sites[s : s + 16384], start, first, dest, data, weight, update)
        touched = np.flatnonzero(update < weight)
        if not len(touched):
            break
        # Long interacting constraints can push a correction along a ramp
        # pixel by pixel. Revert the connected edit only, then audit again.
        if step in (78, 89):
            mask = np.any(image != result, axis=2)
            n, group = cv2.connectedComponents(
                cv2.dilate(np.uint8(mask), np.ones((3, 3), "u1")), connectivity=8
            )
            keep = np.ones(n, bool)
            keep[group.ravel()[touched]] = False
            keep[0] = True
            revert = np.flatnonzero(~keep[group].ravel() & mask.ravel())
            data[revert] = start[revert]
            weight[revert] = 0.0
            retracted.append(int(revert.size))
            touched = revert
            short = 0
            continue
        old_size = np.max(np.abs(dest[touched].astype("f") - start[touched]), axis=1)
        newval = np.minimum(update[touched], weight[touched] - 1.0 / np.maximum(1.0, old_size))
        weight[touched] = np.maximum(newval, 0.0)
        data[touched] = np.uint8(
            np.rint(
                start[touched]
                + (dest[touched].astype("f") - start[touched]) * weight[touched, None]
            ).clip(0, 255)
        )
    raise ValueError("Не удалось согласовать штрихи и светотень")


def ramp_back(p, old, proposal, ps, checks, previous, pass_no):
    # Adjust the whole connected change, never slice an object at a panel box.
    # This includes the global page check and overlapping inset boxes.
    scored = ml.inspect(p.g, p.context, proposal, p.lock, ps)
    rects = [*ps, dict(id="whole-page", rect=[0, 0, *p.g.shape[::-1]])]
    plan = []
    if not len(rects) == len(scored) == len(checks) == len(previous):
        raise ValueError("Число кадров изменилось")
    for rect, current, anchor, before in zip(rects, scored, checks, previous):
        if not (rect["id"] == current["panel"] == anchor["panel"] == before["panel"]):
            raise ValueError("Список кадров изменился")
        if (
            not (anchor["passed"] and before["passed"])
            or not np.isfinite([c["candidate_match"] for c in (anchor, before, current)]).all()
        ):
            raise ValueError("Нет корректной проверки исходных границ")
        minimum = anchor["candidate_match"] - 0.0005
        score = current["candidate_match"]
        start = before["candidate_match"]
        failed = not current["passed"] or current["retained"] < max(
            anchor["retained"], before["retained"]
        )
        if failed or score < minimum:
            room = max(0.0, start - minimum)
            fraction = float(np.clip(0.88 * room / max(start - score, 0.000001), 0.0, 0.9))
            if failed:
                fraction = min(fraction, 0.45)
            if pass_no >= 1:
                fraction = 0.0
            plan.append(
                dict(
                    panel=rect["id"],
                    box=rect["rect"],
                    score=float(score),
                    minimum=round(float(minimum), 6),
                    keep=round(fraction, 3),
                )
            )
    if not plan:
        return None, None, scored
    changed = np.any(old != proposal, 2)
    n, labels = cv2.connectedComponents(
        cv2.dilate(changed.astype("u1"), np.ones((3, 3), "u1")), connectivity=8
    )
    if n > 165000:
        raise ValueError("Слишком много отдельных изменений")
    strength = np.ones(n, "f")
    for item in plan:
        x, y, a, b = item["box"]
        key = labels[y:b, x:a][changed[y:b, x:a]]
        if not key.size:
            raise ValueError("Не пройдена исходная проверка кадров")
        idx = np.unique(key)
        strength[idx] = np.minimum(strength[idx], item["keep"])
    gate = strength[labels]
    pick = changed & (gate < 1.0)
    out = proposal.copy()
    delta = out[pick].astype("f") - old[pick]
    out[pick] = np.uint8(np.rint(old[pick] + gate[pick, None] * delta).clip(0, 255))
    return out, plan, scored


def proof(p, image, proposal, base, ps, initial, previous, stop=lambda: False):
    attempts = []
    trial = proposal
    for i in range(3):
        pg._poll(stop)
        adjusted, plan, _ = ramp_back(p, image, trial, ps, initial, previous, i)
        if adjusted is None:
            return trial, dict(budgets=attempts)
        if i >= 2:
            raise ValueError("Не пройдена финальная проверка кадров")
        unchanged = np.all(image == adjusted, axis=2)
        if unchanged.all():
            return image, dict(budgets=attempts + [dict(adjusted=plan, status="reverted")])
        trial, guard = project(p, image, adjusted, base, unchanged, stop)
        attempts.append(dict(adjusted=plan, guard=guard))
    raise RuntimeError("Unreachable")
