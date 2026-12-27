"""Find clusters of small glossy marks on a shaded scan. No class, text or colour priors."""

import numpy as np
import cv2


def glints(g, side, stop=lambda: False):
    # Positive seed cluster on the original. Dense screentone, glare on white
    # paper, flood plates, lettering in solid black are unreliable proposals.
    if g.dtype != np.uint8 or g.ndim != 2:
        raise ValueError("grayscale")
    if max(g.shape) > 4200 or g.size > 4600000 or min(g.shape) < 80:
        return np.empty((0, 6), "f")
    if cv2.countNonZero(np.uint8((g[:, 1:] > 222) & (g[:, :-1] <= 222))) > 560000:
        return np.empty((0, 6), "f")
    n, labels, st, cent = cv2.connectedComponentsWithStats(np.uint8(g > 222), connectivity=8)
    if n > 140000:
        return np.empty((0, 6), "f")
    s = float(np.clip(side / 1270.0, 0.48, 2.4))
    x, y, w, h, area = st.T
    short = np.minimum(w, h)
    d = np.maximum(w, h)
    tiny = (
        (area >= max(4, 6 * s * s))
        & (short >= max(2, 1.9 * s))
        & (d < 45 * s)
        & (area < (280 * s * s))
        & (d < 8 * short)
        & (area > 0.28 * short * d)
    )
    tiny[0] = False
    ids = np.flatnonzero(tiny)
    if not (5 <= len(ids) <= 5200):
        return np.empty((0, 6), "f")
    out = []
    height, width = g.shape
    for i in ids:
        if stop():
            raise InterruptedError
        left, t, ww, hh, aa = map(int, st[i])
        b, r = t + hh, left + ww
        u = max(3, round(5 * s + 0.13 * max(ww, hh)))
        if min(left, t, width - r, height - b) < u:
            continue
        region = g[t:b, left:r][labels[t:b, left:r] == i]
        if region.max() < 242:
            continue
        surround = g[t - u : b + u, left - u : r + u]
        yy, xx = np.mgrid[-u : hh + u, -u : ww + u]
        ring = surround[(yy < 0) | (yy >= hh) | (xx < 0) | (xx >= ww)]
        if (ring >= 220).mean() > 0.26 or (ring <= 95).mean() > 0.44:
            continue
        reflect = region.mean() - ring.mean()
        if reflect < 29:
            continue
        weight = min(1.0, (aa**0.5 / s) / 4.2) * min(1.0, reflect / 53.0)
        out.append([cent[i, 0], cent[i, 1], ww, hh, aa, weight])
    return np.array(out, "f").reshape(-1, 6)


def _options(q, s, stop):
    if not 16 <= len(q) <= 1800:
        return []
    w = np.minimum(q[:, 2], q[:, 3])
    weight = q[:, 5]
    unit = float(np.clip(np.median(w) * 12.0, 34 * s, 74 * s))
    h = unit * 0.50
    pts = q[:, :2]
    all_ = []
    for a in range(0, 180, 4):
        if stop():
            raise InterruptedError
        t = np.deg2rad(a)
        basis = np.float32([np.cos(t), np.sin(t)])
        normal = np.float32([-basis[1], basis[0]])
        y = pts @ basis
        x = pts @ normal
        edges = np.arange(x.min() - 0.55 * unit, x.max() + 1.1 * unit, h * 0.48)
        grid = np.searchsorted(edges, x) - 1
        counts = np.bincount(grid, weights=weight, minlength=len(edges))
        broad = np.convolve(counts, np.ones(4), "same")
        for seed in np.argpartition(-broad, min(len(broad) - 1, 2))[:3]:
            if broad[seed] < 14:
                continue
            center = edges[seed]
            ids = np.flatnonzero(np.abs(x - center) <= h)
            ids = ids[y[ids].argsort()]
            # A quiet gap longer than two widths separates different marks.
            for row in np.split(ids, np.flatnonzero(np.diff(y[ids]) > 2.1 * unit) + 1):
                if len(row) < 15:
                    continue
                lo, hi = np.percentile(y[row], (3, 97))
                span = hi - lo
                if span < 3.6 * unit:
                    continue
                segment = (y >= lo) & (y <= hi)
                left = np.abs(x - center)
                out = (left > h) & (left < 1.6 * unit) & segment
                inside = (left <= h) & segment
                if inside.sum() < 12:
                    continue
                n = max(4, round(span / unit))
                bars = np.histogram(y[row], bins=n, range=(lo, hi), weights=weight[row])[0]
                breadth = np.std(x[row])
                cover = (bars > 0.54).mean()
                spread = weight[out].sum() / max(1.0, weight[inside].sum()) * 0.5
                if spread > 0.5 or cover < 0.67 or breadth < 0.091 * unit:
                    continue
                keep = np.minimum(bars, 4.5).sum()
                score = keep * np.sqrt(cover) / (1.0 + spread)
                all_.append(
                    (
                        float(score),
                        row,
                        basis,
                        normal,
                        h,
                        float(center),
                        float(cover),
                        float(spread),
                    )
                )
    return sorted(all_, key=lambda item: -item[0])


def proposals(g, side, stop=lambda: False, *, cap=3):
    s = float(np.clip(side / 1270.0, 0.48, 2.4))
    q = glints(g, side, stop)
    if stop():
        raise InterruptedError
    seen = []
    result = []
    for score, row, axis, normal, h, center, cover, spread in _options(q, s, stop):
        if score < 12:
            break
        if any(len(set(row) & z) > min(len(row), len(z)) * 0.34 for z in seen):
            continue
        samples = q[row, :2]
        track = samples @ axis
        lo, hi = np.percentile(track, (1.0, 99.0))
        # Estimate local centre inside the middle visible section.
        at = 0.55 * hi + 0.45 * lo
        near = np.abs(track - at) < h * 1.35
        if near.sum() < 4:
            continue
        pos = samples[near] @ normal
        mid = float(np.percentile(pos, 12) + np.percentile(pos, 88)) * 0.5
        focus = axis * at + normal * mid
        x, y = np.rint(focus).astype(int)
        r, d = g.shape[::-1]
        if x < 0 or y < 0 or x >= r or y >= d:
            continue
        p, q1 = np.min(samples, 0), np.max(samples, 0)
        pad = h * 1.23
        box = [
            max(0, int(p[0] - pad)),
            max(0, int(p[1] - pad)),
            min(r, int(np.ceil(q1[0] + pad))),
            min(d, int(np.ceil(q1[1] + pad))),
        ]
        if not (box[0] < x < box[2] - 1 and box[1] < y < box[3] - 1):
            continue
        result.append(
            dict(
                point=[int(x), int(y)],
                box=box,
                score=round(score, 3),
                samples=len(row),
                width=round(h * 2, 2),
                angle=round(float(np.rad2deg(np.arctan2(axis[1], axis[0]))), 1),
                spread=round(spread, 2),
                cover=round(cover, 2),
            )
        )
        seen.append(set(row))
        if len(result) >= cap:
            break
    return result
