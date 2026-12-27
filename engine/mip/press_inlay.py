"""Identify bright narrow trim by its two printed flanks.

Use only the original scan, previous verified layer, and area of the
proposal. A displaced graphic in a colour draft is not a silhouette.
"""

import numpy as np
import cv2
from . import press_chroma as color, moss_light as ml, press_pigment as pg


def _transverse(g, coords, scale):
    # Project onto a local normal. Gaps between the bands of a hatch do
    # not have broad, matched tone on opposite sides.
    center = coords.mean(0)
    z = coords - center
    vals, axes = np.linalg.eigh((z.T @ z) / len(z))
    if vals[1] < max(11.0, vals[0] * 5.0):
        return
    normal = axes[:, 0]
    u, v = (z @ axes).T
    length = np.ptp(v) + 1
    width = len(u) / length
    if not (1.55 <= width <= 28 * scale and length >= max(17 * scale, width * 3.0)):
        return
    cut = np.rint(v - v.min()).astype("i")
    n = int(cut.max()) + 1
    lo = np.full(n, np.inf)
    hi = -lo.copy()
    np.minimum.at(lo, cut, u)
    np.maximum.at(hi, cut, u)
    valid = np.isfinite(lo) & (hi - lo + 1.0 > width * 0.42) & (hi - lo + 1 < width * 2.35)
    if np.count_nonzero(valid) < 0.58 * n:
        return
    steps = np.arange(n)[valid] + v.min()
    pos = center[None, :] + steps[:, None] * axes[None, :, 1]
    radius = max(scale, min(2.4, width / 8.0))
    distances = np.arange(1, max(7, int(round(7 * radius))) + 1)

    def flank(shift, sign):
        path = pos[:, None, :] + normal[None, None, :] * (
            shift[valid, None, None] + sign * distances[None, :, None]
        )
        ij = np.rint(path).astype("i")
        y, x = ij[:, :, 0], ij[:, :, 1]
        ok = (y >= 0) & (y < g.shape[0]) & (x >= 0) & (x < g.shape[1])
        values = np.where(ok, g[y.clip(0, g.shape[0] - 1), x.clip(0, g.shape[1] - 1)], 255)
        ink = values[:, : max(2, round(3 * radius))].min(1) < 154
        tones = values[:, max(2, round(2.5 * radius)) :]
        m = np.median(tones, axis=1)
        stable = (np.abs(tones - m[:, None]) < 18).mean(1) >= 0.60
        return m, stable & (m < 217) & (m > 44), ink

    a, side1, line1 = flank(lo, -1)
    b, side2, line2 = flank(hi, 1)
    paired = side1 & side2 & (np.abs(a - b) < 27)
    # The paper could instead be a specular reflection or a cast shadow.
    # Require flat screen tones *and* ink along both sides of the detail.
    support = np.mean(paired)
    evidence = np.mean(line1 & line2)
    if support < 0.34 or evidence < 0.46 or np.mean(paired & line1 & line2) < 0.23:
        return
    return dict(
        paired=round(float(support), 3),
        line=round(float(evidence), 3),
        width=round(float(width), 1),
        span=round(float(length), 1),
    )


def printed(g, image, changing, stop=lambda: False):
    """Preserve existing ink trim. Never paint it a chosen colour."""
    pg._poll(stop)
    reserve = np.zeros_like(g, bool)
    votes = []
    if not changing.any():
        return reserve, votes
    scale = float(np.clip(min(g.shape) / 1250, 0.65, 2.4))
    air = np.uint8(g >= 230)
    pg._poll(stop)
    if cv2.countNonZero(air[:, 1:] & (1 - air[:, :-1])) > 750000:
        raise ValueError("Слишком много светлых участков")
    n, L, stats, _ = cv2.connectedComponentsWithStats(air, connectivity=4)
    if n > 165000:
        raise ValueError("Слишком много светлых участков")
    seen = np.bincount(L[changing], minlength=n)
    for i in np.flatnonzero(
        (seen > 0)
        & (stats[:, 4] >= max(32, round(47 * scale**2)))
        & (stats[:, 4] <= 17000 * scale**2)
    ):
        if not i:
            continue
        x, y, w, h, size = map(int, stats[i])
        if max(w, h) < 14 * scale or w * h > size * 28:
            continue
        pg._poll(stop)
        ys, xs = np.where(L[y : y + h, x : x + w] == i)
        yy = ys + y
        xx = xs + x
        status = _transverse(g, np.column_stack([yy, xx]), scale)
        if not status:
            continue
        pic = image[yy, xx]
        tone = float(np.median(ml.luma(pic[None])[0]))
        sat = float(np.median(color.norm(color.lab(pic)[:, 1:])))
        if tone < 154 or sat > 20:
            continue
        reserve[yy, xx] = True
        votes.append(
            dict(
                status,
                box=[x, y, x + w, y + h],
                area=size,
                level=round(tone, 1),
                c=round(sat, 1),
                hits=int(seen[i]),
            )
        )
    return reserve, votes
