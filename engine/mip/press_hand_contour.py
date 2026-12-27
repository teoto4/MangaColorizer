"""Visible wrist-to-finger support on the original monochrome grid."""

from dataclasses import dataclass

import cv2
import numpy as np
from . import press_hand_pose as hp


@dataclass(frozen=True, eq=False)
class Trace:
    rect: tuple
    pixels: np.ndarray
    anchor: np.ndarray
    eligible: np.ndarray
    missing: np.ndarray
    evidence: dict


def _distance(mask):
    return cv2.distanceTransform(np.uint8(~mask), cv2.DIST_L2, 5)


def _sample(field, pts, outside):
    q = np.rint(pts).astype(int)
    x, y = q[..., 0], q[..., 1]
    h, w = field.shape
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    return np.where(valid, field[y.clip(0, h - 1), x.clip(0, w - 1)], outside)


def _window(shape, box, hand):
    h, w = shape
    x, y, r, b = box
    a = round(max(hand.span, hp.extent(box)) * 0.96)
    return max(0, x - a), max(0, y - a), min(w, r + a), min(h, b + a)


def _parts(gray, threshold):
    # The ink alone closes the contour. A text box or a material mask
    # must never manufacture an artificial edge that passes this test.
    return cv2.connectedComponentsWithStats(np.uint8(gray >= threshold), connectivity=4)[1:3]


def _crossings(mask, wrist, axis, span):
    """Trace real light across the wrist and the beginning of the forearm."""
    normal = np.float32([-axis[1], axis[0]])
    steps = np.float32([0, 0.08, 0.16, 0.24, 0.32])
    mid = wrist[None] + steps[:, None] * span * axis
    radius = round(span * 0.60)
    steps = np.arange(-radius, radius + 1)
    values = _sample(mask, mid[:, None] + steps[None, :, None] * normal, False)
    left = np.cumprod(values[:, radius::-1], axis=1).sum(axis=1)
    right = np.cumprod(values[:, radius:], axis=1).sum(axis=1)
    widths = (left + right - 1) / span
    clean = (
        (widths >= 0.16) & (widths <= 0.93) & (np.minimum(left, right) >= max(1.0, 0.035 * span))
    )
    through = _sample(mask, np.linspace(mid[0], mid[-1], int(0.45 * span) + 2), False)
    valid = (
        clean[:3].all()
        and int(clean.sum()) >= 4
        and np.max(widths[clean]) <= 2.15 * np.min(widths[clean])
        and through.all()
    )
    return bool(valid), [round(float(x), 2) for x in widths]


def _skeleton(shape, hand, origin):
    tracks = np.zeros(shape, np.uint8)
    xy = hand.joints[:, :2] - origin
    chains = xy[4:].reshape(5, 4, 2)
    for row in chains:
        coords = np.rint(np.vstack((xy[3], row))).astype('i4')
        cv2.polylines(tracks, [coords], False, 1, 1)
    return _distance(tracks > 0)


def _rooted(anatomy, wrist, focus, skin, dual, span):
    # A distant break in a line may connect a hand to a door or strap.
    # Restrict first to the actual reach. Eliminate thin bridges before
    # tracing back to ink, keeping secondary cores only inside the hand.
    _, ids = cv2.connectedComponents(np.uint8(anatomy), connectivity=4)
    start = int(_sample(ids, wrist, 0))
    if not start:
        return np.zeros_like(anatomy)
    rooted = ids == start
    radius = max(2, round(0.04 * span))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    core = cv2.erode(np.uint8(rooted), kernel)
    count, labels = cv2.connectedComponents(core, connectivity=4)
    root = int(_sample(labels, wrist, 0))
    if not root:
        return np.zeros_like(anatomy)
    choose = np.zeros(count, bool)
    choose[root] = True
    sizes = np.bincount(labels.ravel(), minlength=count)
    votes = np.bincount(labels[focus & skin & dual], minlength=count)
    choose |= (sizes <= 0.08 * span**2) & (sizes >= 4) & (votes >= 0.88 * sizes)
    choose[0] = False
    restored = cv2.dilate(np.uint8(choose[labels]), kernel).astype(bool) & rooted
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    return (cv2.dilate(np.uint8(restored), cross) > 0) & rooted


def _satellites(ids, stats, low, primary, dual, skin, dist, hand, group, origin, safe):
    """Only original islands crossed by a repeated distal joint may qualify.

    These are disjoint visible finger pieces. They cannot extend or connect
    votes for a third region. Never bridge the actual separating ink.
    """
    span = hand.span
    support = np.zeros_like(primary)
    taps = np.float32([v.joints[4:, :2] for v in group]).reshape(-1, 5, 4, 2) - origin
    votes = _sample(ids, taps[:, :, 2:], 0)
    primary_distance = _distance(primary)
    low_count = np.bincount(low.ravel())
    tags = []
    for label in np.unique(votes):
        if not label:
            continue
        x, y, w, h, n = map(int, stats[label])
        if n < max(14, 0.0015 * span**2) or n > 0.10 * span**2 or max(w, h) > 0.70 * span:
            continue
        if n < 0.13 * w * h:
            continue
        hit = votes == label
        fingers = hit.any(axis=2)
        modes = [
            j
            for j in range(5)
            if fingers[:, j].sum() >= 2
            and len({v.flip for v, ok in zip(group, fingers[:, j]) if ok}) == 2
        ]
        if not modes:
            continue
        q = ids == label
        if (
            np.any(primary & q)
            or not np.all(safe[q])
            or np.mean(dual[q]) < 0.79
            or np.mean(skin[q]) < 0.55
            or np.mean(dist[q] < max(2, 0.095 * span)) < 0.65
            or np.min(primary_distance[q]) > max(4, 0.085 * span)
        ):
            continue
        lower = np.unique(low[q])
        if len(lower) != 1 or not lower[0] or n < 0.76 * low_count[lower[0]]:
            continue
        support |= q
        tags.append(dict(area=n, chains=modes))
    return support, tags


def trace(p, image, frozen, frame, blocked, request, hand, group, info):
    """Return one audit-ready contour or a reason for declining a proposal."""
    span = hand.span
    rect = _window(p.g.shape, request.rect, hand)
    origin = np.float32(rect[:2])
    s = hp.region(rect)
    gray = p.g[s]
    joints = hand.joints[:, :2] - origin
    wrist = joints[3]
    arm = joints[1] - wrist
    forearm = float(np.linalg.norm(arm))
    if forearm <= 1:
        return None, 'elbow'
    axis = arm / forearm
    panel = int(_sample(frame[s], wrist, 0))
    actor = hp.owner(p, hand, panel)
    if panel == 0 or actor is None or bool(_sample(blocked[s], wrist, True)):
        return None, 'ownership'
    info.update(owner=actor, frame=panel)
    ids, stats = _parts(gray, 184)
    low, _ = _parts(gray, 136)
    key = int(_sample(ids, wrist, 0))
    key2 = int(_sample(low, wrist, 0))
    if not key or not key2:
        return None, 'wrist-ink'
    primary = ids == key
    steady = low == key2
    yy, xx = np.indices(gray.shape, dtype='f')
    px, py = xx - wrist[0], yy - wrist[1]
    along, across = px * axis[0] + py * axis[1], py * axis[0] - px * axis[1]
    x, y, r, b = request.rect
    focus = (
        (xx + origin[0] >= x) & (xx + origin[0] < r) & (yy + origin[1] >= y) & (yy + origin[1] < b)
    )
    if np.sum(focus & primary) < max(64, 0.18 * (r - x) * (b - y)) or np.sum(
        focus & primary
    ) > 0.94 * (r - x) * (b - y):
        return None, 'wrist-area'
    # Do not project a long arm from a wrist. Support ends at the earlier
    # of the occlusion, the neighbouring owner, and one short observed stub.
    stem = (
        (along >= -0.18 * span)
        & (along < min(0.85 * span, 0.60 * forearm))
        & (np.abs(across) < 0.43 * span)
    )
    dist = _skeleton(gray.shape, hand, origin)
    near = stem | (dist <= 0.33 * span)
    total = int((steady & near).sum())
    stability = float((primary & near).sum()) / max(total, 1)
    info.update(stability=round(stability, 3))
    if (
        stability < 0.87
        or np.sum(primary & focus & (dist > 0.40 * span)) > 0.10 * focus.sum()
        or np.sum(primary & ~near & (along < 0.20 * span)) > 0.16 * span**2
    ):
        return None, 'open-contour'
    ok, widths = _crossings(primary, wrist, axis, span)
    info.update(widths=widths)
    if not ok:
        return None, 'cuff'
    fingers = joints[4:].reshape(5, 4, 2)
    anchors = _sample(_distance(primary), fingers[:, 0], 999)
    if np.sum(anchors <= max(2, 0.06 * span)) < 3:
        return None, 'palm'
    if np.linalg.norm(np.mean(fingers[:, 0], 0) - wrist) < 0.16 * span:
        return None, 'palm-short'
    skin = (p.mat[s] == 1) & (p.prior[s] == 1)
    dual, miss = hp.support(p, image, s)
    anatom = _rooted(near & primary, wrist, focus, skin, dual, span)
    if np.sum(anatom & focus) < max(64, 0.18 * (r - x) * (b - y)):
        return None, 'narrow'
    foreign = (p.owners[s] != 0) & (p.owners[s] != actor)
    bad = foreign | (p.claims[s] != 0) | (frame[s] != panel) | blocked[s]
    if np.any(anatom & focus & bad) or np.mean(bad[anatom]) > 0.05:
        return None, 'overlap'
    clothes = (p.mat[s] == 10) | (p.prior[s] == 10)
    legal = ~bad & ~frozen[s] & ~clothes
    cover = anatom & focus
    if np.mean(clothes[cover]) > 0.07 or np.mean(clothes[anatom]) > 0.09:
        return None, 'cloth'
    satellites, tags = _satellites(
        ids, stats, low, anatom, dual, skin, dist, hand, group, origin, ~bad & ~clothes & focus
    )
    # A rounded antialias lock may touch a real fingertip. A reservation
    # never authorizes painting, and a mostly obscured island cannot vote.
    if satellites.any() and np.mean(legal[satellites]) < 0.90:
        satellites[:] = False
        tags = []
    visible = anatom | satellites
    separation = _distance(visible)
    reaches = _sample(separation, fingers, 999) <= max(2.5, 0.065 * span)
    boundary = cv2.distanceTransform(np.uint8(visible), cv2.DIST_L2, 5)
    ends = reaches[:, -1] & (_sample(boundary, fingers[:, -1], 999) < 0.16 * span)
    tips = fingers[ends, -1]
    apart = max((np.linalg.norm(u - v) for u in tips for v in tips), default=0.0)
    info.update(
        joints=int(reaches.sum()),
        tips=int(ends.sum()),
        apart=round(float(apart / span), 3),
        satellites=tags,
    )
    if (
        reaches.sum() < 13
        or (reaches.sum(1) >= 3).sum() < 3
        or ends.sum() < 2
        or apart < 0.105 * span
    ):
        return None, 'digits'
    # Confirm the patch on visible bright skin. The two labels share a model.
    # Their agreement is one cue, independent of the two RGB renderings.
    skin_anchors = skin & dual & legal & visible
    fraction = float(skin_anchors[cover].mean())
    agreement = float(dual[anatom].mean())
    info.update(anchor=round(fraction, 3), pair=round(agreement, 3))
    if (
        fraction < 0.30
        or agreement < 0.74
        or np.sum(skin_anchors & focus) < 40
        or np.mean(legal[cover]) < 0.84
        or np.mean(legal[anatom]) < 0.80
    ):
        return None, 'material'
    if float(np.mean(gray[cover] >= 215)) < 0.78:
        return None, 'glove'
    # Reject a different hand/material at either end of the continuation.
    wrist_strip = anatom & (along >= 0) & (along <= 0.30 * span)
    finger_strip = visible & focus & (along < -0.15 * span)
    for band in (wrist_strip, finger_strip):
        if (
            band.sum() < max(14, 0.02 * span**2)
            or np.mean(dual[band]) < 0.68
            or np.mean(clothes[band]) > 0.08
            or np.mean(legal[band]) < 0.79
        ):
            return None, 'wrist-to-fingers'
    if not np.any(skin_anchors & finger_strip):
        return None, 'no-finger-skin'
    # Any continuation marked as hair is allowed only on this same sealed
    # contour, with BOTH warm readings and no owner claim or portrait.
    # Within an already confirmed bright surface, a weak highlight may
    # retain its own hue if its neighbours also corroborate it. Both RGB
    # readings must remain warm at that pixel, never solely in the mean.
    mass = cv2.blur(anatom.astype('f'), (9, 9))
    witness = cv2.blur((dual & anatom).astype('f'), (9, 9))
    soft = (
        anatom & (witness >= 0.66 * mass) & hp.warm(p.precise[s]) & hp.warm(p.context[s], floor=10)
    )
    eligible = visible & legal & (dual | soft)
    missing = miss & eligible
    conflict = float(missing[cover].mean())
    info.update(
        pixels=int(visible.sum()),
        eligible=int(eligible.sum()),
        neutral=int(missing.sum()),
        fraction=round(conflict, 4),
    )
    return Trace(rect, visible, skin_anchors, eligible, missing, info), 'localized'
