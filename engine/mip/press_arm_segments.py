"""Follow the visible shoulder and forearm back to a known palm.

The line drawing defines candidate cells. A hand detector and six whole-body
views must identify the same chain, even for a hand larger than the head.
A warm matched rendering is corroboration, never a source of shape or pixels.
"""

from dataclasses import dataclass
import cv2
import numpy as np
from . import press_hand_pose as hp, press_chroma as color, moss_light as ml
from . import press_pose_views as fp, hand_shapes


@dataclass(frozen=True, eq=False)
class Surface:
    index: int
    bounds: tuple
    y: np.ndarray
    x: np.ndarray
    owner: int
    votes: tuple
    flag: str

    def positions(self):
        return (self.y, self.x)


def groups(g, level=180, size=0.0032):
    r = max(2, min(9, round(size * min(g.shape))))
    smooth = cv2.morphologyEx(
        np.uint8(g > level),
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r * 2 + 1,) * 2),
    )
    _, labels, stat, _ = cv2.connectedComponentsWithStats(smooth, connectivity=8)
    return labels, stat


def bright(v):
    r, g, b = v.astype("i2").T
    return (
        (r >= g + 1) & (g >= b + 3) & (r >= b + 10) & (r <= b + 110) & (r - g < 2.8 * (g - b) + 12)
    )


def corroborate(samples):
    """Distinguish a missing colour vote from a positive blue-cloth vote.

    Primary and context are related. On their own they may not overrule a
    contradictory blue reference. Missing sunlight is left undecided.
    """
    votes = []
    opposed = []
    for rgb in samples:
        if rgb is None:
            continue
        votes.append(bright(rgb))
        r, g, b = rgb.astype("i2").T
        opposed.append((b - r > 12) & (b - g > 5))
    warm = np.any(votes, axis=0)
    coherent = ~np.any(opposed, axis=0)
    return warm & coherent, coherent


def isolated(target, weak):
    """Allow tiny holes in a reference, never a separate neutral region."""
    if not weak.any():
        return weak
    y, x = target
    v, u = y - y.min(), x - x.min()
    cloud = np.zeros((v.max() + 1, u.max() + 1), "u1")
    cloud[v[weak], u[weak]] = 1
    _, labels, stat, _ = cv2.connectedComponentsWithStats(cloud, connectivity=8)
    match = stat[labels[v, u], 4] <= max(6, min(80, 0.004 * len(y)))
    return weak & match


def frac(x):
    return float(x.mean())


def discover(p, before, held, field, mate, stop):
    """Shortlist closed surfaces. Two skin masks alone would also select collars."""
    labels, stat = groups(p.g)
    votes = (p.mat == 1) & (p.prior == 1) & (p.claims == 0)
    labelled = np.bincount(labels[votes], minlength=len(stat))
    donor = []
    targets = []
    for i in np.flatnonzero(
        (stat[:, 4] >= max(130, 0.00014 * p.g.size))
        & (stat[:, 4] < 0.09 * p.g.size)
        & (labelled >= 0.80 * stat[:, 4])
    ):
        hp.poll(stop)
        if not i:
            continue
        x, y, w, h, n = map(int, stat[i])
        if min(w, h) < 10 or n < 0.15 * w * h:
            continue
        yy, xx = np.nonzero(labels[y : y + h, x : x + w] == i)
        z = (yy + y, xx + x)
        owner = np.bincount(p.owners[z]).argmax()
        if not owner or frac(p.owners[z] == owner) < 0.68 or frac(held[z]) > 0.30:
            continue
        if np.any((p.owners[z] != owner) & (p.owners[z] != 0)):
            continue
        old = before[z]
        ab = color.lab(old)[:, 1:]
        warm = frac((ab[:, 0] > 5) & (ab[:, 1] > 7) & (ab[:, 0] < 38) & (ab[:, 1] < 48))
        a, b = np.median(ab, 0)
        mean = np.median(field[z])

        Y = ml.luma(old[None])[0]
        if np.median(Y) < 115:
            continue
        cur, ctx, alt = (
            frac(bright(arr[z])) if arr is not None else -1 for arr in (p.precise, p.context, mate)
        )
        evidence = (
            round(frac(votes[z]), 2),
            round(warm, 2),
            round(float(a), 1),
            round(float(b), 1),
            round(float(mean), 2),
            round(cur, 2),
            round(ctx, 2),
            round(alt, 2),
        )
        flag = ""
        if warm > 0.57 and mean > 0.17 and cur > 0.30 and ctx > 0.30:
            flag = "donor"
        if (
            warm < 0.47
            and -9 < a < 10
            and -12 < b < 18
            and -0.47 < mean < 0.32
            and min(cur, ctx) > 0.59
            and alt > 0.60
        ):
            flag = "target"
        if flag:
            pane = Surface(int(i), (x, y, x + w, y + h), *z, int(owner), evidence, flag)
            (donor if flag == "donor" else targets).append(pane)
    return labels, donor, targets


def contains(rect, part):
    x, y, r, b = rect
    return frac((part.x >= x) & (part.x < r) & (part.y >= y) & (part.y < b))


def proposals(p, targets, donors):
    figures = p.reports.get("owners") or {}
    hands = p.reports.get("hands") or {}
    if (
        hands.get("detector") != hand_shapes.MODEL
        or hands.get("method") != hand_shapes.VERSION
        or len(hands.get("proposals", [])) > 32
        or len(figures.get("figures", [])) > 128
    ):
        return
    for row in figures.get("rows", []):
        if row.get("overlay") or not (row["quality"] > 0.52 and row["quality"] <= 1.0):
            continue
        if not 0 <= row["figure"] < len(figures["figures"]):
            continue
        if sum(z.get("figure") == row["figure"] for z in figures["rows"]) != 1:
            continue
        body = figures["figures"][row["figure"]]
        if not 0.58 <= body.get("score", 0) <= 1:
            continue
        box = hp.valid_rect(body["rect"], p.g.shape)
        actor = row["index"]
        if not (
            1 <= actor <= len(p.portraits)
            and p.portraits[actor - 1]["id"] == row["portrait"]
            and row["frame"] == p.portraits[actor - 1]["frame"]
        ):
            continue
        cells = [
            q for q in targets if q.owner == actor and contains(box, q) > 0.92 and q.votes[0] > 0.89
        ]
        if not cells:
            continue
        for palm in hands.get("proposals", []):
            if (
                not 0.62 <= palm["score"] <= 1.0
                or len(set(palm["views"]) & {"page640", "page960", "panel", "tile"}) < 3
            ):
                continue
            rect = hp.valid_rect(palm["rect"], p.g.shape)
            x, y, r, b = rect
            if not hp.covers(box, ((x + r) / 2, (y + b) / 2)):
                continue
            src = [
                q
                for q in donors
                if q.owner == actor and contains(rect, q) > 0.67 and contains(box, q) > 0.75
            ]
            if not src or max(len(q.y) for q in src) < 0.045 * (r - x) * (b - y):
                continue
            yield box, actor, rect, cells, src, row["frame"]


def consensus(views, side, *, distal=False):
    selected = [a for a in views if a.key[1] == side]
    if (
        len(selected) != 2 * len(fp.PADS)
        or len({v.key for v in selected}) != 1
        or len({(v.pad, v.flip) for v in selected}) != len(selected)
    ):
        return
    v = [a.joints for a in selected]
    pose = np.median(v, axis=0)
    trace = np.median(np.linalg.norm(np.float32(v)[:, :3, :2] - pose[None, :3, :2], axis=2), axis=0)
    total = np.linalg.norm(np.diff(pose[:3, :2], axis=0), axis=1).sum()
    if not (
        total > 32
        and pose[0, 2] > 1.8
        and pose[1, 2] > 1.55
        and pose[2, 2] > 1.7
        and (
            trace[0] < 0.15 * total and trace[1:].max() < 0.04 * total
            if distal
            else trace.max() < 0.09 * total
        )
    ):
        return
    return pose[:, :2], float(total)


def bins(labels, arm):
    joints, _ = arm

    def pts(x, y):
        return np.rint(np.linspace(joints[x], joints[y], 41)).astype(int)

    def sample(p):
        x, y = p.T
        good = (x >= 0) & (x < labels.shape[1]) & (y >= 0) & (y < labels.shape[0])
        out = np.zeros(len(y), "i")
        out[good] = labels[y[good], x[good]]
        return out

    return sample(pts(0, 1)), sample(pts(1, 2))


def _other_shoulder(labels, gray, views, side, surface, main, far, span):
    """Look for a joint on this piece, allowing a joint directly on its ink.

    A bright patch near a shoulder can be a detached plate or a strap.
    Proximity to the projected joint is insufficient. When the median lands
    on a contour, the individual views must also reach the closed cell.
    """
    if gray is None or surface.votes[4] < -0.34:
        return False
    if (
        abs(float(np.median(gray[main.positions()])) - float(np.median(gray[surface.positions()])))
        > 18
    ):
        return False
    upper, _ = bins(labels, far)
    if np.sum(upper[:13] == surface.index) >= 4:
        return True
    x, y = np.rint(far[0][0]).astype(int)
    if not (0 <= x < gray.shape[1] and 0 <= y < gray.shape[0] and gray[y, x] < 135):
        return False
    points = np.float32([v.joints[0, :2] for v in views if v.key[1] == side])
    distances = np.hypot(surface.x[:, None] - points[:, 0], surface.y[:, None] - points[:, 1]).min(
        0
    )
    return bool(distances.min() < 1 and np.median(distances) < 0.06 * span)


def _tracks_arm(surface, joints, length):
    """Reject a remote lobe connected through a break in an ink separator."""
    separation = np.full(len(surface.y), np.inf, "f")
    for origin, target in zip(joints[:2], joints[1:3]):
        dx, dy = target - origin
        x = surface.x.astype("f") - origin[0]
        y = surface.y.astype("f") - origin[1]
        alpha = np.clip((x * dx + y * dy) / max(1.0, dx * dx + dy * dy), 0.0, 1.0)
        np.minimum(separation, np.hypot(x - alpha * dx, y - alpha * dy), out=separation)
    return frac(separation > 0.30 * length) < 0.02 and separation.max() < 0.39 * length


def identify(labels, views, rect, cells, src, *, gray=None):
    for side in range(2):
        arm = consensus(views, side)
        if arm is None:
            continue
        pose, L = arm
        if not hp.covers(rect, pose[2], 0.13 * L):
            continue
        upper, lower = bins(labels, arm)
        ordered = sorted(src, key=lambda q: -len(q.y))
        anchor = ordered[0]
        if np.min(np.hypot(anchor.x - pose[2, 0], anchor.y - pose[2, 1])) > 0.23 * L:
            continue
        if frac(np.array([hp.covers(rect, p, 0.16 * L) for p in pose[3:]])) < 0.55:
            continue
        main = [
            q
            for q in cells
            if frac(upper == q.index) > 0.61
            and frac(lower == q.index) > 0.58
            and 0.05 * L * L < len(q.y) < 0.64 * L * L
        ]
        if len(main) != 1:
            continue
        m = main[0]
        if not _tracks_arm(m, pose, L):
            continue
        yield (
            m,
            anchor,
            dict(
                reason="shoulder-to-wrist",
                side=int(side),
                joints=np.rint(pose[:3]).astype(int).tolist(),
            ),
        )
        # Counter-shoulder, same raw tone and independent warm observation.
        far = consensus(views, 1 - side)
        if far is None:
            continue
        a = far[0][0]
        u = pose[0] - a
        span = np.linalg.norm(u)
        if span < 0.3 * L:
            continue
        second = []
        for q in cells:
            if q is m or len(q.y) > 0.48 * len(m.y) or len(q.y) < 0.018 * len(m.y):
                continue
            v = np.column_stack((q.x, q.y)) - a
            if (
                np.mean(v @ u <= 0) < 0.42
                or np.median(np.linalg.norm(v, axis=1)) > 0.30 * span
                or min(q.votes[-3:]) < 0.63
            ):
                continue
            if _other_shoulder(labels, gray, views, 1 - side, q, m, far, span):
                second.append(q)
        if len(second) == 1:
            yield (
                second[0],
                anchor,
                dict(
                    reason="paired-shoulder",
                    side=int(1 - side),
                    joints=[np.rint(a).astype(int).tolist()],
                ),
            )


def inner_edges(p, held, surface):
    """Include the scanned tone up to a fold enclosed by the same surface.

    A tight closing recovers the inner side of a crease. The one-pixel
    extension cannot cross a dark contour or introduce an unowned colour.
    """
    y, x = surface.positions()
    radius = max(2, min(7, round(0.0032 * min(p.g.shape))))
    y0, x0 = max(0, y.min() - 2 * radius), max(0, x.min() - 2 * radius)
    sl = np.s_[y0 : y.max() + 2 * radius + 1, x0 : x.max() + 2 * radius + 1]
    g = p.g[sl]
    mask = np.zeros_like(g, "u1")
    mask[y - y0, x - x0] = 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel) > 0
    known = (
        (p.prior[sl] == 1)
        & (p.mat[sl] == 1)
        & (p.owners[sl] == surface.owner)
        & (p.claims[sl] == 0)
    )
    allow = known & (g > 72) & ~held[sl]
    adjacent = cv2.dilate(mask, np.ones((3, 3), "u1")) != 0
    near = cv2.GaussianBlur(mask.astype("f"), (7, 7), 1.25) > 0.37
    region = (mask > 0) | (allow & (closed | ((g > 182) & near & adjacent)))
    # A cuff or hair strand can be almost as bright as a bare arm.
    # Do not let a majority of skin votes reclassify the whole cell.
    # A thin disputed strip following an ink contour needs an original
    # skin vote and a nearby consensus interior. Never accept unanimous
    # fabric or an unknown owner through this route.
    border = (
        (p.prior[sl] == 1)
        & (p.mat[sl] == 10)
        & (p.owners[sl] == surface.owner)
        & (p.claims[sl] == 0)
        & (cv2.dilate((known & (mask > 0)).astype("u1"), np.ones((7, 7), "u1")) > 0)
    )
    region &= (known | border) & ~held[sl]
    yy, xx = np.nonzero(region)
    return yy + y0, xx + x0


def request(p, before, held, field, mate, stop):
    if mate is None or not p.portraits or not (p.reports.get("hands") or {}).get("proposals"):
        return None, []
    labels, seeds, targets = discover(p, before, held, field, mate, stop)
    rows = list(proposals(p, targets, seeds))
    return labels if rows else None, rows
