"""Trace a short exposed limb across one connected printed tone.

This branch does not require a portrait. The same figure, unique material,
monochrome connected component, alternate colour evidence and anatomical
chain must agree. Evidence is valid only on this scan.
"""

import numpy as np
import cv2
from . import press_chroma as color, press_hand_pose as hp, moss_light as ml
from .press_arm_segments import bright, consensus, frac, corroborate
from dataclasses import dataclass
from . import skin_conflicts as sc


@dataclass
class Sheet:
    box: tuple
    actor: int
    frame: int
    y: np.ndarray
    x: np.ndarray
    g: int
    anchor: np.ndarray
    deficit: np.ndarray
    allowed: np.ndarray

    def index(self):
        return self.y, self.x


def _unclaimed(figures, idx, box, shape):
    """A missing portrait is not a shared identity for every figure."""
    x, y, r, b = box
    free = np.ones((b - y, r - x), bool)
    for j, row in enumerate(figures):
        if j == idx or not 0.54 < float(row.get("score", 0)) <= 1:
            continue
        x1, y1, x2, y2 = hp.valid_rect(row["rect"], shape)
        # Tighten detector padding only. Never transfer through the body of
        # a second person even if its printed tone and palette also match.
        dx, dy = round(0.04 * (x2 - x1)), round(0.04 * (y2 - y1))
        lft, top = max(x, x1 + dx) - x, max(y, y1 + dy) - y
        right, bot = min(r, x2 - dx) - x, min(b, y2 - dy) - y
        if lft < right and top < bot:
            free[top:bot, lft:right] = False
    return free


def _bridged(mask):
    """Two substantial pieces joined by a one-pixel gap are ambiguous."""
    interior = cv2.erode(
        mask.astype("u1"),
        cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    _, _, sizes, _ = cv2.connectedComponentsWithStats(interior, connectivity=4)
    return np.count_nonzero(sizes[1:, 4] >= max(28, 0.07 * mask.sum())) != 1


def windows(p, image, held, field, mate, regions, stop):
    reports = p.reports.get("owners") or {}
    figures = reports.get("figures", [])
    rows = reports.get("rows", [])
    if len(figures) > 128:
        return
    reg = regions
    protected = held | p.lock | sc._boundaries(reg) | (reg == 0)
    seen = set()
    for idx, person in enumerate(figures):
        hp.poll(stop)
        if not 0.54 < float(person.get("score", 0)) <= 1:
            continue
        x, y, r, b = box = hp.valid_rect(person["rect"], p.g.shape)
        W, H = r - x, b - y
        span = max(W, H)
        if min(W, H) < 52 or span < 86 or span > min(960, 0.4 * max(p.g.shape)):
            continue
        # The actor gate also works when there is no portrait in the panel.
        matches = [a for a in rows if a.get("figure") == idx]
        if len(matches) > 1:
            continue
        actor = matches[0]["index"] if matches else 0
        if actor and (
            matches[0].get("quality", 0) < 0.5
            or matches[0].get("overlay")
            or not (
                1 <= actor <= len(p.portraits)
                and p.portraits[actor - 1]["id"] == matches[0].get("portrait")
            )
        ):
            continue
        if (box, actor) in seen:
            continue
        seen.add((box, actor))
        s = np.s_[y:b, x:r]
        g = p.g[s]
        t = field[s]
        ok = (
            (p.mat[s] == 1)
            & (p.prior[s] == 1)
            & (p.claims[s] == 0)
            & (p.owners[s] == actor)
            & ~protected[s]
        )
        if not actor:
            ok &= _unclaimed(figures, idx, box, p.g.shape)
        # A conflicting material score or the same cool garment in both
        # observations interrupts the trace even when the ink is continuous.
        ok &= t > -0.46
        if not ok.any():
            continue
        votes, _ = corroborate(
            (p.precise[s][ok], p.context[s][ok], mate[s][ok] if mate is not None else None)
        )
        ok[ok] = votes
        starts = ok & (t > 0.16) & (g >= 130) & (g < 238)
        if np.sum(starts) < 100:
            continue
        hist = np.bincount(g[starts], minlength=256)
        vote = np.convolve(hist, [1, 2, 3, 4, 3, 2, 1], "same")
        for _ in range(2):
            level = int(vote.argmax())
            if vote[level] < 240:
                break
            vote[max(0, level - 22) : min(256, level + 22)] = 0
            matching = ok & (np.abs(g.astype("i2") - level) <= 8)
            n, labels, st, _ = cv2.connectedComponentsWithStats(
                matching.astype("u1"), connectivity=4
            )
            for i in np.flatnonzero(st[:, 4] >= max(380, 0.012 * W * H)):
                if not i:
                    continue
                ix, iy, tw, th, size = map(int, st[i])
                if max(tw, th) < 0.3 * span or min(tw, th) < 11 or size > min(48000, 0.66 * W * H):
                    continue
                body = labels[iy : iy + th, ix : ix + tw] == i
                if _bridged(body):
                    continue
                yy, xx = np.nonzero(body)
                z = (yy + iy + y, xx + ix + x)
                frame = int(reg[z][0])
                if not frame or np.any(reg[z] != frame):
                    continue
                if (
                    np.min(z[0]) == y
                    or np.max(z[0]) == b - 1
                    or np.min(z[1]) == x
                    or np.max(z[1]) == r - 1
                ):
                    continue
                ab = color.lab(image[z])[:, 1:]
                a, u = ab.T
                donor = (field[z] > 0.13) & (a > 6) & (u > 8) & (a < 38) & (u < 46)
                if donor.sum() < max(125, 0.27 * size):
                    continue
                mid = np.median(ab[donor], axis=0)
                if min(mid) < 9 or np.median(color.norm(ab[donor] - mid)) > 8:
                    continue
                target = (
                    (a < 0.53 * mid[0])
                    & (u < 0.72 * mid[1])
                    & (a > -12)
                    & (u > -12)
                    & (field[z] > -0.46)
                )
                if target.sum() < max(64, 0.06 * size):
                    continue
                witness = True
                for v in (p.precise, p.context, mate):
                    if v is None:
                        continue
                    swatch = color.lab(v[z])[:, 1:]
                    who = np.median(swatch[donor], axis=0)
                    part = np.median(swatch[target], axis=0)
                    if (
                        who[0] < 2
                        or part[0] < 1
                        or min(who[1], part[1]) < 7
                        or np.linalg.norm(part - who) > 10
                        or np.linalg.norm(part) < 12
                    ):
                        witness = False
                        break
                if witness:
                    yield Sheet(tuple(box), int(actor), frame, *z, level, donor, target, ok)


def lines(sheet, group):
    for side in range(2):
        arm = consensus(group, side)
        if arm is None:
            continue
        shape, L = arm
        if not (0.14 * hp.extent(sheet.box) <= L <= 1.16 * hp.extent(sheet.box)):
            continue
        anchors = []
        for j in (0, 1):
            a, b = shape[j : j + 2]
            anchors.append(np.linspace(a, b, 24))
        rays = np.concatenate(anchors)
        pos = np.column_stack([sheet.x, sheet.y]).astype("f")
        if len(pos) > 48000:
            continue
        d = np.sqrt((pos[:, 0, None] - rays[:, 0]) ** 2 + (pos[:, 1, None] - rays[:, 1]) ** 2)
        near = np.min(d, 0) < max(2, 0.035 * L)
        if min(near[:24].mean(), near[24:].mean()) < 0.78:
            continue
        acc = d[:, :12].min(1) < 0.20 * L
        donor = acc & sheet.anchor
        if donor.sum() < 72:
            continue
        path = d[:, 19:].min(1)
        loss = sheet.deficit & (path < 0.15 * L)
        if loss.sum() < 64 or loss.mean() < 0.03 or np.mean(loss[sheet.deficit]) < 0.28:
            continue
        # The fingertips can be occluded. Keep the reach bounded around the wrist.
        wrist = shape[2]
        distance = np.linalg.norm(pos - wrist, axis=1)
        choose = (path < 0.16 * L) | (distance < 0.28 * L)
        base = (sheet.y[donor], sheet.x[donor])
        area = (sheet.y[choose], sheet.x[choose])
        yield dict(
            actor=sheet.actor,
            panel=sheet.frame,
            level=sheet.g,
            box=sheet.box,
            side=side,
            joints=np.rint(shape[:3]).astype(int).tolist(),
            length=L,
            base=base,
            area=area,
            weak=int(loss.sum()),
        )


def fingertip(p, held, sheet, record, obs, mate):
    # Adjacent hands require a second pose with its own stable fingers.
    x, y, r, b = sheet.box
    sl = np.s_[y:b, x:r]
    H, W = b - y, r - x
    g = p.g[sl]
    base = np.zeros((H, W), "u1")
    base[record["area"][0] - y, record["area"][1] - x] = 1
    main = np.zeros_like(base)
    main[sheet.y - y, sheet.x - x] = 1
    level = sheet.g
    L = record["length"]
    permitted = (
        (p.mat[sl] == 1)
        & (p.prior[sl] == 1)
        & (p.owners[sl] == sheet.actor)
        & (p.claims[sl] == 0)
        & ~p.lock[sl]
        & ~held[sl]
    )
    permitted &= sheet.allowed
    mask = permitted & (np.abs(g.astype("i2") - level) <= 13)
    n, labels, st, _ = cv2.connectedComponentsWithStats(mask.astype("u1"), connectivity=4)
    group = [v.joints for v in obs if v.key[1] == 1 - record["side"]]
    # The far shoulder can be partly occluded. Require its confidence
    # and six distinct views, with a tighter elbow and wrist tolerance.
    if mate is not None and consensus(obs, 1 - record["side"], distal=True) is not None:
        pose = np.median(group, 0)
        arm = pose[1:3, :2]
        known = np.float32(record["joints"])
        scatter = np.median(
            np.linalg.norm(np.float32(group)[:, 1:4, :2] - pose[None, 1:4, :2], axis=2)
        )
        points = pose[3:, :2]
        if (
            scatter < 0.052 * L
            and np.min(pose[1:4, 2]) >= 2.1
            and np.median(pose[3:, 2]) > 2.6
            and np.linalg.norm(arm[1] - known[2]) < 0.34 * L
            and np.linalg.norm(arm[0] - known[1]) < 0.5 * L
            and np.linalg.norm(arm[1] - points[0]) < 0.09 * L
        ):
            path = np.linspace(*arm, 20)
            path -= np.float32([x, y])
            tips = points - np.float32([x, y])
            for i in np.flatnonzero(
                (st[:, 4] >= max(23, 0.005 * L * L)) & (st[:, 4] < 0.19 * L * L)
            ):
                if not i:
                    continue
                ix, iy, tw, th, _ = map(int, st[i])
                view = np.s_[iy : iy + th, ix : ix + tw]
                if np.any(main[view][labels[view] == i]):
                    continue
                a, c = np.nonzero(labels[view] == i)
                a += iy
                c += ix

                def distance(ray):
                    return np.sqrt(
                        (c[:, None] - ray[None, :, 0]) ** 2 + (a[:, None] - ray[None, :, 1]) ** 2
                    )

                d = distance(path)
                dt = distance(tips)
                if np.mean(np.minimum(d.min(1), dt.min(1)) < 0.095 * L) < 0.73:
                    continue
                shaft = np.mean(d.min(0) < 0.059 * L)
                fingers = np.mean(dt.min(0) < 0.048 * L)
                if shaft < 0.73 and fingers < 0.36:
                    continue
                z = a + y, c + x
                if not all(frac(bright(v[z])) > 0.78 for v in (p.precise, p.context, mate)):
                    continue
                base[a, c] = 1
    # Follow the ink ramp only *inside* the body map and only near an accepted cell.
    region = (
        (cv2.dilate(base, np.ones((3, 3), "u1")) != 0) & permitted & (g > 74) & (g <= level + 12)
    )
    yy, xx = np.nonzero(region)
    return yy + y, xx + x


def tint(before, anchor, area):
    a = anchor
    at = area
    ab = color.lab(before[a])[:, 1:]
    donor = np.median(ab, 0)
    yref = max(1.0, float(np.median(ml.luma(before[a][None]))))
    pix = before[at]
    old = color.lab(pix)[:, 1:]
    delta = np.linalg.norm(old - donor, axis=1)
    temp = ml.luma(pix[None])[0]
    u, v = old.T
    protect = (u < -12) | (u > 28) | (v < -10) | (v > 46)
    weight = np.clip((delta - 4) / 18, 0, 1) * np.clip((donor[0] - u + 2) / 12, 0, 1)
    weight *= np.clip((temp - 49) / 90, 0, 1)
    weight[protect] = 0
    # Retain some ambient reflection and preserve the existing brightness.
    target = donor[None] * (0.58 + 0.42 * np.clip(temp / yref, 0.15, 1.10))[:, None]
    mapped = old + 0.93 * weight[:, None] * (target - old)
    change = weight > 0
    return tuple(x[change] for x in at), temp[change], mapped[change]
