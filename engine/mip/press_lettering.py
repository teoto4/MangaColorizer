"""Recover demonstrable blank notches *outside* printed speech.

Only initially locked paper is eligible here. Earlier material corrections,
explicit protection, genuine margins, unframed text and source ink win.
Neither a rectangle nor the optional neural estimate can authorize colour
alone. Colour evidence is local and is never carried to the next page.
"""

import cv2
import numpy as np
import registration
from . import moss_light as ml, press_bubbles, press_edges, press_pigment
from .press_finish import text_mask, validate
from dataclasses import replace
from hashlib import sha256


def permanent(gray, job):
    fixed = registration.protect_text(gray, [[], []])
    for area in job['chapter'].get('guide', {}).get('areas', []):
        if area['kind'] == 'keep':
            x, y, r, b = area['rect']
            fixed[y:b, x:r] = True
    for area in job.get('review', {}).get('patches', []):
        x, y, r, b = area['rect']
        fixed[y:b, x:r] = True
    return fixed


def expanded(a, r):
    return cv2.dilate(
        np.uint8(a), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r * 2 + 1, r * 2 + 1))
    ).astype(bool)


def suspects(p, mask, surface, text, permanent):
    # When a balloon matches a detected text block, a corner outside the
    # paper contour may carry actual art. Unmatched text still wins.
    grey = p.g
    h, w = grey.shape
    scale = max(1.0, max(h, w) / 1700.0)
    votes = np.zeros_like(grey, bool)
    rejected = votes.copy()
    ink = grey <= 138
    near = expanded(mask, round(4 * scale))
    matched = 0
    for l, t, r, b in [*p.captions, *[c['rect'] for c in p.layout.get('texts', [])]]:
        if l >= r or t >= b or r <= 0 or b <= 0 or l >= w or t >= h:
            continue
        x = np.s_[max(t, 0) : min(b, h), max(l, 0) : min(r, w)]
        m = mask[x]
        i = ink[x]
        if not m.size:
            continue
        support = float(m.mean())
        coverage = float(near[x][i].mean()) if i.sum() >= 12 else 0
        accepted = support >= 0.56 and coverage >= 0.72 and m.size <= 0.12 * grey.size
        matched += int(accepted)
        if accepted:
            votes[x] = True
        else:
            rejected[x] = True
    if not matched:
        return votes, votes, 0
    # Separate interior paper islands by original ink. A claim of
    # illumination can never bridge from a balloon through its outline.
    light = ~expanded(grey < 154, round(1.7 * scale))
    n, parts, stats, _ = cv2.connectedComponentsWithStats(np.uint8(light), connectivity=4)
    deep = cv2.erode(np.uint8(mask), np.ones((7, 7), np.uint8)) > 0
    painted = np.bincount(parts[deep], minlength=n)
    isolated = expanded(
        (painted < np.maximum(8, 0.003 * stats[:, 4]))[parts] & light, round(1.7 * scale)
    )
    predicted = expanded((surface >= 0.09) | mask, round(1 * scale))
    strict = expanded(ink, round(1 * scale))
    soft = expanded(rejected, round(5 * scale))
    veto = permanent | predicted | soft
    # Only an isolated cast outside the expected shape.
    # A silhouette notched by a rectangular lock must still lie outside
    # actual lettering and its antialiased edge. A stray sound effect or
    # a group of printed dots beyond the balloon is an additional veto.
    unknown = ink & votes & ~near
    stray = expanded(unknown, round(3 * scale))
    corner = text & p.lock & votes & ~strict & ~stray & isolated & ~veto & (grey >= 164)
    spill = p.lock & ~expanded(text, round(7 * scale)) & (grey >= 246) & ~veto
    # A distant unframed caption can share a white component with an arm
    # through a break in the ink. Use only a separate lobe of the original
    # locked white island. A broad continuation of any caption stays paper
    # even if a different balloon on the same page was detected correctly.
    if spill.any():
        del parts
        r = max(2, round(2 * scale))
        white = (grey >= 246) & p.lock & ~permanent
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        core = cv2.erode(np.uint8(white), kernel)
        count, section = cv2.connectedComponents(core, connectivity=4)
        kept = np.bincount(section[text | mask], minlength=count) == 0
        kept[0] = False
        spill &= expanded(kept[section], 2 * r)
        if rejected.any():
            distance = cv2.distanceTransform(np.uint8(~rejected), cv2.DIST_L2, 3)
            spill &= distance > 36 * scale
    return corner, spill, matched


def _restrict(g, base, delta, a):
    # Iteratively bound actual jumps along every newly flat edge. A single
    # alpha leaves each pixel on its own supported colour ray.
    it = 0
    while it < 24:
        it += 1
        offset = a[:, :, None] * delta
        view = base.astype('f') + offset
        old = a.copy()
        for axis in (0, 1):
            gray = np.swapaxes(g, 0, axis)
            original = np.swapaxes(base, 0, axis)
            v = np.swapaxes(view, 0, axis)
            soft = (cv2.absdiff(gray[1:], gray[:-1]) < 5) & (
                np.max(cv2.absdiff(original[1:], original[:-1]), axis=2) < 6
            )
            bad = soft & (np.max(np.abs(v[1:] - v[:-1]), axis=2) > 10.7)
            if not bad.any():
                continue
            y, x = np.where(bad)
            d = np.swapaxes(delta, 0, axis)
            cap = np.swapaxes(a, 0, axis)
            for step in (0, 1):
                curr = d[y + step, x]
                other = v[y + 1 - step, x]
                gap = original[y + step, x] - other
                allowance = 10.5 - gap * np.sign(curr)
                limit = np.where(curr == 0, 1, allowance / np.maximum(np.abs(curr), 0.05))
                ix = (y + step, x)
                cap[ix] = np.minimum(cap[ix], np.min(limit, axis=1).clip(0, 1))
        if np.all(a == old):
            break
    return a


def _locality(g, src, base, guess, allowed, stop):
    ref = press_edges.geometry(g, src, base)
    after = ml.luma(base)
    delta = guess.astype('f') - base.astype('f')
    delta[~allowed] = 0
    a = allowed.astype('f')
    for i in range(13):
        if stop():
            raise InterruptedError('Проверка реплик остановлена')
        result = np.rint(base + delta * a[:, :, None]).clip(0, 255).astype('uint8')
        y = ml.luma(result)
        fault = press_pigment._weak(g, after, y) | press_edges.blocked(ref, y)
        if np.any(fault):
            close = expanded(fault, 2 + min(i, 2))
            a[close] *= 0.78 if i < 7 else 0.4 if i < 10 else 0.0
        seam = press_pigment._seams(g, base, result)
        if not (fault.any() or seam.any()):
            return result
        a = _restrict(g, base, delta, a)
    return base


def _window(x, y, w, h, shape, r):
    return np.s_[max(0, y - r) : min(shape[0], y + h + r), max(0, x - r) : min(shape[1], x + w + r)]


def _hue(a):
    return a - a.mean(axis=-1, keepdims=True)


def _plan(page, base, draft, corner, spill, mask, excluded, field, stop=lambda: False):
    g = page.g
    if not corner.any() and not spill.any():
        return base, []
    # Raw light is only a sanity check; connect colour from the exterior,
    # without pasting the renderer's drawing through the original outlines.
    rgb = cv2.resize(draft, g.shape[::-1], interpolation=cv2.INTER_LINEAR)
    raw = cv2.GaussianBlur(rgb, (9, 9), 2.1)
    nearby = ~excluded & ~mask & (g >= 160)
    # Paper outside a rectangle needs independent evidence for a material.
    # Never assign it based on the word or the shape of the box alone.
    r = max(3, round(max(g.shape) / 410))
    opened = (
        spill
        & ((page.prior == 0) | (page.prior == 1))
        & (page.mat == 1)
        & (np.ptp(raw, axis=2) >= 19)
    )
    wide = cv2.morphologyEx(
        np.uint8(opened),
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r * 2 + 1, r * 2 + 1)),
    )
    seeds = opened & expanded(wide, 2 * r)
    body = seeds
    if seeds.any() and field is not None:
        warmth = raw[:, :, 0].astype('i2') - raw[:, :, 2]
        # Support the transition if the first map abstained. Require a continuation
        # of the unframed ink island and clear warm evidence from the raw draft.
        plausible = (
            (page.prior == 0)
            & ((page.mat == 1) | (page.mat == 0) | (page.mat == 10))
            & (field > -0.36)
            & (warmth >= 42)
            & (raw[:, :, 0] > raw[:, :, 1].astype('i2') + 10)
        )
        candidate = seeds | (spill & plausible & expanded(seeds, 4 * r))
        n, part = cv2.connectedComponents(np.uint8(candidate), connectivity=4)
        body = (np.bincount(part[seeds], minlength=n) > 0)[part] & candidate
        del part, plausible, warmth, candidate
    bare = np.max(cv2.absdiff(base, cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)), axis=2) <= 4
    n, l, st, _ = cv2.connectedComponentsWithStats(np.uint8(body | (bare & corner)), connectivity=4)
    tick = []
    dest = base.copy()
    remaining = g.size
    for j in np.argsort(-st[:, 4], kind='stable')[:150]:
        if not j:
            continue
        x, y, w, h, area = [int(v) for v in st[j]]
        if area < 56:
            break
        if area > 0.012 * g.size or w * h > 0.038 * g.size:
            continue
        if min(x, y, g.shape[1] - x - w, g.shape[0] - y - h) < 2:
            continue
        if stop():
            raise InterruptedError('Проверка реплик остановлена')
        s = _window(x, y, w, h, g.shape, 2 * r + 4)
        piece = l[s] == j
        skin = np.any(piece & body[s])
        if skin and np.any(piece & corner[s]):
            continue
        source = g[s]
        # Check for a missing chromatic layer on the expected paper.
        old = base[s]
        if ((source >= 214) & bare[s])[piece].mean() < 0.45:
            continue
        anchor = expanded(piece, r + 1) & nearby[s]
        if skin:
            anchor &= page.mat[s] == 1
            if np.mean(page.prior[s][piece] == 1) < 0.08 or np.mean(seeds[s][piece]) < 0.58:
                continue
        if anchor.sum() < max(15, 0.75 * np.sqrt(area)):
            continue
        delta = old.astype('f') - source[:, :, None]
        shift = np.median(delta[anchor], axis=0).astype('f')
        if not (-95 <= shift.min() and shift.max() <= 38 and np.ptp(shift) >= 9):
            continue
        # Decline ambiguous or multicoloured boundaries.
        inside = np.median(raw[s][piece], axis=0)
        first = _hue(shift)
        second = _hue(inside)
        sim = float(first @ second / max(1.0, np.linalg.norm(first) * np.linalg.norm(second)))
        if sim < 0.8 or np.ptp(inside) < 8:
            continue
        agree = anchor & (
            np.linalg.norm(_hue(delta) - first, axis=2) < max(11, np.ptp(first) * 0.60)
        )
        agree &= np.abs(delta.mean(axis=2) - shift.mean()) < 20
        if agree.sum() < anchor.sum() * 0.63:
            continue
        if skin:
            if not (
                inside[0] > inside[1] + 3 and inside[1] > inside[2] - 5 and np.ptp(first) >= 16
            ):
                continue
            ids = page.owners[s]

            # A contact across two identities must not borrow a palette. If
            # the ambiguous region splits, require matching independent samples.
            def supports(owner):
                local = anchor & (ids == owner)
                if local.sum() < 16:
                    return False
                ink = np.median(delta[local], axis=0)
                return bool(np.max(np.abs(ink - shift)) < max(11, 0.21 * np.ptp(first)))

            if not all(supports(person) for person in np.unique(ids[piece | anchor]) if person):
                continue
        # Transfer a soft field of *differences* from this surface.
        a = np.zeros_like(delta, dtype='f')
        z = agree.astype('f')
        a[agree] = delta[agree]
        for radius in (3, 7, 13, 23, 37, 59, 95):
            weight = cv2.boxFilter(
                z, -1, (2 * radius + 1,) * 2, normalize=False, borderType=cv2.BORDER_CONSTANT
            )
            mix = cv2.boxFilter(
                a, -1, (2 * radius + 1,) * 2, normalize=False, borderType=cv2.BORDER_CONSTANT
            ) / np.maximum(weight[:, :, None], 1)
            ok = (z == 0) & piece & (weight >= 3)
            a[ok] = mix[ok]
            z[ok] = 1
            if z[piece].min() > 0:
                break
        if z[piece].min() < 1:
            continue
        a = (
            cv2.GaussianBlur(a, (9, 9), 1.8)
            / cv2.GaussianBlur(z, (9, 9), 1.8).clip(0.01)[:, :, None]
        )
        if skin:
            a = 0.54 * a + 0.46 * shift
            key = ml.luma(raw[s])
            shadow = np.clip((np.percentile(key[piece], 82) - key) * 0.27, 0, 10)
            a -= shadow[:, :, None].astype('f')
        changed = np.rint(source[:, :, None] + a).clip(0, 255).astype('uint8')
        remaining -= piece.size
        if remaining < 0:
            break
        changed = _locality(source, page.context[s], old, changed, piece, stop)
        if np.mean(np.any(changed[piece] != old[piece], axis=1)) < 0.55:
            continue
        dest[s][piece] = changed[piece]
        tick.append(
            dict(
                rect=[x, y, x + w, y + h],
                region=area,
                changed=int(np.any(changed[piece] != old[piece], 1).sum()),
                shift=shift.astype(int).tolist(),
                donor=inside.astype(int).tolist(),
                support=int(agree.sum()),
                source='skin' if skin else 'corner',
            )
        )
    return dest, tick


def signature(mask):
    return sha256(np.packbits(mask).tobytes()).hexdigest()


def restore(p, base, image, draft, field, prior, checks, panels, job, network, stop):
    """Start from the fully inspected proof. Return to it on any failed test."""
    if stop():
        raise InterruptedError('Проверка реплик остановлена')
    g = p.g
    paper, surface, count = press_bubbles.geometry(network, g.shape[::-1])
    text = text_mask(p)
    fixed = permanent(g, job) | prior
    corners, spill, matched = suspects(p, paper, surface, text, fixed)
    out, regions = _plan(p, image, draft, corners, spill, paper, p.lock | fixed | text, field, stop)
    touched = np.any(out != image, axis=2)
    audit = dict(status='abstained', detected=count, matched=matched, changed=int(touched.sum()))
    if not touched.any():
        return image, checks, audit
    if (
        np.any(touched & (~p.lock | paper | fixed | (g < 164) | ~(corners | spill)))
        or not np.array_equal(image[touched], base[touched])
        or sum(row['changed'] for row in regions) != audit['changed']
    ):
        raise ValueError('Изменились защищённые детали у реплики')
    if stop():
        raise InterruptedError('Проверка реплик остановлена')
    y = ml.luma(out)
    if press_pigment._weak(g, ml.luma(image), y).any():
        raise ValueError('Потерян слабый штрих у реплики')
    for prior_image in (image, base):
        if (
            press_pigment._seams(g, prior_image, out).any()
            or press_edges.blocked(press_edges.geometry(g, p.context, prior_image), y).any()
        ):
            raise ValueError('Нарушена граница у реплики')
    effective = replace(p, lock=p.lock & ~touched)
    verified = validate(effective, checks, panels, out, (prior | text) & ~touched)
    legacy = registration.protect_text(g, job['boxes'])
    audit.update(
        status='hypothesis',
        regions=regions,
        legacy_reclassified=int((touched & legacy).sum()),
        corners=int((touched & corners).sum()),
        outside=int((touched & spill).sum()),
        scope=signature(touched),
        legacy_scope=signature(touched & legacy),
    )
    return out, verified, audit
