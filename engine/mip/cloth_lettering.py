"""Conservative scan lettering recovery inside confirmed horizontal OCR boxes."""

import math
from collections import Counter

import cv2
import numpy as np


_NEIGHBOURS = np.ones((3, 3), np.uint8)
_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def _bounds(box):
    try:
        coords = np.asarray(box)
        if coords.shape != (4,) or coords.dtype.kind not in "iuf":
            return None
        if not np.isfinite(coords).all():
            return None
        l, t, r, b = map(float, coords)
        return math.floor(l), math.floor(t), math.ceil(r), math.ceil(b)
    except (TypeError, ValueError, OverflowError):
        return None


def _letter_rects(core):
    """Require several glyphs on one baseline. Rules and large blobs veto a box."""
    _, _, w, h = cv2.boundingRect(core)
    if h < 7 or h < 0.4 * core.shape[0] or w < 0.7 * h:
        return None
    coverage = np.count_nonzero(core) / (w * h)
    if not 0.045 <= coverage <= 0.68:
        return None

    _, _, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    letters, marks = [], []
    for left, top, width, height, area in stats[1:].tolist():
        if width > 1.9 * h or (width > 0.35 * h and width > 4 * height):
            return None
        if height >= 0.45 * h and area >= max(5, 0.018 * h * h):
            letters.append((left, top, width, height))
        else:
            marks.append((left, top, width, height))
    if len(letters) < 2:
        return None

    bottoms = [top + height for _, top, _, height in letters]
    if max(bottoms) - min(bottoms) > 0.35 * h:
        return None
    # Detached dots must be part of a stem or baseline punctuation. Reject
    # isolated marks between letters and unexplained strokes over the word.
    for left, top, width, height in marks:
        if abs(top + height - max(bottoms)) <= 0.18 * h:
            continue
        if not any(x <= left + width / 2 <= x + w and
                   (top + height <= y or top >= y + hh)
                   for x, y, w, hh in letters):
            return None

    # Find narrow scratches in otherwise broad print, including ones joined
    # to a glyph. Naturally thin fonts have no reliable thickness reference.
    centres = cv2.erode(core, _CROSS)
    thin = core & (cv2.dilate(centres, _NEIGHBOURS, iterations=2) == 0)
    if 0 < np.count_nonzero(thin) <= 0.15 * np.count_nonzero(core):
        stats = cv2.connectedComponentsWithStats(thin)[2][1:]
        if np.any(stats[:, 2:4] > max(3, h * 0.25)):
            return None
    return letters


def _aligned(source, render, radius, minimum):
    # A brightened or slightly softened print can still match at zero offset.
    # Reject a better translated match instead of moving any pixels to meet it.
    if render[radius:-radius, radius:-radius].min() > 195:
        return False
    scores = cv2.matchTemplate(render, source, cv2.TM_CCOEFF_NORMED)
    centre = float(scores[radius, radius])
    return centre >= minimum and centre >= float(scores.max()) - 0.002


def _inspect(gray, rgb, margin):
    """Return a local ink stencil or a reason to decline the entire word."""
    inner = np.s_[margin:-margin, margin:-margin]
    src = gray[inner]
    core = (src < 180).astype(np.uint8)
    if not np.any(src < 120):
        return None, "no_dark_print"
    letters = _letter_rects(core)
    if letters is None:
        return None, "ambiguous_shape"

    # The outer guard must be continuous paper. An intersecting drawing, rule
    # or word clipped by an OCR box has to fail before any change is made.
    if np.any(np.ptp(rgb, axis=2) > 16):
        return None, "colour"
    rendered = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    near_ink = cv2.dilate(core, _NEIGHBOURS).astype(bool)
    paper = np.ones(gray.shape, bool)
    paper[inner] = ~near_ink
    if np.count_nonzero(paper[inner]) < 0.10 * src.size:
        return None, "insufficient_paper"
    white = np.minimum(gray[paper], rendered[paper])
    if white.min() < 226 or np.count_nonzero(white < 243) > 0.015 * white.size:
        return None, "not_white"

    dst = rendered[inner]
    if np.any((src >= 245) & (dst < 160)):
        return None, "extra_ink"
    if not _aligned(src, rendered, margin, 0.84):
        return None, "word_mismatch"
    for x, y, w, h in letters:
        # A long line can correlate very well with one shifted glyph. One
        # pixel of context also gives a solid vertical stem a measurable edge.
        l, t = margin + x, margin + y
        r, b = l + w, t + h
        ref = gray[t - 1:b + 1, l - 1:r + 1]
        test = rendered[t - 2:b + 2, l - 2:r + 2]
        if not _aligned(ref, test, 1, 0.70):
            return None, "glyph_mismatch"

    # No rectangular paste. Keep the white field, including tinted paper,
    # exactly as rendered. Restore antialiasing only adjacent to source ink.
    cutoff = 255 if gray[paper].min() == 255 else 245
    return near_ink & (src < cutoff), None


def restore(gray, rgb, boxes):
    """Return (new RGB image, exact changed-pixel mask, JSON-safe counters).

    Coordinates are scan pixels [left, top, right, bottom), with exclusive
    right and bottom edges. Each word or single-line box is checked against
    the original render, so overlaps and input order cannot affect the image.
    Unconfirmed shapes, colours and alignment are conservative no-ops.
    """
    if not isinstance(gray, np.ndarray) or gray.dtype != np.uint8 or gray.ndim != 2:
        raise ValueError("gray must be a uint8 HxW scan")
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8
            or rgb.shape != gray.shape + (3,)):
        raise ValueError("rgb must be a uint8 HxWx3 render matching the scan")

    height, width = gray.shape
    out = rgb.copy()
    changed = np.zeros(gray.shape, dtype=bool)
    rejected = Counter()
    count = accepted = changed_boxes = 0
    for box in (() if boxes is None else boxes):
        count += 1
        bounds = _bounds(box)
        if bounds is None:
            rejected["invalid_box"] += 1
            continue
        l, t, r, b = bounds
        margin = max(2, min(5, (b - t) // 10))
        if r - l < 5 or b - t < 7:
            rejected["small_or_empty"] += 1
            continue
        if min(l, t, width - r, height - b) < margin:
            rejected["missing_margin"] += 1
            continue
        patch = np.s_[t - margin:b + margin, l - margin:r + margin]
        ink, reason = _inspect(gray[patch], rgb[patch], margin)
        if reason is not None:
            rejected[reason] += 1
            continue
        accepted += 1
        region = np.s_[t:b, l:r]
        scan = gray[region]
        delta = ink & np.any(rgb[region] != scan[..., None], axis=2)
        if delta.any():
            changed_boxes += 1
            changed[region] |= delta
            out[region][delta] = scan[delta, None]
    notes = {
        "boxes": count,
        "accepted": accepted,
        "changed_boxes": changed_boxes,
        "changed_pixels": int(np.count_nonzero(changed)),
        "rejected": dict(rejected),
    }
    return out, changed, notes


def _paper_distance(rows):
    for distance in (0,1,2):
        sample=rows[distance]
        if sample.min()>=220 and (sample<240).mean()<.07:
            return distance


def _witnessed(gray,rgb,box,accent):
    """Two independent recognisers agreed on this specific word in the original.

    Recover a missing breve or diaeresis only when the token actually contains
    one. An unaccounted dark stroke in the render always cancels a correction.
    """
    bounds=_bounds(box)
    if not bounds:
        return 'geometry'
    l,t,r,b=bounds
    h,w=b-t,r-l
    if min(l,t,gray.shape[1]-r,gray.shape[0]-b)<4 or h<9 or w<1.6*h or h>72 or w>25*h:
        return 'geometry'
    src=gray[t-3:b+3,l-3:r+3]
    view=rgb[t-3:b+3,l-3:r+3]
    tone=cv2.cvtColor(view,cv2.COLOR_RGB2GRAY)
    paper=np.minimum(src,tone)
    pads=[_paper_distance(rows) for rows in (paper[2::-1,3:-3],paper[-3:,3:-3],
                                            paper[3:-3,2::-1].T,paper[3:-3,-3:].T)]
    if None in pads:
        return 'paper'
    dy,dy2,dx,dx2=pads
    inner=np.s_[3-dy:3+h+dy2,3-dx:3+w+dx2]
    s=src[inner]
    u=tone[inner]
    spread=np.ptp(view[inner],axis=2)
    if spread.max()>25 or np.percentile(spread,97)>11:
        return 'colour'
    for z in (s,u):
        if not .11<(z<132).mean()<.68 or (z>235).mean()<.32:
            return 'level'
        field=z<160
        if field.mean(1).max()>.84 or (field.mean(0)<.24).sum()<2:
            return 'rule'
        _,_,stats,_=cv2.connectedComponentsWithStats(field.astype('uint8'),connectivity=8)
        glyphs=[row for row in stats[1:] if row[3]>=.44*z.shape[0] and row[4]>=5]
        if len(glyphs)<2 or max(row[2] for row in glyphs)>3.6*z.shape[0]:
            return 'shape'
    scores=cv2.matchTemplate(tone,s,cv2.TM_CCOEFF_NORMED)
    current=scores[3-dy,3-dx]
    if current<.90 or current<scores.max()-.002:
        return 'registration'
    def absent(a,b):
        return (a<120)&(cv2.dilate(np.uint8(b<190),_NEIGHBOURS)==0)
    if absent(u,s).any():
        return 'extra_ink'
    missing=absent(s,u)
    if missing.any():
        row,col=np.where(missing)
        if (not accent or current<.94 or row.max()>.30*h or len(row)>max(4,.03*h*w)
                or not np.all((s[int(.28*h):,col]<140).any(axis=0))):
            return 'missing_ink'
    band=cv2.dilate(np.uint8((s<208)|(u<208)),_NEIGHBOURS)>0
    return np.s_[t-dy:b+dy2,l-dx:r+dx2],band


def restore_witnessed(gray,rgb,observations):
    """Only for source tokens agreed by the two local readers. No text is retained.

    Each entry holds the native box plus a boolean permitting an accent above a
    letter. Overlapping word stencils may only write the same source intensity.
    """
    if (gray.ndim!=2 or gray.dtype!=np.uint8 or rgb.dtype!=np.uint8 or rgb.shape!=(*gray.shape,3)):
        raise ValueError('Expected native scan and RGB image')
    out=rgb.copy()
    changes=np.zeros(gray.shape,bool)
    rejected=Counter()
    accepted=0
    for box,accent in observations:
        if not isinstance(accent,bool):
            raise ValueError('Expected a diacritic flag')
        result=_witnessed(gray,rgb,box,accent)
        if isinstance(result,str):
            rejected[result]+=1
            continue
        area,band=result
        delta=band&np.any(rgb[area]!=gray[area][...,None],axis=2)
        out[area][delta]=gray[area][delta,None]
        changes[area]|=delta
        accepted+=1
    return out,changes,dict(accepted=accepted,rejected=dict(rejected),pixels=int(changes.sum()))
