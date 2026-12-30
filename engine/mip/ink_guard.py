"""Recheck blank OCR rectangles against a registered print donor, without touching type."""
import cv2
import numpy as np

VERSION = 'ink-guard/3'


def _spread(m, radius):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    return cv2.dilate(m.astype('uint8'), kernel) > 0


def permanent(scan, guard, locked):
    """Keep distinct hard masks for the translation, polygons and printed letter faces."""
    if (scan.dtype != np.uint8 or scan.ndim != 2 or
            any(m.shape != scan.shape or m.dtype != np.bool_ for m in (guard,locked))
            or np.any(locked & ~guard)):
        raise ValueError('Несовместимые маски печати.')
    core = scan <= 122
    m, dark = cv2.connectedComponents(core.astype('uint8'))
    inside = np.bincount(dark[guard], minlength=m)
    outside = np.bincount(dark[~guard], minlength=m)
    glyph = core & (inside[dark] >= 3*outside[dark])
    # A long stroke crossing the box is usually linework. Preserve its black ink
    # too, but do not add a white outlining stripe along the entire contour.
    ink = core | _spread(glyph, 1) | (
        cv2.dilate(((scan < 54) & glyph).astype('uint8'), np.ones((3,3),'uint8')) > 0)
    # Inverted type, hollow sound effects and small counters can be as bright as
    # paper. Test connectivity on the uncut page so the box edge is never a stroke.
    n, labels, stats, _ = cv2.connectedComponentsWithStats((scan > 150).astype('uint8'),connectivity=4)
    area = stats[:,cv2.CC_STAT_AREA]
    light = np.bincount(labels[scan >= 238], minlength=n)
    exterior = np.bincount(labels[~guard], minlength=n)
    border = np.bincount(labels[_spread(glyph,2)],minlength=n)
    enclosed = (exterior <= .02*area) & ((light > .55*area) | (area < 56)) & (border > 0)
    enclosed[0] = False
    bright = (scan >= 227) & _spread(glyph, 2)
    return locked | (guard & (ink | bright | enclosed[labels]))


def restore(scan, current, donor, guard, locked):
    """Only unpainted paper in OCR rectangles may be replaced. No re-render or writes.

    Both surrounding evidence and a registered colour donor are required. The
    returned mask is the actual diff, not a suggestion for editing more pixels.
    """
    fixed = permanent(scan, guard, locked)
    if any(im.shape != scan.shape+(3,) or im.dtype != np.uint8 for im in (current,donor)):
        raise ValueError('Для проверки нужны совмещённые страницы одного размера.')
    permitted = guard & ~fixed & (np.ptp(current,axis=2) <= 1)
    result = current.copy()
    chroma = np.ptp(donor,axis=2)
    # Match the protected and unprotected sides at each seam. Large bubbles,
    # paper borders and neutral onomatopoeia must not seed a correction.
    outer = ~guard & (np.ptp(current,axis=2) >= 13) & (scan > 122)
    outer &= cv2.absdiff(current,donor).max(axis=2) <= 12
    near = _spread(outer, 4)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((guard & ~locked).astype('uint8'))
    regions = []
    for i in range(1,count):
        x,y,w,h,area = map(int,stats[i])
        if area < 48 or area > .14*scan.size:
            continue
        z = np.s_[y:y+h,x:x+w]
        available = (labels[z]==i) & permitted[z]
        strong = (chroma[z] >= 16) & available
        if strong.sum() < 25 or (strong & near[z]).sum() < max(7,.09*min(w,h)):
            continue
        # A dark outline separates regions. Only a connected side with a colour
        # continuation from outside the rectangle can supply a large patch.
        n, chunks = cv2.connectedComponents(available.astype('uint8'),connectivity=4)
        sizes = np.bincount(chunks.ravel(),minlength=n)
        seeds = np.bincount(chunks[near[z] & strong],minlength=n)
        pigment = np.bincount(chunks[strong],minlength=n)
        usable = (sizes >= 12) & (seeds >= 3) & (pigment >= .10*sizes)
        if strong.sum() < .07*area:
            # A large sound-effect box can clip the very tip of a coloured
            # object. Judge only the connected piece behind the contour. A
            # small patch touching paper or shadow alone is insufficient.
            touch = _spread(outer,1)[z] & strong
            seam = np.bincount(chunks[touch],minlength=n)
            usable &= ((seeds >= 12) & (seam >= 5) & (pigment >= .50*sizes)
                       & (sizes <= .12*area))
        else:
            if not usable[1:].any():
                continue
            # Isolated regions in the same patch (a seam, small ornament or folds)
            # may be separated from the edge even though the donor has strong colour.
            usable |= (sizes>=8) & (pigment >= .30*sizes)
        usable[0] = False
        fill = usable[chunks]
        if fill.sum() < 24:
            continue
        result[z][fill] = donor[z][fill]
        regions.append(dict(box=[x,y,x+w,y+h],released=int(fill.sum()),
                            support=int(seeds[usable].sum()),corner=bool(strong.sum()<.07*area)))
    actual = np.any(current != result,axis=2)
    if (actual & (~guard | fixed)).any():
        raise ValueError('Изменились буквы или рисунок вне зоны проверки.')
    return result,actual,dict(version=VERSION,regions=regions,changed=int(actual.sum()),
                              protected=int(fixed.sum()))
