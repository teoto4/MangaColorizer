"""Direct MOSS print. The donor supplies colour and broad lighting, never glyphs or linework."""
import cv2
import numpy as np
import registration

from . import moss_detail, moss_light as ml, press_bubbles, press_edges

VERSION = 'moss-direct-1'


def ramp(x, low, high):
    return np.clip((x - low) / (high - low), 0, 1)


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def paper(gray, boxes, root, stop):
    """Lock ink, lettering, blank gutters and speech paper on the original grid."""
    lock = np.zeros_like(gray, bool)
    evidence = press_bubbles.estimate(root, gray, stop)
    count = 0
    if evidence is not None:
        mask, _, count = press_bubbles.geometry(evidence[0], gray.shape[::-1])
        lock |= mask
    for l, t, r, b in boxes[1]:
        g = gray[t:b, l:r]
        if g.size and g.size < .11 * gray.size:
            if np.mean(g > 230) > .53:
                lock[t:b, l:r] = True
            else:
                lock[t:b, l:r] |= g <= 32
    # A single broken frame must not flood a white face or a hand.
    for view, blocked in ((gray, lock), (gray.T, lock.T)):
        blank = np.mean(view >= 248, axis=1) > .996
        blocked[blank] |= view[blank] >= 248
    if evidence is None:
        lock |= registration.protect_text(gray, boxes) & (gray > 32)
    return lock, count


def align(gray, raw):
    if (gray.ndim != 2 or raw.ndim != 3 or raw.shape[2] != 3 or
            gray.dtype != np.uint8 or raw.dtype != np.uint8 or min(raw.shape[:2]) < 96 or
            abs(gray.shape[1]/gray.shape[0] - raw.shape[1]/raw.shape[0]) > .035):
        raise ValueError('Несовместимая геометрия скана и MOSS')
    # Only resample the donor. Flow, colours, masks and output have the
    # exact dimensions of the input scan, including odd widths and heights.
    if raw.shape[:2] != gray.shape:
        raw = cv2.resize(raw, gray.shape[::-1], interpolation=cv2.INTER_CUBIC)
    donor, info = registration.align(gray, raw)
    if info['selected'] < .52:
        retry = moss_detail.retry(gray, raw, info)
        if retry is None:
            raise ValueError('MOSS не удержал расположение линий. Сырой слой сохранён отдельно.')
        donor, info = retry
    if donor.shape[:2] != gray.shape:
        raise ValueError('Слой MOSS не совпадает с размерами скана')
    return donor, info


def field(gray, donor):
    """Normalized tone slices suppress donor lines without blurring across ink."""
    if donor.shape[:2] != gray.shape:
        raise ValueError('Нельзя перенести цвет между разными сетками')
    src = blur(gray.astype('f'), .62)
    radius = float(np.clip(max(gray.shape)/1152, .8, 2.2))
    y = ml.luma(donor)
    a, b = registration.gradients(src), registration.gradients(y)
    def energy(x):
        return ml.mean((x*x).sum(2), 15)
    confidence = blur(ramp(1 - energy(a-b)/(energy(a)+energy(b)+.03), .16, .77), 4.)
    del a, b
    # Suppress the shadow of a displaced thin pen line. Keep wide, true shadows.
    pen = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    clean = cv2.morphologyEx(y, cv2.MORPH_CLOSE, pen)
    donor_shade = .32 * clean + .68 * y
    valid = (.04 + .96 * ramp(y - clean, -60, -8)) * (.04 + .96 * ramp(y, 10, 65))
    valid *= .03 + .97 * ramp(src, 20, 84)
    # A dark donor edge with no supporting line in the original often leaves
    # a ghost on light paper, particularly on profiles and along pale sleeves.
    # Do not mistake a whole newly shaded background for a displaced edge.
    # Require a field of independent dark samples on light paper.
    broad = ramp(ml.mean(np.float32((src>195) & (y<155)), round(24*radius)), .30, .58)
    valid *= .01 + .99 * np.maximum(.60*broad, ramp(y-src, -170, -94))
    signal = np.dstack((donor_shade - src, donor.astype('f') - y[..., None]))
    # Group neighbours by source tone, disregarding the donor's own strokes.
    # Average several bands instead of snapping to a hard skin/cloth threshold.
    mix = np.zeros_like(signal)
    denom = np.zeros_like(src)
    for center in (36, 82, 128, 174, 220, 260):
        weight = np.exp(-.5 * ((src - center)/25)**2)
        samples = valid * weight
        mix += blur(signal * samples[..., None], 1.52*radius) * weight[..., None]
        denom += blur(samples, 1.52*radius) * weight
    mix /= np.maximum(.016, denom)[..., None]
    del signal, samples, weight, denom, valid, clean, donor_shade
    # Reduce colour painted in a blank patch by an unrelated donor shadow.
    mix[..., 0] = np.clip(mix[..., 0], -124 - 46*broad, 84)
    mix = ml.guided(src, mix, max(2, round(2*radius)), 360)
    # Return thin highlights in light, continuous areas. No high-frequency
    # dark residual is copied from the raw or a displaced stroke.
    glint = (blur(y, .6) - blur(y, 4.)).clip(0, 38)
    mix[...,0] += .75 * glint * ramp(y, 162, 230) * ramp(src, 120, 225)
    mix[...,0] = np.where(mix[...,0] < -4, mix[...,0]*1.09, mix[...,0])
    # Find spurious little dark shapes on uninterrupted bright paper.
    # Require nearby evidence for a brighter surface. A large dark painting
    # without such a witness is allowed to remain dark.
    white = ramp(src, 210, 246)
    trust = white * ramp(y-src, -95, -44)
    r = round(29 * radius)
    count = ml.mean(trust, r)
    background = ml.mean(mix * trust[..., None], r) / np.maximum(.035, count)[..., None]
    gap = background[..., 0] - mix[..., 0]
    risk = (white * (1-ramp(confidence, .18, .63)) * ramp(src-y, 105, 156)
            * ramp(count, .055, .23) * ramp(gap, 22, 65))
    # A soft boundary avoids the cut-out effect of a hard colour veto.
    risk = blur(cv2.dilate(risk, np.ones((15, 15),'uint8')), 5.) * white * (1.-broad)
    mix += (background-mix) * risk[..., None]
    return mix, np.maximum(confidence, broad)


def render(gray, raw, lock, panels, stop=lambda: False, *, save_aligned=None):
    """One render from one raw. Reduce local shade only if the scan cannot support it."""
    if lock.shape != gray.shape or lock.dtype != np.bool_:
        raise ValueError('Неверная маска защиты')
    donor, meta = align(gray, raw)
    if save_aligned is not None:
        save_aligned(donor)
    if stop():
        raise InterruptedError('MOSS остановлен')
    f, q = field(gray, donor)
    y = gray.astype('f')
    locked = lock | (gray <= 32)
    alpha = ramp(y, 32, 94) * (.83 + .18*q)
    # Dampen only near borders and halftones instead of weakening a whole panel.
    contrast = np.abs(y - blur(y, 2.4))
    alpha *= (1 - .28*ramp(blur(contrast, 1.5), 6, 40))
    alpha[locked] = 0
    pigment = f[..., 1:] * (ramp(y, 32, 83) * (1.08 + .115*q))[..., None]
    warm = ramp(pigment[...,0]-pigment[...,2], 12, 46) * ramp(y, 128, 210)
    pigment *= (1 - .139*warm)[...,None]
    delta = f[..., 0] * alpha - alpha * np.minimum(4, np.ptp(pigment, axis=2) * .14)
    original = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    del f, contrast, alpha, warm
    # Do not let near-white paper clip every channel down to grey.
    room = np.maximum(0, pigment.max(axis=2))
    # Soft reflections inside solid ink fills. Never touch an edge or a fine stroke.
    solid = np.uint8(y <= 32)
    region = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, np.ones((3, 3), 'uint8'))
    dist = cv2.distanceTransform(region, cv2.DIST_L2, 5)
    reach = np.clip(max(gray.shape) / 1790, .7, 2)
    soft = ramp(dist / reach, 1.15, 5.2)
    soft = soft*soft*(3.-2.*soft)
    large = blur(donor.astype('f'), 1.25)
    # Far inside a solid fill there is no scan detail for optical flow to
    # follow. Prefer the original, undistorted light here if both agree on dark.
    plain = cv2.resize(raw, gray.shape[::-1], interpolation=cv2.INTER_CUBIC)
    stable = ramp(dist, 10, 34) * (1-ramp(blur(ml.luma(plain),5),64,106))
    large += (blur(plain.astype('f'), 1.1) - large) * stable[...,None]
    light = large @ np.float32([.299,.587,.114])
    rich = ramp(np.ptp(large,2), 24, 66)
    deep = (.78 + .22*q) * soft * ramp(light, 3, 16)
    # Retain short streaks of light surrounded by a dark surface. Suppress
    # large white sky patches inadvertently aligned to the outer silhouette.
    shine = ramp(light - blur(light, 6), 9, 52)
    deep *= (1 - (.83-.25*shine)*ramp(light, 118, 216))
    deep *= np.minimum(1, (80+rich*46+shine*48) / np.maximum(1, large.max(2)))
    # Restrict to dense black interiors. Thin pen strokes remain completely
    # locked, even along the boundary of a solid fill.
    dense = ml.mean(solid.astype('f'), max(4, round(reach*6)))
    deep *= ramp(dense, .62, .83)
    # At a T junction two narrow strokes can look dense. Require a solid
    # neighbourhood wider than both strokes before allowing any reflection.
    radius = max(4, round(5*reach))
    kernel = np.ones((2*radius+1, 2*radius+1), 'uint8')
    interior = cv2.morphologyEx(region, cv2.MORPH_OPEN, kernel) != 0
    deep[lock | ~interior | (y > 32) | (dist <= 1.42)] = 0.
    dark = deep > .001
    reflection = np.rint(large[dark]*deep[dark,None]).astype(np.uint8)
    del large, deep, light, rich, soft, dist, stable, plain, dense, shine, donor, q
    protected = locked & ~dark
    trials = []
    for amount in (.95, .84, .65, .42):
        if stop():
            raise InterruptedError('MOSS остановлен')
        target = np.minimum(y + amount*delta, 255 - room * (.96 * amount + .04))
        target = np.clip(ml.ink_floor(y, y, target), 0, 255)
        out = ml.gamut_map(target, pigment)
        out[locked] = original[locked]
        out[dark] = np.maximum(out[dark], np.uint8(np.rint(reflection*min(1.,amount/.83))))
        out, repair = press_edges.recover(gray, original, original, protected, out, stop,
                                         interior=dark)
        checks = audit(gray, original, out, protected, panels)
        bad = [p['panel'] for p in checks if not p['passed']]
        trials.append(dict(amount=amount, rejected=bad))
        if not bad:
            return out, dict(version=VERSION, alignment=meta, checks=checks, trials=trials,
                             recovery=repair, locked=int(protected.sum()), ink_errors=0,
                             dark_pixels=int(np.any(out[dark]!=original[dark],axis=1).sum()))
    raise ValueError('Геометрия не прошла проверку. Сырой слой сохранён отдельно.')


def audit(gray, original, out, protected, panels):
    if out.shape != original.shape or out.dtype != np.uint8 or not np.array_equal(
            out[protected], original[protected]):
        raise ValueError('Нарушена защита контуров или текста')
    reference = press_edges.geometry(gray, original, original)
    if press_edges.blocked(reference, ml.luma(out)).any():
        raise ValueError('Ослаблены штрихи скана')
    checks = []
    for p in [*panels, dict(id='whole-page', rect=[0, 0, *gray.shape[::-1]])]:
        x, y, r, b = p['rect']
        g, old, img = (a[y:b,x:r] for a in (gray,original,out))
        n, kept = ml.line_check(g,old,img)
        score = registration.match_score(g,img)
        error = float(np.abs(ml.luma(img)-g).mean())
        ok = n == kept and (n < 160 or score >= (.92 if p['id']=='whole-page' else .86)) and error < 49
        checks.append(dict(panel=p['id'], candidate_match=score, edges=n,
                           retained=kept, luma_error=round(error,3), passed=ok))
    return checks
