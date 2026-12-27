"""An optional, page-local check for desaturated visible hands.

No identities are inferred, saved or reused. Only measured chroma from the
same visible contour is proposed. All original strokes and exposure survive.
"""

import cv2
import numpy as np

from . import moss_light as ml, press_cells, press_pigment, surface_tint
from . import press_finish, press_hand_pose as hp, press_hand_contour as hc

VERSION = 'press-open-hand-1'


def freeze(page, image, sealed):
    g = page.g
    if (
        g.ndim != 2
        or g.dtype != np.uint8
        or g.size > 6500000
        or min(g.shape) < 32
        or page.strength is None
    ):
        raise ValueError('Неверные данные оригинала')
    for arr in (image, page.context, page.precise):
        if arr.dtype != np.uint8 or arr.shape != g.shape + (3,):
            raise ValueError('Неверные данные цвета')
    if not press_finish.valid_claims(page.claims, g.shape):
        raise ValueError('Неверные метки принадлежности волос')
    for arr in (page.mat, page.prior, page.owners, page.strength):
        if arr.shape != g.shape or arr.dtype != np.uint8:
            raise ValueError('Неверные карты материалов')
    for arr in (page.lock, sealed):
        if arr.dtype != np.bool_ or arr.shape != g.shape:
            raise ValueError('Неверная защита изображения')
    return page.lock | sealed | press_finish.text_mask(page) | (g <= 32)


def localize(page, image, frozen, requests, observations, log, stop, *, diagnostic=False):
    """Correlate only observations made in the supplied page's own figures."""
    hp.poll(stop)
    frames, blocked = press_cells._frame(page)
    blocked |= press_cells._faces(page)
    for portrait in page.portraits:
        if portrait.get('head'):
            blocked[hp.region(hp.valid_rect(portrait['head'], page.g.shape))] = True
    if len(observations) > 1536:
        raise ValueError('Лишние ракурсы кисти')
    hands = hp.fp.gather(observations)
    contours = []
    for req in requests:
        hp.poll(stop)
        if not req.signal and not diagnostic:
            continue
        row = log[req.number]
        matched = list(hp.candidates(req, hands, observations))
        if len(matched) != 1:
            row.update(reason='pose-ambiguous' if matched else 'pose-weak')
            continue
        hand, group, info = matched[0]
        contour, reason = hc.trace(page, image, frozen, frames, blocked, req, hand, group, info)
        row.update(reason=reason, trace=info)
        if contour is not None:
            contours.append((req, contour))
    return contours


def _chroma(rgb):
    return rgb.astype('f') - ml.luma(rgb)[..., None]


def _ramp(v):
    v = np.clip(v, 0.0, 1.0)
    return v * v * (3.0 - 2.0 * v)


def _new_seam(gray, before, after):
    """Include steps already amplified by the lighting pass from 5 to 11.

    An earlier print may be smoother than the supplied verified RGB. A new
    12-level jump over flat original ink must be caught even if the previous
    lighting already gave it 6-11 levels. Existing sharp edges remain intact.
    """
    bad = np.zeros_like(gray, bool)
    for axis in (0, 1):

        def step(a):
            b = np.swapaxes(a, 0, axis)
            return cv2.absdiff(b[1:], b[:-1])

        fault = (step(gray) < 5) & (step(before).max(2) < 12) & (step(after).max(2) >= 12)
        q = np.swapaxes(bad, 0, axis)
        q[:-1] |= fault
        q[1:] |= fault
    return bad


def _pigment(page, image, contour, stop):
    """Constrain by actual material witnesses at every proposed location."""
    s = hp.region(contour.rect)
    g = page.g[s]
    img = image[s]
    y = ml.luma(img)
    ref = _chroma(page.precise[s])
    ctx = _chroma(page.context[s])
    anchors = contour.anchor
    donor_y = ml.luma(page.precise[s])
    solid = anchors & (donor_y <= np.median(donor_y[anchors]))
    swatch = np.median((0.82 * ref[solid] + 0.18 * ctx[solid]), axis=0)
    if not 24 <= swatch[0] - swatch[2] <= 86:
        return None, 'palette'
    # Mix observed local hue with robust same-patch chroma. No neighbouring
    # character/costume and no RGB texture is used as a colour donor.
    target = 0.26 * ref + 0.06 * ctx + 0.68 * swatch
    # In a darker rendering the same chroma can be less conspicuous.
    # Limit the adjustment by the *measured* upper hand swatches, ignoring
    # the most saturated 5 percent. No colours are sampled outside the hand.
    observed = 0.82 * ref[anchors] + 0.18 * ctx[anchors]
    limit = float(np.quantile(observed[:, 0] - observed[:, 2], 0.95))
    headroom = np.sqrt((275.0 - y) / (275.0 - float(np.median(donor_y[anchors]))))
    boost = np.minimum(
        np.clip(headroom, 1.0, 1.4),
        np.maximum(1.0, limit / np.maximum(target[..., 0] - target[..., 2], 1.0)),
    )
    target *= boost[..., None]
    before = img.astype('f') - y[..., None]
    delta = target - before
    rb = hp.bias(img)
    gb = img[..., 1].astype('i2') - img[..., 2]
    allowed = (
        contour.eligible
        & (y >= 64)
        & (y <= 244)
        & (g >= 184)
        & (rb >= -10)
        & (rb <= 45)
        & (gb >= -16)
        & (np.ptp(img, axis=2) <= 46)
    )
    deficit = delta[..., 0] - delta[..., 2]
    gain = _ramp((deficit - 2.0) / 11.0) * _ramp((38.0 - rb) / 12.0)
    # Pale highlights offer little reliable hue and can otherwise darken
    # perceptually despite numerically unchanged luma.
    gain *= _ramp((242.0 - y) / 20.0) * _ramp((y - 60.0) / 50.0)
    # Taper along a gradual cutoff on plain paper. Natural black outlines
    # already separate surfaces and need only the antialiasing allowance.
    distance = cv2.distanceTransform(np.uint8(allowed | (g < 184)), cv2.DIST_L2, 5)
    edge = cv2.distanceTransform(np.uint8(allowed), cv2.DIST_L2, 5)
    gain *= _ramp(distance / 4.0) * (0.68 + 0.32 * _ramp(edge / 2.5))
    gain *= np.minimum(1.0, 24.0 / np.maximum(1.0, np.abs(delta).max(2)))
    gain *= 0.94
    gain[~allowed] = 0.0
    use = gain > 0.0
    if np.sum(use & contour.missing) < 0.7 * contour.missing.sum():
        return None, 'coverage'
    for attempt in range(5):
        hp.poll(stop)
        out = img.copy()
        surface_tint.transport(out, y, use, delta[use] * gain[use, None])
        # Projection near the top of the gamut can desaturate a highlight.
        # Keep its original RGB in that case, before validating transitions.
        stale = use & (hp.bias(out) <= rb)
        out[stale] = img[stale]
        if not np.array_equal(ml.luma(out), y):
            return None, 'exposure'
        fault = _new_seam(g, img, out)
        if not fault.any():
            break
        # A previously continuous patch may not acquire a sharp seam.
        falloff = cv2.distanceTransform(np.uint8(~fault), cv2.DIST_L2, 5)
        gain *= 0.56 + 0.44 * _ramp(falloff / 8.0)
    else:
        return None, 'seam'
    touched = np.any(img != out, axis=2)
    if (
        np.any(touched & ~allowed)
        or np.any(touched & ~contour.pixels)
        or np.any(hp.bias(out)[touched] < rb[touched])
    ):
        return None, 'constraint'
    core = contour.missing
    improvement = hp.bias(out)[core] - rb[core]
    if np.median(improvement) < 6 or np.mean(improvement >= 4) < 0.57:
        return None, 'limited'
    return out, 'hypothesis'


def compose(page, image, frozen, contours, log, stop):
    """Make all proposals against the same image. Never let one serve as evidence."""
    count = np.zeros_like(frozen, np.uint8)
    for _, contour in contours:
        count[hp.region(contour.rect)] += contour.pixels
    result = image
    for request, contour in contours:
        hp.poll(stop)
        row = log[request.number]
        s = hp.region(contour.rect)
        if np.any((count[s] > 1) & contour.pixels):
            row['reason'] = 'overlap'
            continue
        if (
            not request.signal
            or contour.evidence['fraction'] < 0.17
            or int(contour.missing.sum()) < max(45, 0.11 * contour.eligible.sum())
        ):
            row['reason'] = 'already-warm'
            continue
        proposal, reason = _pigment(page, image, contour, stop)
        row['reason'] = reason
        if proposal is None:
            continue
        touched = np.any(proposal != image[s], axis=2)
        if np.any(touched & frozen[s]):
            raise ValueError('Изменена защищённая область')
        if result is image:
            result = image.copy()
        result[s][touched] = proposal[touched]
        row.update(
            changed=int(touched.sum()),
            before=int(np.median(hp.bias(image[s])[contour.missing])),
            after=int(np.median(hp.bias(proposal)[contour.missing])),
        )
    hp.poll(stop)
    if result is not image:
        if (
            not np.array_equal(result[frozen], image[frozen])
            or not np.array_equal(ml.luma(result), ml.luma(image))
            or np.any(press_pigment._seams(page.g, image, result))
        ):
            raise ValueError('Нарушена защита рисунка или освещения')
    return result


def apply(page, image, sealed, *, rtmw=None, reserve=None, stop=lambda: False):
    """On-demand, CPU-only. Caller keeps its ordinary full-page validations.

    sealed is the union of previously protected and semantically edited sites.
    reserve(stage_name, requested_bytes) must explicitly allow the pose session.
    """
    header = dict(version=VERSION, changed=0)
    try:
        hp.poll(stop)
        frozen = freeze(page, image, sealed)
        requests, log = hp.proposals(page, image, frozen, stop)
        boxes = hp.windows(requests)
        header.update(windows=len(boxes), proposals=log)
        if not boxes:
            return image, dict(header, status='no-evidence')
        if len(boxes) > hp.MAX_WINDOWS:
            return image, dict(header, status='budget')
        if rtmw is None:
            return image, dict(header, status='unavailable')
        if reserve is None or reserve('rtmw', 768 * 1024**2) is not True:
            return image, dict(header, status='insufficient-memory')
        observations = hp.infer(rtmw, page.g, boxes, stop)
        header['model'] = dict(sha256=hp.DIGEST, provider='CPUExecutionProvider')
        contours = localize(page, image, frozen, requests, observations, log, stop)
        result = compose(page, image, frozen, contours, log, stop)
        hp.poll(stop)
        changed = 0 if result is image else int(np.sum(np.any(result != image, axis=2)))
        return result, dict(
            header,
            status='hypothesis' if changed else 'abstained',
            localized=len(contours),
            changed=changed,
        )
    except InterruptedError:
        raise
    except Exception as exc:
        # Even a late failure rolls back every staged patch and its metadata.
        return image, dict(version=VERSION, changed=0, status='error', reason=type(exc).__name__)
