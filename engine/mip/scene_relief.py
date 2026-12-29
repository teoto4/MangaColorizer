"""Laboratory preview. Carry only a low-frequency field from a second saved colour layer."""
import cv2
import numpy as np

from .scene_exposure import check


def _ramp(v, a, b):
    return np.clip((v-a)/(b-a), 0, 1)


def preview(gray, labels, first, second, lock):
    """Both images must be on the source grid. Never load a model or edit any input.

    Thresholds were developed on a single case. The mask and the candidate are not
    part of the production pipeline. The caller must provide a hard exclusion mask.
    """
    if (labels.shape != gray.shape or second.shape != first.shape or second.dtype != np.uint8
            or lock.dtype != np.bool_ or lock.shape != gray.shape):
        raise ValueError("Разные размеры или тип слоёв")
    out = first.copy()
    report, seeds = check(gray, first, np.where(lock, 0, labels).astype(labels.dtype), marked=True)
    if not ((report['white'] or 0.) > .65 and (report['flat_share'] or 0.) > .2):
        return out
    # A distant donor contour cannot supply structure. Only broad, similar tones
    # inside the same source mask support the smoothed colour and light field.
    distance = cv2.distanceTransform(1-seeds, cv2.DIST_L2, 5)
    src, donor = [cv2.cvtColor(a.astype("f")/255, cv2.COLOR_RGB2LAB) for a in (first, second)]
    gap = np.linalg.norm(src[:, :, 1:]-donor[:, :, 1:], axis=-1)
    radius = min(18., max(9., max(gray.shape)/132.))

    def blur(v):
        return cv2.GaussianBlur(v, (0, 0), radius)

    evidence = seeds*_ramp(donor[:, :, 0], 35, 54)*(1-_ramp(gap, 25, 42))
    den = blur(evidence)
    field = blur(donor*evidence[:, :, None])/np.maximum(den, .02)[:, :, None]
    amount = ((1-_ramp(distance, 2, radius*1.6))*_ramp(den, .025, .27)
              *_ramp(src[:, :, 0], 22, 80)*_ramp(gray.astype('f'), 37, 140))
    amount[lock | (labels > 1)] = 0
    base = src[:, :, 0]
    changed = src.copy()
    changed[:, :, 0] = base+amount*.87*np.clip(field[:, :, 0]-base, -35, 7)
    changed[:, :, 1:] += np.clip(field[:, :, 1:]-src[:, :, 1:], -10, 10)*(.65*amount)[:, :, None]
    ok = (amount > .01) & (gray >= 40)
    out[ok] = np.rint(cv2.cvtColor(changed, cv2.COLOR_LAB2RGB)[ok]*255).clip(0, 255).astype('uint8')
    return out
