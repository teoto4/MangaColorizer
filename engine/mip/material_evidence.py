"""Recognize materials even in dark, protected parts of a drawing.

Recognition is a hypothesis. This module cannot authorize editing a pixel.
"""
import cv2
import numpy as np

from .context_color import SKIN, HAIR, CLOTH


def matte_classes(rgb):
    """Decode only saturated, unambiguous colour channels in the registered mask."""
    red, green, blue = rgb.astype('int16').transpose(2, 0, 1)
    labels = np.zeros(green.shape, 'uint8')
    labels[(green > np.maximum(red, blue) + 48) & (green > 104)] = SKIN
    labels[(np.minimum(red, blue) > green + 48) & (red > 106) & (blue > 90)] = HAIR
    labels[(blue > np.maximum(red, green) + 48) & (blue > 112)] = CLOTH
    return labels


def recognize(gray, labels, matte, exclude):
    """Retain confident labels. Extend *recognition* through coherent flat regions.

    Gradient registration is poorly conditioned inside solid ink. Use consensus
    at the boundary of the same connected matte component instead, with a second
    source constraint for dark interiors. Never fill through text or a conflict.
    """
    if not (gray.shape == labels.shape == exclude.shape == matte[1].shape == matte[0].shape[:2]):
        raise ValueError('Material evidence must be in source coordinates')
    rgb, confidence = matte
    out = labels.copy()
    classes = matte_classes(rgb)
    radius = max(2, round(min(gray.shape) / 300))
    size = 2 * radius + 1
    window = lambda a: cv2.boxFilter(a.astype('float32'), -1, (size, size))
    ink = window(gray < 90)
    for code in (HAIR, CLOTH, SKIN):
        mask = (classes == code) & ~exclude & ((labels == 0) | (labels == code))
        n, ids, areas, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'), 8)
        supported = mask & ((confidence > .5) | (labels == code))
        votes = np.bincount(ids[supported], minlength=n)
        area = areas[:, cv2.CC_STAT_AREA]
        keep = (area > size**2) & (votes >= np.maximum(12, .016 * area))
        keep[0] = False
        core = mask & keep[ids] & (window(mask) > .67) & (labels == 0)
        if code == SKIN:
            core &= (confidence > .55) & (window(labels == code) > .08)
        else:
            core &= (ink > .23) | (confidence > .48) | (window(labels == code) > .14)
        out[core] = code
    out[exclude] = 0
    return out
