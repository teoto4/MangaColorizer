"""Recover a reviewed misprinted word for a reading copy, without modifying a source or RAW."""
import hashlib
import io

import numpy as np
from PIL import Image, ImageOps


def _paper(crop):
    """Reject colored or clipped letters. A human must still identify the word."""
    ring = min(crop[:2].min(), crop[-2:].min(), crop[:, :2].min(), crop[:, -2:].min())
    ink = crop.mean(axis=2) < 120
    if ring < 235 or np.ptp(crop, axis=2).max() > 15 or not .03 < ink.mean() < .47:
        raise ValueError('Expected dark type on neutral paper with a clear margin')
    return np.argwhere(ink).mean(axis=0)


def recover(source, raw, *, source_hash, raw_hash, box):
    """Return (PNG bytes, receipt) for one confirmed same-position word in image coordinates.

    Input files are bytes, hashes are the SHA-256 values recorded at review, and
    box is (left, top, right, bottom) with exclusive right and bottom. No I/O.
    """
    digest = lambda data: hashlib.sha256(data).hexdigest()
    if digest(source) != source_hash or digest(raw) != raw_hash:
        raise ValueError('Reviewed files do not match')
    if not isinstance(box, (list, tuple)) or len(box) != 4 or any(type(i) is not int for i in box):
        raise ValueError('Expected four integer coordinates')
    x, y, a, b = box
    with Image.open(io.BytesIO(source)) as src, Image.open(io.BytesIO(raw)) as page:
        if page.format != 'PNG' or page.mode != 'RGB' or page.getexif().get(274, 1) != 1:
            raise ValueError('Expected native RGB PNG')
        original = ImageOps.exif_transpose(src)
        if original.size != page.size or 'A' in original.getbands() or 'transparency' in original.info:
            raise ValueError('Expected aligned opaque pages')
        w, h = page.size
        if not (0 <= x < a <= w and 0 <= y < b <= h and 8 <= a-x <= 240 and 8 <= b-y <= 90):
            raise ValueError('Invalid word box')
        if (b-y)*(a-x)*1000 > w*h:
            raise ValueError('Box exceeds 0.1% of page')
        patch = original.crop(box).convert('RGB')
        start = np.asarray(page)
        word = np.asarray(patch)
        if np.max(np.abs(_paper(word) - _paper(start[y:b, x:a]))) > 2:
            raise ValueError('Text shifted')
        if np.array_equal(start[y:b, x:a], word):
            raise ValueError('Already identical')
        target = page.copy()
        target.paste(patch, (x, y))
        stream = io.BytesIO()
        target.save(stream, format='PNG')
    data = stream.getvalue()
    with Image.open(io.BytesIO(data)) as check:
        result = np.asarray(check)
    changed = np.any(start != result, axis=2)
    inside = int(changed[y:b, x:a].sum())
    if not np.array_equal(result[y:b, x:a], word) or int(changed.sum()) != inside:
        raise ValueError('Reading copy failed verification')
    return data, dict(version='reviewed-word/1', source=source_hash, raw=raw_hash,
                      page=digest(data), box=list(box), changed=inside, outside=0)
