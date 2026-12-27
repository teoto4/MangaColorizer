"""Localize visible differences between two verified, successive PNG passes."""

from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageChops


def _areas(first, second, n):
    """Report only adjacent transitions with exactly the recorded pixel count."""
    if type(n) is not int or n <= 0:
        return []
    with Image.open(BytesIO(first)) as a, Image.open(BytesIO(second)) as b:
        if (a.format!='PNG' or b.format!='PNG' or a.size!=b.size
                or a.width*a.height>16_000_000 or a.mode!='RGB' or b.mode!='RGB'):
            return []
        r,g,blue = ImageChops.difference(a,b).split()
        mask = np.asarray(ImageChops.lighter(ImageChops.lighter(r,g),blue))>0
    if np.count_nonzero(mask)!=n:
        return []
    # Combine the small fragments of one detail around line art and screentones.
    radius = max(3,min(14,round(min(mask.shape)*.006)))
    full = cv2.dilate(mask.astype(np.uint8),np.ones((2*radius+1,)*2,np.uint8))
    _,labels,boxes,_ = cv2.connectedComponentsWithStats(full,connectivity=8)
    counts = np.bincount(labels[mask],minlength=len(boxes))
    boxes = sorted(zip(counts[1:],boxes[1:]),key=lambda v:-int(v[0]))
    out = []
    for count,(x,y,w,h,_) in boxes[:6]:
        if count<min(n,12):
            continue
        x,y,w,h = map(int,(x,y,w,h))
        # Include the context around the eye, hand or shadow.
        pad = max(48,round(.48*max(w,h)))
        rect = [max(0,x-pad),max(0,y-pad),min(mask.shape[1],x+w+pad),min(mask.shape[0],y+h+pad)]
        out.append(dict(rect=rect,center=[x+w//2,y+h//2],pixels=int(count)))
    return out


def describe(read, variants, counts):
    """A missing or stale image invalidates only its two adjacent comparisons."""
    keys = [k for k in ('prior','beforehands','beforeconsensus','beforeseams','beforeeyes','beforepress','beforebook')
            if k in counts and counts[k]]+['result']
    rows = []
    for start,end in zip(keys,keys[1:]):
        # Page-wide light changes obscure local edits if merged with the preceding step.
        if start=='beforepress' or start not in variants or end not in variants:
            continue
        try:
            a = read(variants[start])[0]
            b = read(variants[end])[0]
            regions = _areas(a,b,counts[start])
        except (ValueError,OSError,Image.DecompressionBombError,cv2.error):
            continue
        if regions:
            rows.append(dict(start=start,end=end,areas=regions))
    return rows
