"""Report highlight compression on likely skin. No publishing or recolouring."""
import cv2
import numpy as np


VERSION = "tone-probe/1"


def check(gray, rgb, labels, *, min_pixels=2500, marked=False):
    """For comparing candidates on a *shared* mask. A highlight is not an error by itself."""
    if (gray.ndim != 2 or labels.shape != gray.shape or rgb.shape != (*gray.shape, 3)
            or any(t.dtype != np.uint8 for t in (gray, rgb, labels)) or min_pixels < 1):
        raise ValueError("Разные размеры или формат проверки цвета")
    valid = np.uint8((labels == 1) & (gray > 150))
    seeds = np.zeros_like(gray) if marked else None
    total = int(valid.sum())
    rows = []
    flat = 0
    n, ids, stats, _ = cv2.connectedComponentsWithStats(valid)
    for i in range(1, n):
        x, y, w, h, size = map(int, stats[i])
        if size < min_pixels:
            continue
        rect = np.s_[y:y+h, x:x+w]
        selected = ids[rect] == i
        px = rgb[rect][selected]
        lab = cv2.cvtColor((px.astype('f')/255).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB)[:, 0]
        lo, hi = np.percentile(lab[:, 0], [10, 90])
        exposure = float((px[:, 0] >= 252).mean())
        compressed = exposure > .70 and hi-lo < 9
        if compressed:
            flat += size
            if marked:
                seeds[rect][selected] = 1
        rows.append(dict(box=[x, y, x+w, y+h], pixels=size,
                         high_red=round(exposure, 4), span=round(float(hi-lo), 2),
                         lab=[round(float(t), 2) for t in np.median(lab, axis=0)],
                         flat=bool(compressed)))
    white = int(np.count_nonzero(valid & (gray > 245)))
    report = dict(version=VERSION, pixels=total, components=rows,
                white=round(white/total, 4) if total else None,
                flat_share=round(flat/total, 4) if rows else None)

    return (report, seeds) if marked else report
