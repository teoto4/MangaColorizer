"""A stress check for disconnected low-contrast grid boundaries.

This uses only synthetic arrays and the local fixture from test_press_shadow.py.
"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_press_shadow as scenes


def tile_scene(kind):
    c = scenes.scene(colors=((166, 185, 207), (245, 171, 135), (234, 171, 133)))
    h, w = c.p.g.shape
    rows, cols = np.ogrid[:h, :w]
    y, x = rows - h//2, cols - w//2
    patch = (np.abs(x) < 22) & (np.abs(y) < 16)
    core = (np.abs(x) < 4) & (np.abs(y) < 4)
    p = c.p
    p.mat[patch] = p.prior[patch] = p.owners[patch] = p.strength[patch] = 0
    c.margin[patch] = -.07
    if kind in ('grid', 'rotated', 'locked'):
        # The four equal central neighbours break a full seam crossing.
        # All grey steps are smaller than the normal scan-outline threshold.
        horizontal, vertical = (y, x) if kind == 'rotated' else (x, y)
        for u, v, value in ((-11, -7, 203), (11, 7, 207), (8, -8, 205), (-9, 6, 202)):
            block = (np.abs(horizontal-u) <= 4) & (np.abs(vertical-v) <= 4) & patch
            p.g[block] = value
        if kind == 'locked':
            c.locked[patch] = True
    c.p.candidate[:] = c.p.unaltered[:] = c.image
    return c, patch, core


class WeakGrid(unittest.TestCase):
    def test_weak_grid_does_not_need_to_have_a_complete_crossing(self):
        checks = scenes.Shadow()
        for kind in ('grid', 'rotated', 'locked'):
            with self.subTest(kind=kind):
                c, patch, _ = tile_scene(kind)
                checks.protected(c, patch)

    def test_flat_colour_remains_eligible(self):
        c, _, core = tile_scene('flat')
        out, diff = scenes.Shadow().apply(c)
        self.assertTrue(diff[core].any())
        self.assertGreater(np.median(scenes.bias(out)[core]), 0)


if __name__ == '__main__':
    unittest.main()
