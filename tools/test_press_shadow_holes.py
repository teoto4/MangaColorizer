"""Independent synthetic checks for enclosed, initially unlabelled shadows.

Place next to test_press_shadow.py. This file reads no page data.
"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_press_shadow as scenes


def circle(kind='gap', seed=282710):
    rng = np.random.default_rng(seed)
    c = scenes.scene(
        night=bool(seed % 2),
        colors=((167, 185, 208), (245, 171, 135), (238, 175, 148)),
    )
    p = c.p
    h, w = p.g.shape
    x, y = int(rng.integers(73, 116)), int(rng.integers(50, 74))
    rx, ry = int(rng.integers(16, 26)), int(rng.integers(11, 17))
    if seed % 3 == 0:
        rx, ry = ry, rx
    rows, cols = np.ogrid[:h, :w]
    radius = (cols - x)**2 / rx**2 + (rows - y)**2 / ry**2
    patch, core = radius <= 1, radius <= .1
    if kind == 'open':
        patch |= (rows == y) & (cols >= x)
    if kind == 'diagonal':
        patch |= (rows - y == cols - x) & (cols >= x)
    p.mat[patch] = p.prior[patch] = p.owners[patch] = p.strength[patch] = 0
    c.margin[patch] = np.float32(rng.uniform(-.135, -.015))
    if kind == 'neutral':
        c.image[patch] = 195
    if kind == 'purple':
        p.precise[patch] = (241, 145, 182)
    if kind == 'weak':
        p.context[patch] = (211, 197, 182)
    if kind == 'negative':
        c.margin[patch] = -.25
    if kind == 'owner':
        scenes.actor(p, patch, x=x, y=y)
    if kind == 'prior_cloth':
        p.prior[patch] = 10
    if kind == 'mat_cloth':
        p.mat[patch] = 10
    if kind == 'claim':
        p.claims[patch] = 2
    if kind == 'caption':
        p.layout['texts'].append(dict(rect=[x-rx, y-ry, x+rx+1, y+ry+1]))
    if kind == 'ring':
        c.margin[patch & ~core] = -.35
    if kind == 'wall':
        c.locked[patch & ~core] = True
    if kind == 'outlined':
        p.g[patch] = 163
    if kind.startswith('tiles'):
        pitch = int(kind.split('-')[-1])
        grid = ((cols - x + pitch//2)//pitch + (rows - y + pitch//2)//pitch) % 2
        v = (156 + grid * 39).astype('uint8')
        p.g[patch] = v[patch]
        c.image[patch] = (v[patch, None].astype('i2') + np.array([-18, 0, 23])).astype('uint8')
        if 'sealed' in kind:
            c.locked[patch] = True
    p.candidate[:] = p.unaltered[:] = c.image
    return c, patch, core


class EnclosedShadow(unittest.TestCase):
    def setUp(self):
        self.checks = scenes.Shadow()

    def test_correct_interior_while_preserving_the_flat_transition(self):
        for seed in range(282710, 282722):
            with self.subTest(seed=seed):
                c, patch, core = circle('gap', seed)
                image, changed = self.checks.apply(c)
                self.assertTrue(changed[scenes.CONTROL].any())
                self.assertGreater(np.median(scenes.bias(image)[core]), 0)
                for axis in (0, 1):
                    inside = np.diff(patch.astype('i2'), axis=axis) == 0
                    inside &= np.take(patch, np.arange(patch.shape[axis]-1), axis=axis)
                    jump = np.abs(np.diff(image.astype('i2'), axis=axis))
                    self.assertLessEqual(int(jump[inside].max()), 8)

    def test_no_extension_into_open_or_contradictory_interiors(self):
        for kind in ('open', 'diagonal', 'neutral', 'negative', 'purple', 'weak', 'wall', 'ring'):
            with self.subTest(kind=kind):
                c, _, core = circle(kind)
                self.checks.protected(c, core)

    def test_both_material_fields_ownership_and_print_have_priority(self):
        for kind in ('prior_cloth', 'mat_cloth', 'owner', 'claim', 'caption'):
            with self.subTest(kind=kind):
                c, patch, _ = circle(kind)
                self.checks.protected(c, patch)

    def test_sealed_and_unmarked_flat_tiles_and_outlines_are_held(self):
        for kind in ('tiles-sealed-8', 'tiles-6', 'tiles-8', 'tiles-12', 'tiles-16', 'outlined'):
            with self.subTest(kind=kind):
                c, patch, _ = circle(kind)
                self.checks.protected(c, patch)


if __name__ == '__main__':
    unittest.main()
