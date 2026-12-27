"""A shadow cannot use evidence across another material or an isolated strip."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_press_shadow as base


def observe():
    checks = base.Shadow()
    result = {}

    c = base.scene()
    outer = np.s_[40:88, 72:120]
    c.p.mat[outer] = c.p.prior[outer] = c.p.owners[outer] = c.p.strength[outer] = 0
    c.margin[outer], c.margin[base.PATCH] = -0.36, 0.4
    out, changed = checks.apply(c)
    ring = np.zeros_like(changed)
    ring[outer], ring[base.PATCH] = True, False
    checks.assertTrue(changed[base.CONTROL].any())
    checks.assertFalse(changed[ring].any())
    result['island'] = dict(
        changed=int(changed[base.PATCH].sum()),
        peak=int(np.abs(out[base.PATCH].astype('i2') - c.image[base.PATCH]).max()),
    )

    layers = []
    for color in ((204, 204, 204), (250, 190, 154)):
        c = base.scene()
        zone = np.s_[:, 136:]
        c.p.mat[zone] = c.p.prior[zone] = c.p.owners[zone] = c.p.strength[zone] = 0
        c.margin[zone] = -0.39
        c.p.precise[zone] = c.p.context[zone] = color
        layers.append(checks.protected(c, zone)[:, :136])
    diff = np.abs(layers[0].astype('i2') - layers[1])
    result['background'] = dict(changed=int(np.any(diff, axis=2).sum()), peak=int(diff.max()))

    # A mildly warm patch and a detached, small cool patch are both ineligible
    # in isolation. Changing the divider must not pool their votes.
    right, wall = np.s_[16:112, 152:176], np.s_[16:112, 150:152]
    for divider in ('foreign', 'unknown', 'dark'):
        values = {}
        for mode in ('left', 'right', 'together'):
            c = base.scene()
            p = c.p
            c.image[base.BODY], c.image[right] = (207, 195, 191), base.COOL
            p.owners[right] = p.strength[right] = 0
            if divider == 'foreign':
                base.actor(p, wall, x=148)
            elif divider == 'unknown':
                p.mat[wall] = p.prior[wall] = p.owners[wall] = p.strength[wall] = 0
                c.margin[wall] = -0.38
            else:
                # This line is dark in all inputs, without an explicit lock.
                p.g[wall] = c.image[wall] = p.precise[wall] = p.context[wall] = 68
            if mode == 'left':
                c.locked[:, 150:] = True
            if mode == 'right':
                c.locked[:, :152] = True
            _, changed = checks.apply(c)
            values[mode] = int(changed.sum())
        checks.assertEqual((values['left'], values['right']), (0, 0))
        checks.assertFalse(changed[wall].any())
        values.update(small_side=int(changed[right].sum()))
        result[divider] = values
    return result


class ShadowLimits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = observe()

    def test_fill_requires_a_path_to_the_original_skin_core(self):
        self.assertEqual(self.data['island']['changed'], 0)

    def test_unmarked_background_cannot_supply_a_skin_temperature(self):
        self.assertEqual(self.data['background']['changed'], 0)

    def test_foreign_strip_separates_votes(self):
        self.assertEqual(self.data['foreign']['together'], 0)

    def test_unmarked_strip_with_negative_field_separates_votes(self):
        self.assertEqual(self.data['unknown']['together'], 0)

    def test_unlocked_dark_rule_separates_votes(self):
        self.assertEqual(self.data['dark']['together'], 0)


if __name__ == '__main__':
    unittest.main()
