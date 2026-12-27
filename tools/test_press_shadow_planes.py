"""Synthetic CPU controls. Place beside test_press_shadow.py or put it on sys.path."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_press_shadow as scenes

shadow = scenes.shadow
# All three readings have the same luminance as the synthetic scan (206).
COLORS = ((190, 209, 231), (243, 200, 137), (243, 198, 150))
PLANES = (np.s_[52:74, 74:94], np.s_[52:74, 98:118])
GRID = np.s_[46:78, 72:116]
ISLAND = np.s_[53:59, 86:92]


def shade(c, zone, gray):
    p = c.p
    shift = np.asarray(gray, dtype='i2') - p.g[zone].astype('i2')
    for layer in (c.image, p.candidate, p.unaltered, p.precise, p.context):
        layer[zone] = layer[zone].astype('i2') + shift[..., None]
    p.g[zone] = gray


def planes():
    c = scenes.scene(colors=COLORS)
    for x, zone in zip((74, 98), PLANES):
        shade(c, np.s_[51:75, x-1:x+21], 145)
        shade(c, zone, 206)
        c.margin[zone] = .01
    return c


def checks(pitch):
    y, x = np.ogrid[:32, :44]
    return 204 + 3 * (((x+4)//pitch + (y+2)//pitch) % 2)


def island():
    c = scenes.scene(colors=COLORS)
    rim = np.s_[50:62, 83:95]
    c.p.mat[ISLAND], c.p.prior[ISLAND] = 10, 0
    c.p.owners[rim] = c.p.strength[rim] = 0
    c.margin[ISLAND] = np.linspace(-.08, -.02, 6)
    return c


def neighbours(kind, boundary):
    """Mutate only the left-hand figure between two calls to tone."""
    metal = kind in ('metal', 'taper')
    c = planes() if metal else scenes.scene(colors=COLORS)
    b = 119 if metal else 116
    right = np.s_[16:112, b:176]
    if boundary == 'panel':
        scenes.panel(c.p, [b, 0, 192, 128], adjacent=True)
    elif boundary == 'strip':
        scenes.actor(c.p, np.s_[16:112, b:b+1], x=b, y=22)
        right = np.s_[16:112, b+1:176]
    else:
        scenes.actor(c.p, right, x=b+8, y=22)
    if metal:
        patch = np.s_[52:74, b:b+8]
        if kind == 'metal':
            c.margin[patch] = .03
    elif kind == 'false_grid':
        patch = np.s_[46:78, b:142]
        c.margin[46:78, 72:142] = -.05
    else:
        patch = np.s_[46:78, b:160]
        c.margin[patch] = -.05
        shade(c, patch, checks(7))
    yield c, right, patch
    if metal:
        c.p.unaltered[PLANES[0]] = 206
    elif kind == 'false_grid':
        shade(c, GRID, checks(7))
    else:
        c.margin[32:96, 56:b] = -.05
    yield c, right, patch


class ShadowPlanes(unittest.TestCase):
    def apply(self, c):
        out, report = shadow.tone(c.p, c.image, c.margin, c.locked)
        np.testing.assert_array_equal(scenes.luma(out), c.p.g)
        self.assertGreater(np.median(scenes.bias(out[scenes.CONTROL])), 0)
        return out, report

    def check_patch(self, c, zone, protect):
        out, report = self.apply(c)
        if protect:
            np.testing.assert_array_equal(out[zone], c.image[zone])
        else:
            self.assertGreater(np.median(scenes.bias(out[zone])), 0)
        return report

    def test_outlined_cold_planes_need_two_unsupported_neighbours(self):
        for kind in ('metal', 'skin', 'neutral_source', 'other_actor', 'other_panel'):
            with self.subTest(kind=kind):
                c = planes()
                if kind == 'skin':
                    c.margin[PLANES[0]] = .42
                elif kind == 'neutral_source':
                    c.p.unaltered[PLANES[0]] = 206
                elif kind == 'other_actor':
                    scenes.actor(c.p, np.s_[16:112, 96:176], x=123, y=23)
                elif kind == 'other_panel':
                    scenes.panel(c.p, [96, 0, 192, 128], adjacent=True)
                metal = kind == 'metal'
                pair = np.zeros_like(c.locked)
                for zone in PLANES:
                    pair[zone] = True
                report = self.check_patch(c, pair, metal)
                self.assertEqual(len(report.get('facets', [])), 2 if metal else 0)
                if metal:
                    self.assertGreaterEqual(report['withheld'], int(pair.sum()))

    def test_repeated_weak_steps_need_a_conflicting_skin_vote(self):
        for pitch, margin in ((7, -.05), (11, -.05), (7, .42), (0, -.05)):
            with self.subTest(pitch=pitch, margin=margin):
                c = scenes.scene(colors=COLORS)
                y, x = np.ogrid[:32, :44]
                single_cross = 204 + 3 * ((x > 22) ^ (y > 15))
                shade(c, GRID, checks(pitch) if pitch else single_cross)
                c.margin[GRID] = margin
                score = shadow._periods(c.p.g[GRID], np.ones_like(c.locked[GRID]))
                self.assertEqual(score, (1.0, pitch) if pitch else (0, 0))
                self.check_patch(c, GRID, pitch > 0 and margin < 0)

    def test_neighbour_cannot_create_or_remove_a_veto(self):
        for kind in ('metal', 'taper', 'false_grid', 'missed_grid'):
            for boundary in ('actor', 'panel', 'strip'):
                with self.subTest(kind=kind, boundary=boundary):
                    sides = []
                    for c, right, patch in neighbours(kind, boundary):
                        out, _ = self.apply(c)
                        sides.append(out[right].copy())
                        changed = np.any(out[patch] != c.image[patch])
                        self.assertEqual(changed, kind != 'missed_grid')
                    np.testing.assert_array_equal(*sides)

    def test_other_actor_cannot_open_an_outlined_plane(self):
        c = planes()
        shade(c, np.s_[60:67, 118:119], 206)
        right = np.s_[16:112, 118:176]
        scenes.actor(c.p, right, x=131, y=22)
        before, _ = self.apply(c)
        c.p.unaltered[right] = c.p.g[right][..., None]
        after, _ = self.apply(c)
        np.testing.assert_array_equal(before[:, :118], after[:, :118])
        for zone in PLANES:
            np.testing.assert_array_equal(before[zone], c.image[zone])

    def test_a_single_objection_blocks_the_entire_weak_island(self):
        for kind in ('shadow', 'near_actor', 'claim', 'strong_vote', 'outline', 'cold_source'):
            with self.subTest(kind=kind):
                c = island()
                if kind == 'near_actor':
                    scenes.actor(c.p, np.s_[55:56, 84:85], x=84, y=55)
                elif kind == 'claim':
                    c.p.claims[56, 87] = 1
                elif kind == 'strong_vote':
                    c.margin[56, 87] = -.16
                elif kind == 'outline':
                    shade(c, ISLAND, 150)
                elif kind == 'cold_source':
                    c.p.context[ISLAND] = COLORS[0]
                report = self.check_patch(c, ISLAND, kind != 'shadow')
                accepted = sum(row.get('weak_islands', 0) for row in report['groups'])
                self.assertEqual(accepted, 36 if kind == 'shadow' else 0)


if __name__ == '__main__':
    unittest.main()
