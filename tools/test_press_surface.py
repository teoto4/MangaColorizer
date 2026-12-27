# ruff: noqa: E402
"""Exposure and closed contours on synthetic arrays. No models or page files."""

from pathlib import Path
import sys
import unittest
from dataclasses import replace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
sys.path.insert(0, str(ROOT / 'tools'))
from test_press_pigment import sheet, changed
from mip import press_surface as sur, press_pigment as pg, moss_light as ml


def bag():
    p, im, lock = sheet((176, 244))
    p = replace(p, unaltered=p.candidate.copy())
    p.prior[:] = p.mat[:] = 0
    p.layout.update(
        panels=[dict(id='scene', rect=[0, 0, 85, 176])],
        bodies=[dict(id='b', score=0.91, overlay=True, faces=['a'], rect=[99, 15, 212, 162])],
    )
    p.portraits.append(dict(id='a', body='b', overlay=True))
    cv2.ellipse(p.g, (157, 87), (35, 40), 0, 0, 360, 35, 3)
    p.owners[51:55, 153:163] = 1
    p.strength[51:55, 153:163] = 210
    return p, im, lock


def closed(p, lock):
    support = (np.indices(p.g.shape)[1] < 85).astype('i2')
    return sur._held_outline(p, pg._overlay(p), support, lock, lambda: False)


class SurfaceTest(unittest.TestCase):
    def test_constant_exposure_ignores_roundoff(self):
        for axis in (0, 1):
            p, im, _ = sheet()
            other = p.candidate
            idx = np.indices(p.g.shape)[axis]
            other[:, :, 0] += np.uint8(idx % 2)
            im[:, :, 0] -= np.uint8(idx % 2)
            other[:, :, 2] += np.uint8((idx // 3) % 2)
            d = cv2.absdiff(other, im).max(2).astype('f')
            weight = np.full(p.g.shape, 0.83, 'f')
            cap = sur._ratio(p.g, im, other, weight, d, lambda: False)
            np.testing.assert_array_equal(cap, weight)

    def test_flat_field_limited_against_steps_and_reservations(self):
        for angle in range(4):
            p, im, _ = sheet()
            src = p.candidate
            src[:, 72:] = (210, 157, 120)
            d = cv2.absdiff(src, im).max(2).astype('f')
            weight = np.full(p.g.shape, 0.77, 'f')
            weight[25:-19, 36] = 0
            g, a, b, w, m = (
                np.ascontiguousarray(np.rot90(t, angle)) for t in (p.g, im, src, weight, d)
            )
            f = sur._ratio(g, a, b, w, m, lambda: False)
            out = np.uint8(np.rint(a + (b.astype('f') - a) * f[..., None]))
            self.assertTrue(np.all((f >= 0) & (f <= w)))
            self.assertGreater(float(f.mean()), 0.30)
            self.assertFalse(pg._seams(g, a, out).any())
            np.testing.assert_array_equal(a[w == 0], out[w == 0])

    def test_closed_contour_is_only_permission(self):
        p, im, held = bag()
        ok, rows = closed(p, held)
        self.assertEqual(len(rows), 1)
        self.assertTrue(ok[87, 157])
        self.assertFalse(ok[51, 158])
        self.assertFalse(ok[87, 202])
        self.assertFalse(ok[87, 78])
        self.assertFalse(np.any(ok & (p.g < 143)))
        got, r = pg.restore(p, im, held, surface=sur)
        old, _ = pg.restore(p, im, held)
        self.assertTrue(changed(got, im)[87, 157])
        self.assertFalse(changed(old, im)[87, 157])
        self.assertEqual(r['outlines'], rows)
        self.assertFalse(np.any(changed(got, old)[:, 205:]))
        self.assertFalse(np.any(p.mat | p.prior))

    def test_no_access_through_a_gap_or_a_caption(self):
        for mode in (
            'gap',
            'caption',
            'other',
            'claim',
            'hue',
            'neutral',
            'weak',
            'unlinked',
            'no_moss',
            'invalid',
            'prior',
            'ambiguous',
            'ownership',
            'class',
            'reserve',
        ):
            with self.subTest(mode=mode):
                p, im, held = bag()
                if mode == 'gap':
                    p.g[83:92, 184:200] = 220
                elif mode == 'caption':
                    held[87, 159] = True
                elif mode == 'other':
                    p.owners[80, 155] = 2
                elif mode == 'claim':
                    p.claims[80, 155] = 3
                elif mode == 'hue':
                    p.unaltered[:] = (146, 190, 255)
                elif mode == 'neutral':
                    p.unaltered[:] = 215
                elif mode == 'weak':
                    p.layout['bodies'][0]['score'] = 0.65
                elif mode == 'unlinked':
                    p.layout['bodies'][0]['faces'] = []
                elif mode == 'no_moss':
                    p = replace(p, unaltered=None)
                elif mode == 'invalid':
                    p = replace(p, unaltered=p.unaltered[3:])
                elif mode == 'prior':
                    p.prior[60:100] = 1
                elif mode == 'ambiguous':
                    p.portraits.append(dict(id='a', body='b', overlay=True))
                elif mode == 'ownership':
                    p.strength[:] = 42
                elif mode == 'class':
                    p.mat[72:114] = 10
                else:
                    p.lock[90, 151] = True
                ok, rows = closed(p, held | p.lock)
                self.assertFalse(ok.any())
                self.assertFalse(rows)
                out, _ = pg.restore(p, im, held, surface=sur)
                np.testing.assert_array_equal(out[87, 157], im[87, 157])

    def test_keep_neutral_field_separate_from_identical_white_cloth(self):
        p, im, held = sheet(gray=251, source=(224, 232, 241), print_rgb=(248, 250, 253))
        p.prior[:, :72] = p.mat[:, :72] = 0
        out, report = pg.restore(p, im, held, surface=sur)
        self.assertGreater(report['near_white'], 2000)
        self.assertGreater(float(ml.luma(out)[45, 30]), float(ml.luma(out)[45, 110]) + 1)
        self.assertFalse(pg._seams(p.g, im, out).any())

    def test_folds_need_two_votes(self):
        p, im, held = sheet(gray=252, source=(178, 184, 190), print_rgb=(226, 233, 240))
        p.mat[:, :72] = 0
        out, report = pg.restore(p, im, held, surface=sur)
        self.assertGreater(report['fold_candidates'], 2000)
        self.assertLess(float(ml.luma(out)[45, 110]), float(ml.luma(out)[45, 30]) - 2)
        self.assertFalse(pg._seams(p.g, im, out).any())

    def test_midtones_do_not_absorb_sleeve_relief(self):
        p, im, held = sheet(gray=205, source=(166, 172, 178), print_rgb=(195, 202, 209))
        p.mat[:, :72] = 0
        out, report = pg.restore(p, im, held, surface=sur)
        self.assertEqual(report['fold_candidates'], 0)
        np.testing.assert_array_equal(out[45, 30], out[45, 110])

    def test_plane_confidence_applies_to_the_whole_light_surface(self):
        p, im, held = sheet((216, 340), gray=99)
        p.g[32:112, 103:157] = 255
        p.mat[:] = p.prior[:] = 0
        p.context[:] = p.precise[:] = (253, 242, 235)
        p.context[53:61, 133:142] = 255
        valid = p.g == 255
        emitted = np.ones_like(p.g, 'f')
        c = np.full_like(emitted, 55)
        d = np.full_like(emitted, 16)

        def trial():
            return sur.reflection(p, valid, emitted, c, d, 4, {})

        z = trial()
        self.assertTrue((z[40:105, 110:149] < 0.17).all())
        self.assertTrue((z[~valid] == 1).all())
        np.testing.assert_array_equal(z, trial())
        self.assertTrue((emitted == 1).all())
        p.context[36:99, 118:150] = 255
        np.testing.assert_array_equal(trial(), emitted)
        p.context[:] = p.precise
        p.g[32:112, :104] = 255
        np.testing.assert_array_equal(trial(), emitted)
        p.g[32:112, :103] = 99
        p.owners[valid] = 1
        np.testing.assert_array_equal(trial(), emitted)
        p.owners[:] = 0
        p.layout['panels'][0]['rect'] = [0, 0, 133, 216]
        np.testing.assert_array_equal(trial(), emitted)

    def test_faint_conflicts_retract_own_light_only(self):
        p, prev, _ = sheet((44, 66))
        p.g[:, :33] = 175
        p.g[:, 33:] = 192
        p.context[:] = p.g[..., None]
        prev[:, :33] = 198
        prev[:, 33:] = 234
        x = prev.copy()
        x[18:25, 33:41] = 218
        for i in range(3):
            x[17 - i, 33:41] = x[25 + i, 33:41] = 218 + 4 * (i + 1)
            x[15:28, 41 + i] = x[15:28, 40] + (234 - x[15:28, 40].astype('f')) * (i + 1) / 4
        y0 = ml.luma(prev)
        held = ~changed(x, prev)
        sites = pg._weak(p.g, y0, ml.luma(x))
        self.assertTrue(1 <= sites.sum() <= 16)
        self.assertFalse(pg._seams(p.g, prev, x).any())
        out, count = sur._retract(p, prev, x, held, sites, lambda: False)
        self.assertGreater(count, 0)
        self.assertFalse(pg._weak(p.g, y0, ml.luma(out)).any())
        self.assertFalse(pg._seams(p.g, prev, out).any())
        self.assertTrue(np.all((x <= out) & (out <= prev)))
        np.testing.assert_array_equal(out[held], x[held])
        self.assertLessEqual(int(cv2.absdiff(out, x).max()), 4)
        for mask, all_sites in ((held, np.ones_like(sites)), (~held | held, sites)):
            result, amount = sur._retract(p, prev, x, mask, all_sites, lambda: False)
            self.assertEqual(amount, 0)
            np.testing.assert_array_equal(result, x)

    def test_cancellation(self):
        p, im, held = bag()
        with self.assertRaises(InterruptedError):
            sur._held_outline(p, pg._overlay(p), np.zeros_like(p.g), held, lambda: True)
        d = cv2.absdiff(im, p.candidate).max(2).astype('f')
        with self.assertRaises(InterruptedError):
            sur._ratio(p.g, im, p.candidate, np.ones_like(p.g, 'f'), d, lambda: True)


if __name__ == '__main__':
    unittest.main()
