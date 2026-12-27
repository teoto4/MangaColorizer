# ruff: noqa: E402
"""Array-only tests for unprinted lettering and blank-paper exposure."""

from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))

from mip import moss_light as ml, press_finish as pf, press_paper as paper


def fixture(scale=1):
    h, w = 280 * scale, 420 * scale
    scan = np.full((h, w), 255, 'u1')
    rgb = np.repeat(scan[:, :, None], 3, 2)
    image = np.full_like(rgb, (246, 247, 248))
    prior = np.full_like(rgb, (248, 249, 250))
    draft = np.full_like(rgb, 254)
    precise = np.full_like(rgb, 239)
    empty = np.zeros_like(scan)
    locked = np.zeros_like(scan, bool)
    p = pf.Page(
        g=scan,
        candidate=prior,
        unaltered=prior.copy(),
        context=rgb,
        precise=precise,
        lock=locked,
        prior=empty.copy(),
        mat=empty.copy(),
        owners=empty.copy(),
        claims=empty.copy(),
        portraits=[],
        layout=dict(panels=[dict(rect=[0, 0, w, h])]),
        reports={},
    )
    y, x = np.ogrid[:h, :w]
    panel = ((x / scale - 280) / 75) ** 2 + ((y / scale - 125) / 92) ** 2 <= 1
    marks = np.zeros_like(locked)
    for row in range(7):
        for col in range(3):
            a, b = (256 + 21 * col) * scale, (75 + 15 * row) * scale
            marks[b : b + 4 * scale, a : a + 2 * scale] = True
    precise[panel] = 255
    precise[marks] = 246
    image[panel] = (253, 254, 255)
    image[marks] = (246, 247, 248)
    return p, image, draft, locked.copy(), panel, marks


class PaperTest(unittest.TestCase):
    def accept(self, p, image, draft, reserved):
        old = image.copy()
        out, report = paper.restore(p, image, draft, reserved)
        self.assertEqual(report['status'], 'hypothesis')
        self.assertEqual(report['version'], paper.VERSION)
        json.dumps(report, allow_nan=False)
        self.assertIsNot(out, image)
        np.testing.assert_array_equal(image, old)
        change = np.any(out != image, axis=2)
        self.assertEqual(int(change.sum()), report['changed'])
        self.assertGreater(report['changed'], 4000)
        self.assertFalse(np.any(change & (p.lock | reserved | pf.text_mask(p))))
        self.assertFalse(np.any(change & ((p.mat | p.prior | p.claims | p.owners) != 0)))
        self.assertFalse(np.any(change & (p.g < 253)))
        delta = out[change].astype('i2') - image[change]
        self.assertLessEqual(int(np.max(np.abs(delta))), 8)
        self.assertTrue(np.all(np.ptp(delta, axis=1) == 0))
        left = ml.luma(image) - ml.luma(p.candidate)
        right = ml.luma(out) - ml.luma(p.candidate)
        self.assertTrue(np.all(left * right >= 0))
        self.assertTrue(np.all(np.abs(right) <= np.abs(left)))
        for axis in (0, 1):
            step = lambda z: np.abs(np.diff(ml.luma(z), axis=axis))
            self.assertTrue(np.all(step(out) <= step(image) + 1))
        return out, report

    def reject(self, p, image, draft, reserved):
        old = image.copy()
        out, report = paper.restore(p, image, draft, reserved)
        self.assertEqual(report['changed'], 0)
        self.assertIs(out, image)
        np.testing.assert_array_equal(old, out)

    def test_registered_plateau_and_marks(self):
        for scale in (1, 2):
            with self.subTest(scale=scale):
                p, image, draft, reserved, panel, marks = fixture(scale)
                for arr in (p.g, p.precise, p.candidate, image, draft, reserved):
                    arr.setflags(write=False)
                out, report = self.accept(p, image, draft[::2, ::2], reserved)
                self.assertEqual(sum(r['imprints'] for r in report['regions']), 1)
                np.testing.assert_array_equal(ml.luma(out)[panel], ml.luma(p.candidate)[panel])
                self.assertTrue(np.all(ml.luma(out)[marks] == 249))
                repeat, audit = paper.restore(p, image, draft, reserved)
                np.testing.assert_array_equal(repeat, out)
                self.assertEqual(audit, report)
                self.reject(p, out, draft, reserved)

    def test_real_outline_or_lettering_and_one_code_strokes(self):
        for code in (30, 254):
            for form in ('caption', 'cloud'):
                with self.subTest(code=code, form=form):
                    p, image, draft, locked, panel, marks = fixture()
                    if form == 'caption':
                        p.g[marks] = code
                    else:
                        rim = panel & (cv2.erode(panel.astype('u1'), None) == 0)
                        p.g[rim] = code
                    self.reject(p, image, draft, locked)

    def test_actual_light_or_speckle(self):
        for case in ('no-marks', 'dither', 'spotlight', 'precise-flat', 'no-transfer'):
            with self.subTest(case=case):
                p, image, draft, held, panel, marks = fixture()
                if case in ('no-marks', 'dither'):
                    p.precise[marks] = 255
                    image[marks] = (253, 254, 255)
                    if case == 'dither':
                        mask = np.zeros_like(held)
                        mask[::5, ::5] = True
                        p.precise[panel & mask] = 245
                        image[panel & mask] = 247
                elif case == 'spotlight':
                    near = np.minimum(255, np.linspace(240, 260, image.shape[1]))
                    p.precise[:] = near.astype('u1')[:, None]
                elif case == 'precise-flat':
                    p.precise[:] = 255
                else:
                    image[:] = p.candidate
                self.reject(p, image, draft, held)

    def test_registered_background_is_not_blank(self):
        for key in ('ink', 'tint', 'draft', 'light', 'earlier', 'plateau', 'window'):
            with self.subTest(key=key):
                p, image, draft, held, panel, marks = fixture()
                if key == 'ink':
                    p.g[panel] = 238
                elif key == 'tint':
                    image[panel] = (241, 249, 254)
                elif key == 'draft':
                    draft[panel] = (240, 248, 248)
                elif key == 'light':
                    draft[:] = np.linspace(247, 255, draft.shape[1]).astype('u1')[:, None]
                elif key == 'earlier':
                    p.unaltered[panel] = 224
                elif key == 'plateau':
                    p.candidate[panel] = 254
                else:
                    draft[~panel] = 224
                    p.candidate[~panel] = 212
                self.reject(p, image, draft, held)

    def test_faint_local_support_overrides_global_flatness(self):
        for mode in ('draft', 'candidate'):
            with self.subTest(mode=mode):
                p, image, draft, held, panel, marks = fixture()
                if mode == 'draft':
                    draft[marks] = 251
                else:
                    p.candidate[marks] = 247
                self.reject(p, image, draft, held)

    def test_locks_and_ownership(self):
        for key in ('captions', 'texts', 'lock', 'reserved', 'prior', 'owners', 'mat', 'claims'):
            with self.subTest(key=key):
                p, image, draft, held, panel, marks = fixture()
                box = [230, 60, 315, 185]
                if key == 'captions':
                    p = replace(p, captions=(box,))
                elif key == 'texts':
                    p.layout['texts'] = [dict(rect=box)]
                elif key == 'reserved':
                    held[marks] = True
                else:
                    getattr(p, key)[marks] = 1
                self.reject(p, image, draft, held)

    def test_inset_and_separate_panel(self):
        for rect in ([22, 38, 156, 199], [0, 0, 180, 280]):
            with self.subTest(rect=rect):
                p, image, draft, held, panel, marks = fixture()
                p.layout['panels'].append(dict(rect=rect))
                out, audit = self.accept(p, image, draft, held)
                x, y, r, b = rect
                np.testing.assert_array_equal(out[y:b, x:r], image[y:b, x:r])
                self.assertEqual(len(audit['regions']), 1)

    def test_figure_ink_and_rejected_donor_inside_a_damaged_panel(self):
        p, image, draft, held, panel, marks = fixture()
        p.owners[65:205, 18:95] = 1
        p.mat[83:198, 83:122] = 3
        p.prior[80:137, 117:141] = 3
        p.claims[78:139, 134:146] = 1
        p.lock[100:120, 144:162] = True
        held[112:119, 162:188] = True
        draft[40:67, 144:193] = (229, 248, 255)
        p.g[128:129, 131:241] = 15
        for arr in (image, p.candidate, p.context):
            arr[p.g == 15] = 15
        image[210:241, 65:112] = p.candidate[210:241, 65:112]
        out, _ = self.accept(p, image, draft, held)
        np.testing.assert_array_equal(out[draft[:, :, 0] < 235], image[draft[:, :, 0] < 235])
        np.testing.assert_array_equal(out[210:241, 65:112], image[210:241, 65:112])
        np.testing.assert_array_equal(out[p.g < 253], image[p.g < 253])

    def test_step_budget_and_cancellation(self):
        rng = np.random.default_rng(108)
        for n in range(8):
            light = rng.integers(10, 248, size=(95, 160), dtype='u1')
            if n % 2:
                light[:] = 196
            before = rng.integers(-8, 9, size=light.shape, dtype='i2')
            after = paper._bound(light, before.copy(), lambda: False)
            self.assertTrue(np.all(after * before >= 0))
            self.assertTrue(np.all(np.abs(after) <= np.abs(before)))
            for axis in (0, 1):
                old = np.abs(np.diff(light.astype('i2'), axis=axis))
                new = np.abs(np.diff(light + after, axis=axis))
                self.assertTrue(np.all(new <= old + 1))
        p, image, draft, held, *_ = fixture()
        for when in (1, 4, 7):
            calls = iter([False] * (when - 1) + [True])
            with self.assertRaises(InterruptedError):
                paper.restore(p, image, draft, held, lambda: next(calls))

    def test_validation_vetoes_and_missing_inputs(self):
        p, image, draft, held, *_ = fixture()
        self.reject(p, image, None, held)
        self.reject(replace(p, layout={}), image, draft, held)
        for module, name in (
            (paper.pg, '_weak'),
            (paper.pg, '_seams'),
            (paper.press_edges, 'blocked'),
        ):
            with self.subTest(check=name):
                with patch.object(module, name, return_value=np.ones_like(held)):
                    self.reject(p, image, draft, held)
        for bad in (draft[::2], draft[:, :, 0], np.float32(draft)):
            with self.assertRaises(ValueError):
                paper.restore(p, image, bad, held)


if __name__ == '__main__':
    unittest.main()
