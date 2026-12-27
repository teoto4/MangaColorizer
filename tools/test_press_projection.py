"""Synthetic registration checks on a known drawing, without page files or models."""

from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from mip import press_projection


def gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def scene(level=192, *, kind='daylight', zoom=1):
    """A warm rectangle on cool paper. Both pigments have the same rounded luma."""
    paper = np.array([level - 11, level + 1, level + 21], np.uint8)
    pigment = np.array([level + 34, level - 9, level - 44], np.uint8)

    def draw(top):
        rgb = np.empty((192, 256, 3), np.uint8)
        rgb[:] = paper
        rgb[top:160, 72:184] = 15
        rgb[top + 3:157, 75:181] = pigment
        return rgb

    def enlarge(a):
        return a.repeat(zoom, axis=0).repeat(zoom, axis=1)

    raw = draw(100)
    current = draw(87)
    # The print retained the right strokes but inherited 13 rows of excess warmth.
    image = raw.copy()
    image[87:100, 75:181] = pigment
    image = enlarge(image)
    g = enlarge(gray(raw))
    h, w = g.shape
    p = SimpleNamespace(
        g=g,
        candidate=image.copy(),
        context=enlarge(raw),
        precise=enlarge(raw),
        lock=np.zeros_like(g, bool),
        prior=np.zeros_like(g),
        mat=np.zeros_like(g),
        owners=np.zeros_like(g),
        claims=np.zeros_like(g),
        portraits=[],
        layout=dict(panels=[dict(id=1, rect=[0, 0, w, h])]),
        reports=dict(light=dict(rows=[dict(panel=1, light=kind)])),
    )
    return dict(
        p=p,
        image=image,
        current=current,
        alt=press_projection.alternate(g, raw),
        locked=np.zeros_like(g, bool),
        raw=raw,
    )


def inset(page, rect):
    page.layout['panels'].append(dict(id=2, rect=rect))
    page.reports['light']['rows'].append(dict(panel=2, light='night'))


class PressProjectionTest(unittest.TestCase):
    def corrected(self, case):
        before = case['image'].copy()
        out, report = press_projection.correct(**case)
        self.assertEqual(report['status'], 'hypothesis')
        self.assertTrue(report['groups'])
        self.assertEqual(out.dtype, before.dtype)
        self.assertEqual(out.shape, before.shape)
        np.testing.assert_array_equal(before, case['image'])
        np.testing.assert_array_equal(gray(out), gray(before))
        change = cv2.absdiff(out, before).max(axis=2)
        self.assertEqual(report['changed'], np.count_nonzero(change))
        self.assertEqual(report['visible'], np.count_nonzero(change >= 12))
        self.assertGreaterEqual(report['visible'], 100)
        return out

    def unchanged(self, case, status='no_evidence'):
        before = case['image'].copy()
        out, report = press_projection.correct(**case)
        self.assertEqual(report['status'], status)
        self.assertEqual(report['changed'], 0)
        np.testing.assert_array_equal(out, before)
        np.testing.assert_array_equal(case['image'], before)
        return report

    def test_alignment_removes_warm_spill_only(self):
        case = scene()
        target = case['raw']
        g = case['p'].g
        # The unregistered donor has its own small offset, independent of the bad draft.
        raw = case['raw'] = np.roll(target, (2, 1), axis=(0, 1))
        alt = case['alt'] = press_projection.alternate(g, raw)
        self.assertLess(cv2.norm(g, gray(alt), cv2.NORM_L1), cv2.norm(g, gray(raw), cv2.NORM_L1) / 2)
        before = case['image']
        out = self.corrected(case)
        spill = np.any(target != before, axis=2)
        np.testing.assert_array_equal(out[~spill], before[~spill])
        self.assertLess(cv2.norm(target, out, cv2.NORM_L1), cv2.norm(target, before, cv2.NORM_L1) / 3)
        rgb = out[spill].astype(np.int16)
        self.assertLess(np.median(rgb[:, 0] - rgb[:, 2]), 0)

    def test_print_grid_and_illumination_survive_darker_donor(self):
        case = scene(zoom=2)
        target = case['p'].context
        for key in ('raw', 'current'):
            case[key] = np.maximum(case[key].astype(np.int16) - 25, 0).astype(np.uint8)
        case['alt'] = press_projection.alternate(case['p'].g, case['raw'])
        out = self.corrected(case)
        self.assertLess(cv2.norm(target, out, cv2.NORM_L1),
                        cv2.norm(target, case['image'], cv2.NORM_L1) / 3)

    def test_missing_donor_panels_or_resolution(self):
        case = scene()
        self.unchanged(dict(case, raw=None), 'unavailable')
        small = {k: case[k][:95] for k in ('current', 'alt', 'raw')}
        self.unchanged(dict(case, **small), 'unavailable')
        case['p'].layout['panels'].clear()
        self.unchanged(case, 'unavailable')

    def test_identical_alignment_and_blank_scan_give_no_evidence(self):
        case = scene()
        self.assertEqual(self.unchanged(dict(case, current=case['alt']))['cases'], 0)
        case['p'].g.fill(192)
        self.assertEqual(self.unchanged(case)['cases'], 0)

    def test_unwarped_donor_can_veto_the_alternative(self):
        case = scene()
        case['raw'] = case['current'].copy()
        report = self.unchanged(case)
        self.assertGreater(report['cases'], 0)
        self.assertFalse(report['groups'])

    def test_correct_paper_and_confirmed_warm_skin_keep_their_colour(self):
        case = scene()
        self.unchanged(dict(case, image=case['raw'].copy()))
        p = case['p']
        p.mat.fill(1)
        p.precise[:] = p.context[:] = case['image']
        self.unchanged(case)

    def test_dark_night_remains_unchanged(self):
        for level in (48, 60):
            with self.subTest(level=level):
                report = self.unchanged(scene(level, kind='night'))
                self.assertGreater(report['cases'], 0)

    def test_ink_crossing_the_spill_is_untouched(self):
        case = scene()
        line = np.s_[82:110, 125:128]
        p = case['p']
        for rgb in (case['current'], case['raw'], case['image'], p.context, p.precise, p.candidate):
            rgb[line] = 25
        p.g[line] = 25
        case['alt'] = press_projection.alternate(case['p'].g, case['raw'])
        out = self.corrected(case)
        np.testing.assert_array_equal(out[line], case['image'][line])

    def test_input_and_earlier_pass_locks_are_independent(self):
        case = scene()
        case['p'].lock[:, 86:96] = True
        case['locked'][:, 134:150] = True
        protected = case['p'].lock | case['locked']
        out = self.corrected(case)
        np.testing.assert_array_equal(out[protected], case['image'][protected])
        case['locked'].fill(True)
        self.unchanged(case)

    def test_foreign_material_actor_or_face_is_off_limits(self):
        for field in ('prior', 'claims', 'owners', 'mat', 'portraits'):
            with self.subTest(field=field):
                case = scene()
                p = case['p']
                if field == 'portraits':
                    p.portraits.append(dict(face=[70, 50, 125, 158]))
                else:
                    getattr(p, field)[:, :125] = 3
                out = self.corrected(case)
                np.testing.assert_array_equal(out[:, :125], case['image'][:, :125])

    def test_insufficient_visible_area_rolls_back(self):
        case = scene()
        case['locked'].fill(True)
        case['locked'][89:99, 120:128] = False
        report = self.unchanged(case, 'too_faint')
        self.assertLess(report['visible'], 100)

    def test_gradual_tint_in_a_flat_shadow_stays_smooth(self):
        case = scene(138, kind='night')
        image = case['image']
        ramp = np.rint(np.linspace(image[76, 110], image[98, 110], 21)).astype(np.uint8)
        # Keep luma exactly level despite the rounding of the RGB ramp.
        adjustment = 138 - gray(ramp[:, None]).astype(np.int16)
        image[77:98, 75:181] = (ramp + adjustment)[:, None]
        case['p'].candidate[:] = image
        out = self.corrected(case)
        band = np.s_[76:100, 100:155]
        self.assertGreater(cv2.norm(out[band], image[band], cv2.NORM_INF), 12)
        self.assertLess(np.abs(np.diff(out[band].astype(np.int16), axis=0)).max(), 12)

    def test_smooth_shadow_across_a_protected_inset_edge(self):
        case = scene(130, kind='night')
        p = case['p']
        p.layout['panels'][0]['rect'] = [100, 8, 240, 184]
        inset(p, [125, 63, 212, 182])
        out = self.corrected(case)
        np.testing.assert_array_equal(out[:, :101], case['image'][:, :101])
        np.testing.assert_array_equal(out[:, 124:126], case['image'][:, 124:126])
        # A flat shadow beside a panel boundary must not acquire a visible one-pixel step.
        row_deltas = np.diff(out[89:98, 112:138].astype(np.int16), axis=1)
        self.assertLess(np.abs(row_deltas).max(), 12)

    def test_unchanged_inset_rejects_neighbouring_evidence(self):
        case = scene(138, kind='night')
        p = case['p']
        inset(p, [145, 65, 215, 180])
        area = np.s_[65:180, 145:215]
        for rgb in (case['raw'], case['current'], case['image'], p.context, p.precise, p.candidate):
            rgb[area] = (149, 135, 125)
        p.g[:] = gray(case['raw'])
        case['alt'] = press_projection.alternate(p.g, case['raw'])
        out = self.corrected(case)
        np.testing.assert_array_equal(out[area], case['image'][area])

    def test_malformed_inputs_are_rejected(self):
        case = scene()
        bad_inputs = (
            dict(locked=case['locked'].astype(np.uint8)),
            dict(locked=case['locked'][:-1]),
            dict(image=case['image'][:, :-1]),
            dict(alt=case['alt'].astype(np.float32)),
            dict(current=case['current'][:-1]),
            dict(raw=case['raw'].astype(np.int16)),
            dict(raw=case['raw'][:, :-1]),
        )
        for bad in bad_inputs:
            key, value = next(iter(bad.items()))
            with self.subTest(key=key, shape=value.shape, dtype=value.dtype):
                with self.assertRaises(ValueError):
                    press_projection.correct(**dict(case, **bad))

    def test_cancel_before_or_during_evidence_collection(self):
        case = scene()
        before = case['image'].copy()
        for polls in ((True,), (False, True)):
            signals = iter(polls)
            with self.subTest(polls=polls), self.assertRaises(InterruptedError):
                press_projection.correct(**case, stop=lambda: next(signals, True))
            np.testing.assert_array_equal(case['image'], before)


if __name__ == '__main__':
    unittest.main()
