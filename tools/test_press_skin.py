"""Synthetic CPU regressions for the local diffuse-colour pass."""

# ruff: noqa: E402
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from mip import moss_light as ml, press_open_hand, press_skin


def scene(*, handed=False, light='daylight'):
    """Two independent panels with the same draft under different exposure."""
    h, w = 186, 326
    gy, gx = np.mgrid[:h, :w]
    left = ((gx - 72.0) / 53.0) ** 2 + ((gy - 82.0) / 61.0) ** 2 < 1.0
    right = ((gx - 247.0) / 52.0) ** 2 + ((gy - 82.0) / 61.0) ** 2 < 1.0
    hand = ((gx - 90.0) / 24.0) ** 2 + ((gy - 145.0) / 34.0) ** 2 < 1.0
    main = left | right
    if handed:
        main |= hand
    background = np.full((h, w, 3), 235, 'u1')
    im = background.copy()
    im[main] = [253, 190, 146]
    im[right] = [252, 222, 204]
    im[left, 2] += ((gx[left] // 6) % 8).astype('u1')
    im[right, 2] += ((gx[right] // 6) % 6).astype('u1')
    precise = background.copy()
    precise[main] = [253, 238, 218]
    context = background.copy()
    context[main] = [253, 239, 220]
    draft = background.copy()
    draft[main] = [249, 190, 154]
    gray = np.full((h, w), 255, 'u1')
    line = cv2.dilate(np.uint8(main), np.ones((3, 3), 'u1')).astype(bool) & ~main
    gray[line] = 0
    im[line] = 0
    panels = [dict(id='first', rect=[0, 0, 157, h]), dict(id='second', rect=[164, 0, w, h])]
    portraits = [
        dict(
            id='one',
            face=[18, 20, 126, 144],
            head=[14, 14, 130, 148],
            face_score=0.92,
            head_score=0.94,
            frame='first',
        ),
        dict(
            id='two',
            face=[194, 20, 300, 144],
            head=[190, 14, 304, 148],
            face_score=0.92,
            head_score=0.94,
            frame='second',
        ),
    ]
    lights = [dict(panel=p['id'], light=light) for p in panels]
    hands = []
    if handed:
        hands.append(dict(rect=[63, 127, 116, 181], views=['page640', 'tile', 'panel'], score=0.89))
    p = SimpleNamespace(
        g=gray,
        precise=precise,
        context=context,
        mat=main.astype('u1'),
        prior=main.astype('u1'),
        owners=np.uint8(main) + np.uint8(right),
        claims=np.zeros_like(gray),
        strength=np.uint8(main) * 209,
        lock=line.copy(),
        captions=(),
        portraits=portraits,
        layout=dict(panels=panels, texts=[]),
        reports=dict(light=dict(rows=lights), hands=dict(proposals=hands)),
    )
    return p, im, np.zeros_like(gray, bool), draft, np.float32(main) * 0.92, left, right


def run_case(data, stop=lambda: False):
    page, image, lock, draft, field, *_ = data
    return press_skin.apply(page, image, lock, stop, draft=draft, skin=field)


def spread(img, selected):
    values = img[selected]
    return values[:, 0].astype('i2') - values[:, 2]


class TestDiffuseSkin(unittest.TestCase):
    def test_bidirectional_and_texture(self):
        data = scene()
        p, im, _, _, _, dark, pale = data
        original = im.copy()
        after, report = run_case(data)
        self.assertEqual(report['status'], 'hypothesis')
        self.assertEqual(report['changed'], int(np.any(after != im, 2).sum()))
        self.assertTrue(np.array_equal(ml.luma(after), ml.luma(im)))
        self.assertTrue(np.array_equal(im, original))
        self.assertTrue(np.array_equal(after[p.mat != 1], im[p.mat != 1]))
        self.assertFalse(press_open_hand._new_seam(p.g, im, after).any())
        before = np.array([np.median(spread(im, m)) for m in (dark, pale)])
        values = np.array([np.median(spread(after, m)) for m in (dark, pale)])
        self.assertGreater(values[1], before[1])
        self.assertLess(values[0], before[0])
        self.assertGreater(values[0], 0.73 * before[0])
        self.assertGreater(np.std(spread(after, dark)), 0.4 * np.std(spread(im, dark)))
        self.assertLess(np.ptp(values) / values.sum(), np.ptp(before) / before.sum())

    def test_readonly_and_repeatable(self):
        data = scene(handed=True)
        p, im, lock, draft, field, *_ = data
        for array in (
            im,
            lock,
            draft,
            field,
            p.g,
            p.precise,
            p.context,
            p.mat,
            p.prior,
            p.lock,
            p.owners,
            p.claims,
            p.strength,
        ):
            array.setflags(write=False)
        after, report = run_case(data)
        again, another = run_case(data)
        self.assertTrue(np.array_equal(after, again))
        self.assertEqual(another, report)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_original_locks_claims_and_ink(self):
        data = scene()
        p, im, lock, *_ = data
        lock[64:82, 40:110] = True
        p.lock[100:120, 25:112] = True
        p.claims[34:44, 44:90] = 2
        p.g[50:58, 33:110] = 90
        p.prior[60:90, 204:229] = 10
        p.mat[60:100, 235:255] = 3
        p.strength[104:124, 228:258] = 18
        p.layout['texts'] = [dict(rect=[232, 34, 265, 50])]
        held = (
            lock
            | p.lock
            | (p.claims != 0)
            | (p.g < 124)
            | (p.mat != 1)
            | (p.prior != 1)
            | (p.strength < 100)
        )
        held[34:50, 232:265] = True
        after, report = run_case(data)
        self.assertGreater(report['changed'], 400)
        self.assertTrue(np.array_equal(after[held], im[held]))
        self.assertTrue(np.array_equal(ml.luma(after), ml.luma(im)))

    def test_no_other_portrait_as_colour_donor(self):
        data = scene()
        p, im, _, draft, _, left, right = data
        one, _ = run_case(data)
        im[right] = [198, 150, 119]
        draft[right] = [113, 170, 231]
        p.precise[right] = [140, 100, 200]
        two, _ = run_case(data)
        self.assertTrue(np.array_equal(one[left], two[left]))
        self.assertTrue(np.array_equal(im[right], two[right]))
        self.assertTrue(np.any(one[left] != im[left]))

    def test_colour_highlight_blush_and_cast_shadow(self):
        data = scene()
        p, im, lock, draft, *_ = data
        protected = np.zeros_like(lock)
        for spot, rgb in (
            (np.s_[64:79, 39:63], [254, 250, 242]),
            (np.s_[58:78, 79:101], [245, 161, 142]),
            (np.s_[99:115, 42:79], [157, 116, 88]),
        ):
            im[spot] = draft[spot] = rgb
            protected[spot] = True
        result, report = run_case(data)
        self.assertGreater(report['changed'], 400)
        self.assertTrue(np.array_equal(result[protected], im[protected]))

    def test_hand_overlapping_face(self):
        data = scene(handed=True)
        p, im, *_ = data
        out, report = run_case(data)
        hands = [row for row in report['sites'] if row['kind'] == 'hand']
        self.assertEqual(len(hands), 1)
        self.assertEqual(hands[0].get('matched'), 1)
        self.assertGreater(hands[0].get('proposed', 0), 100)
        self.assertTrue(np.any(out[155:169, 80:91] != im[155:169, 80:91]))
        self.assertTrue(np.array_equal(ml.luma(out), ml.luma(im)))
        self.assertFalse(press_open_hand._new_seam(p.g, im, out).any())

    def test_ambiguous_hand_cannot_link(self):
        data = scene(handed=True)
        p = data[0]
        p.owners[145:, 90:113] = 2
        _, report = run_case(data)
        hands = [row for row in report['sites'] if row['kind'] == 'hand']
        self.assertEqual(hands[0].get('reason'), 'mixed-hand')

    def test_cross_panel_hand_cannot_link(self):
        data = scene(handed=True)
        p = data[0]
        p.owners[148:] = np.uint8(p.mat[148:] == 1) * 2
        _, report = run_case(data)
        hand = next(r for r in report['sites'] if r['kind'] == 'hand')
        self.assertNotIn('matched', hand)
        self.assertGreater(hand.get('proposed', 0), 100)

    def test_conflicting_parent_or_embedded_night(self):
        for row in [dict(parent='night'), dict(raw={'light': 'night'}), dict(reason='conflict')]:
            data = scene()
            p, im, _, _, _, left, right = data
            p.reports['light']['rows'][0].update(row)
            result, _ = run_case(data)
            self.assertTrue(np.array_equal(result[left], im[left]))
            self.assertTrue(np.any(result[right] != im[right]))

    def test_overlapping_embedded_panel(self):
        data = scene()
        p, im, _, _, _, left, right = data
        p.layout['panels'].append(dict(id='inset', rect=[30, 30, 74, 90]))
        p.reports['light']['rows'].append(dict(panel='inset', light='daylight'))
        result, report = run_case(data)
        self.assertEqual(report['sites'][0].get('reason'), 'panel')
        self.assertTrue(np.array_equal(result[left], im[left]))
        self.assertTrue(np.any(result[right] != im[right]))

    def test_no_cues_or_untrusted_lighting(self):
        for kind in ('night', 'unknown-source', 'unknown-skin', 'claims', 'weak', 'misalignment'):
            data = scene(light='night' if kind == 'night' else 'daylight')
            p, im, lock, draft, field, *_ = data
            if kind == 'unknown-source':
                data = (p, im, lock, None, field)
            elif kind == 'unknown-skin':
                field.fill(-0.15)
            elif kind == 'claims':
                p.claims.fill(3)
            elif kind == 'weak':
                p.strength.fill(8)
            elif kind == 'misalignment':
                draft[:] = [140, 175, 208]
            result, report = run_case(data)
            self.assertEqual(report['changed'], 0, kind)
            self.assertTrue(np.array_equal(result, im), kind)

    def test_earlier_lettering_is_immutable(self):
        data = scene()
        p, im, lock, *_ = data
        lock[48:83, 40:66] = True
        first, _ = run_case(data)
        im[lock] = [95, 78, 118]
        again, _ = run_case(data)
        self.assertTrue(np.array_equal(first[~lock], again[~lock]))
        self.assertTrue(np.array_equal(again[lock], im[lock]))

    def test_reject_large_or_unregistered_inputs(self):
        p, im, lock, draft, field, *_ = scene()
        for bad in (draft[:, :, 0], draft[:, :-32], draft[::2, ::2], draft.astype('f')):
            with self.assertRaises(ValueError):
                run_case((p, im, lock, bad, field))
        with self.assertRaises(ValueError):
            run_case((p, im, lock.astype('u1'), draft, field))
        for bad in (field[:-1], field.astype('u1'), np.full_like(field, np.nan)):
            with self.assertRaises(ValueError):
                run_case((p, im, lock, draft, bad))
        p.portraits *= 13
        with self.assertRaises(ValueError):
            run_case((p, im, lock, draft, field))

    def test_cancel_before_and_during(self):
        data = scene()
        with self.assertRaises(InterruptedError):
            run_case(data, stop=lambda: True)
        steps = iter((False, False, True))
        with self.assertRaises(InterruptedError):
            run_case(data, stop=lambda: next(steps))

    def test_unresolved_seams_fail_closed(self):
        data = scene()
        p, im, *_ = data
        failures = np.ones_like(p.g, bool)
        with patch.object(press_open_hand, '_new_seam', return_value=failures):
            result, report = run_case(data)
        self.assertIs(result, im)
        self.assertEqual(report['status'], 'seam')
        self.assertEqual(report['changed'], 0)


if __name__ == '__main__':
    unittest.main()
