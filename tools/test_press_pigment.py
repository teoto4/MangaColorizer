"""CPU-only pigment tests on synthetic registered RGB layers. No models or page files."""

from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))

from mip import moss_light as ml, press_edges as pe, press_finish as pf, press_pigment as pig


def sheet(shape=(96, 144), *, gray=211, source=(248, 193, 142), print_rgb=(252, 235, 216)):
    g = np.full(shape, gray, np.uint8)
    context = np.repeat(g[..., None], 3, 2)
    image = np.full_like(context, print_rgb)
    lock = np.zeros_like(g, bool)
    fabric = np.full_like(g, 10)
    p = pf.Page(
        g=g, context=context, candidate=np.full_like(image, source), precise=context.copy(),
        lock=lock, prior=fabric, mat=fabric.copy(), owners=np.zeros_like(g),
        claims=np.zeros_like(g), strength=np.zeros_like(g), portraits=[],
        layout=dict(panels=[dict(id='scene', rect=[0, 0, *shape[::-1]])]), reports={},
    )
    return p, image, lock.copy()


def changed(a, b):
    return np.any(a != b, axis=2)


def overlay():
    p, image, locked = sheet()
    p.layout.update(
        panels=[dict(id='scene', rect=[0, 0, 45, 96])],
        bodies=[dict(id='body', overlay=True, score=.91, faces=['actor'], rect=[56, 15, 134, 85])],
    )
    p.portraits.append(dict(id='actor', body='body', overlay=True))
    p.owners[:] = 1
    p.strength[:] = 220
    return p, image, locked


class PressPigmentTest(unittest.TestCase):
    def render(self, p, image, locked):
        proposal, report = pig.restore(p, image, locked)
        out, guard = pig.constrain(p, image, proposal, locked)
        self.assertEqual(report['version'], pig.VERSION)
        self.assertEqual(report['changed'], int(changed(proposal, image).sum()))
        self.assertEqual(out.shape, image.shape)
        self.assertEqual(out.dtype, image.dtype)
        hold = p.lock | locked | (p.g <= 32)
        for layer in (proposal, out):
            np.testing.assert_array_equal(layer[hold], image[hold])
        json.dumps((report, guard), allow_nan=False)
        return out, report, guard

    def assert_no_seam(self, gray, image, out):
        for axis in (0, 1):
            def step(x):
                return np.abs(np.diff(x.astype(np.int16), axis=axis))
            smooth = (step(gray) < 5) & (step(image).max(2) < 6)
            new = step(out).max(2)
            self.assertLess(int(new[smooth].max(initial=0)), 12, f'axis={axis}')

    def test_loss_of_colour_and_modelling(self):
        p, image, locked = sheet(print_rgb=(255, 244, 234))
        ramp = np.rint(np.linspace(0, 47, p.g.shape[1])).astype(np.uint8)
        p.g[:] = 179 + ramp
        p.candidate[:] = np.array([207, 166, 130], np.uint8) + ramp[:, None]
        out, report, _ = self.render(p, image, locked)
        self.assertEqual(report['status'], 'hypothesis')
        self.assertGreater(report['restored'], p.g.size // 2)
        for x in (16, 120):
            a, b, target = (z[48, x].astype(int) for z in (image, out, p.candidate))
            self.assertGreater(np.ptp(b), np.ptp(a) + 10)
            self.assertLess(np.linalg.norm(b - target), np.linalg.norm(a - target))
            self.assertTrue(b[0] > b[1] > b[2])
        y = ml.luma(out)
        self.assertGreater(y[48, 120] - y[48, 16], 12)
        self.assert_no_seam(p.g, image, out)

    def test_modelling_can_be_lost_even_without_clipping(self):
        p, image, locked = sheet(print_rgb=(247, 222, 198), source=(205, 180, 156))
        p.candidate[:, 72:] = [230, 205, 181]
        out, report, _ = self.render(p, image, locked)
        self.assertGreater(report['changed'], 1000)
        self.assertEqual(report['restored'], 0)
        y = ml.luma(out)
        self.assertGreater(y[48, 120] - y[48, 16], 8)

    def test_no_invented_colour_on_neutral_paper_or_without_a_lift(self):
        p, image, locked = sheet()
        p.candidate[:, :24] = 170
        p.candidate[:, 24:48] = image[:, 24:48]
        p.candidate[:, 48:72] = [255, 249, 235]
        image[:, 72:96] = [212, 239, 255]  # Earlier palette changed to a distinct cool hue.
        locked[:, 96:112] = True          # A confirmed decision even though the hue agrees.
        out, _, _ = self.render(p, image, locked)
        np.testing.assert_array_equal(out[:, :112], image[:, :112])
        self.assertGreater(int(changed(out, image)[:, 120:].sum()), 500)

    def test_reservations_and_ink_preserve_rgb_at_a_corner(self):
        p, image, locked = sheet()
        p.lock[18:66, 22:65] = True
        locked[44:78, 64:118] = True
        for layer in (p.g, p.context, p.candidate, image):
            layer[4:44, 66] = 16
            layer[78, 6:113] = 32
        out, report, _ = self.render(p, image, locked)
        self.assertGreater(report['changed'], 1000)
        self.assertGreater(int(changed(out, image).sum()), 1000)
        self.assert_no_seam(p.g, image, out)

    def test_gutters_margins_and_both_sides_of_an_inset(self):
        p, image, locked = sheet()
        p.layout['panels'] = [
            dict(id='L', rect=[8, 8, 68, 88]), dict(id='R', rect=[76, 8, 136, 88]),
            dict(id='inset', rect=[20, 28, 54, 62]),
        ]
        allowed = np.zeros_like(locked)
        allowed[9:87, 9:67] = allowed[9:87, 77:135] = True
        allowed[27:63, 19:55] = False
        allowed[29:61, 21:53] = True
        out, _, _ = self.render(p, image, locked)
        moved = changed(out, image)
        self.assertFalse(moved[~allowed].any())
        self.assertTrue(moved[41, 37] and moved[48, 100] and moved[15, 16])

    def test_source_of_light_and_a_lit_garment(self):
        p, image, locked = sheet(gray=250, source=(180, 139, 112), print_rgb=(255, 249, 242))
        p.context[:] = 255
        p.prior[:, :72] = p.mat[:, :72] = 0
        out, report, _ = self.render(p, image, locked)
        self.assertGreater(report['emissive'], 1000)
        np.testing.assert_array_equal(out[:, :48], image[:, :48])
        self.assertGreater(int(changed(out, image)[:, 104:].sum()), 1000)

    def test_reverse_type_and_dark_type_from_two_independent_text_masks(self):
        p, image, locked = sheet()
        p = replace(p, captions=((9, 18, 60, 71),))
        p.layout['texts'] = [dict(rect=[78, 18, 130, 71])]
        p.g[18:71, 9:60] = 64
        p.g[18:71, 78:130] = 250
        for letter, x, value in (('A', 15, 250), ('B', 83, 16)):
            cv2.putText(p.g, letter, (x, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.4, value, 4)
        mask = pf.text_mask(p)
        p.context[mask] = image[mask] = p.g[mask, None]
        p.candidate[mask & (p.g < 100)] = p.g[mask & (p.g < 100), None]
        exposed, _ = pig.restore(p, image, locked)
        self.assertGreater(int(changed(exposed, image)[:, :60][p.g[:, :60] == 250].sum()), 20)
        out, _, _ = self.render(p, image, mask)
        np.testing.assert_array_equal(out[18:71, 9:60], image[18:71, 9:60])
        np.testing.assert_array_equal(out[18:71, 78:130], image[18:71, 78:130])
        self.assertTrue(changed(out, image)[80, 68])

    def test_only_the_linked_part_of_an_overlay_may_cross_the_panel(self):
        p, image, locked = overlay()
        p.owners[24:39, 67:81] = 2
        p.strength[45:60, 67:81] = 50
        p.claims[34:49, 98:112] = 2
        p.claims[56:70, 96:116] = 1
        allowed = np.zeros_like(locked)
        allowed[15:85, 56:134] = True
        allowed[24:39, 67:81] = allowed[45:60, 67:81] = allowed[34:49, 98:112] = False
        out, report, _ = self.render(p, image, locked)
        moved = changed(out, image)
        self.assertFalse(moved[:, 45:][~allowed[:, 45:]].any())
        self.assertTrue(moved[62, 105] and moved[68, 85])
        self.assertEqual(report['overlay'], int(moved[allowed].sum()))

    def test_unverified_overlay_stays_inside_the_panel(self):
        for reason in ('weak', 'missing strength', 'wrong face', 'wrong body', 'unlinked', 'not overlay'):
            with self.subTest(reason=reason):
                p, image, locked = overlay()
                body = p.layout['bodies'][0]
                if reason == 'weak':
                    body['score'] = .32
                elif reason == 'missing strength':
                    p = replace(p, strength=None)
                elif reason == 'wrong face':
                    body['faces'] = ['second']
                elif reason == 'wrong body':
                    p.portraits[0]['body'] = 'elsewhere'
                elif reason == 'unlinked':
                    del p.portraits[0]['body'], body['id']
                else:
                    body['overlay'] = False
                out, report, _ = self.render(p, image, locked)
                self.assertGreater(report['changed'], 500)
                self.assertEqual(report['overlay'], 0)
                np.testing.assert_array_equal(out[:, 45:], image[:, 45:])

    def test_opposite_tints_do_not_cut_a_step_into_level_paper(self):
        p, image, locked = sheet(gray=221, source=(255, 180, 110), print_rgb=255)
        p.candidate[:, 72:] = [115, 223, 255]
        self.assertTrue(np.all(ml.luma(p.candidate) == 194))
        out, _, _ = self.render(p, image, locked)
        self.assertGreater(int(out[48, 20, 0]) - int(out[48, 20, 2]), 20)
        self.assertGreater(int(out[48, 120, 2]) - int(out[48, 120, 0]), 20)
        self.assert_no_seam(p.g, image, out)
        panels = p.layout['panels']
        earlier = ml.inspect(p.g, p.context, image, p.lock, panels)
        self.assertTrue(all(c['passed'] for c in earlier))
        pf.validate(p, earlier, panels, out, locked)

    def test_colour_does_not_cross_a_single_ink_pixel(self):
        p, image, locked = sheet(gray=221, source=(255, 180, 110), print_rgb=255)
        for layer in (p.g, p.context, p.candidate, image):
            layer[:, 72] = 15
        control, _, _ = self.render(p, image, locked)
        p.candidate[:, 73:] = [115, 223, 255]
        out, _, _ = self.render(p, image, locked)
        # Neither source on the left has a red channel below 255.
        np.testing.assert_array_equal(out[:, 71], control[:, 71])
        self.assertTrue(np.all(out[:, 71, 0] == 255))
        self.assertTrue(np.all(out[:, 73, 2] == 255))
        self.assertTrue(changed(out, image)[:, [71, 73]].all())

    def test_projection_does_not_open_a_gutter_or_a_separate_page_lock(self):
        for kind in ('gutter', 'page lock'):
            with self.subTest(kind=kind):
                p, image, locked = sheet(gray=211, source=(233, 175, 104), print_rgb=240)
                # The existing 22-level ridge is exactly half the scan contrast.
                p.g[:, 72] = p.context[:, 72] = 167
                p.candidate[:, 72] = image[:, 72] = 218
                if kind == 'gutter':
                    p.layout['panels'] = [dict(id='L', rect=[0, 0, 72, 96]),
                                          dict(id='R', rect=[73, 0, 144, 96])]
                else:
                    p.lock[:, 72] = True
                    p.context[:, 72] = 218
                out, _, proof = self.render(p, image, locked)
                self.assertGreater(proof['at_risk'], 0)
                self.assertGreater(int(changed(out, image).sum()), 500)
                np.testing.assert_array_equal(out[:, 72], image[:, 72])
                self.assert_no_seam(p.g, image, out)

    def test_two_adjacent_changes_of_direction_are_mirror_symmetric(self):
        for axis in (0, 1):
            with self.subTest(axis=axis):
                p, image, locked = sheet(gray=221, source=(115, 223, 255), print_rgb=255)
                stripe = np.swapaxes(p.candidate, 0, axis)
                mid = stripe.shape[0] // 2
                stripe[mid] = [255, 180, 110]
                stripe[mid + 1:] = [249, 182, 115]
                self.assertTrue(np.all(ml.luma(p.candidate) == 194))
                direct, _, _ = self.render(p, image, locked)
                mirror = replace(p, candidate=np.flip(p.candidate, axis=axis).copy())
                reverse, _, _ = self.render(mirror, image, locked)
                np.testing.assert_array_equal(direct, np.flip(reverse, axis=axis))
                self.assert_no_seam(p.g, image, direct)

    def test_chroma_seam_is_checked_even_when_luminance_passes(self):
        p, image, locked = sheet(gray=221, print_rgb=221)
        proposal = image.copy()
        proposal[:, 72:] = [255, 213, 173]
        np.testing.assert_array_equal(ml.luma(image), ml.luma(proposal))
        snapshot = proposal.copy()
        out, proof = pig.constrain(p, image, proposal, locked)
        self.assertEqual((proof['at_risk'], proof['faint']), (0, 0))
        self.assert_no_seam(p.g, image, out)
        np.testing.assert_array_equal(proposal, snapshot)
        np.testing.assert_array_equal(out[:, :72], image[:, :72])
        np.testing.assert_array_equal(out[:, 120:], proposal[:, 120:])

    def test_projection_preserves_strong_and_fine_strokes(self):
        p, image, locked = sheet(gray=214, print_rgb=214)
        for x, depth in ((28, 68), (70, 139), (105, 28)):
            p.g[:, x] = image[:, x] = p.context[:, x] = depth
        proposal = image.copy()
        proposal[:, (28, 70)] = 214
        snapshot = proposal.copy()
        out, proof = pig.constrain(p, image, proposal, locked)
        self.assertGreater(proof['at_risk'], 0)
        self.assertGreater(proof['faint'], 0)
        self.assertEqual(proof['remaining_faint'], 0)
        reference = pe.geometry(p.g, p.context, image)
        self.assertFalse(pe.blocked(reference, ml.luma(out)).any())
        self.assertLess(int(out[42, 28, 0]), 170)
        self.assertLess(int(out[42, 70, 0]), 190)
        np.testing.assert_array_equal(proposal, snapshot)
        np.testing.assert_array_equal(out[:, 105], image[:, 105])
        for stop_at in (1, 2):
            calls = iter([False] * (stop_at - 1) + [True])
            with self.assertRaises(InterruptedError):
                pig.constrain(p, image, proposal, locked, lambda: next(calls))
            np.testing.assert_array_equal(proposal, snapshot)

    def test_no_mutations_replay_or_late_cancellation(self):
        p, image, locked = overlay()
        arrays = [a for a in vars(p).values() if isinstance(a, np.ndarray)] + [image, locked]
        copies = [a.copy() for a in arrays]
        meta = json.dumps([p.layout, p.portraits, p.reports])
        first, info, guard = self.render(p, image, locked)
        second, again, checks = self.render(p, image, locked)
        np.testing.assert_array_equal(first, second)
        self.assertEqual((info, guard), (again, checks))
        for stop_at in (1, 3, 4):
            calls = iter([False] * (stop_at - 1) + [True])
            with self.assertRaises(InterruptedError):
                pig.restore(p, image, locked, lambda: next(calls))
        for a, copy in zip(arrays, copies):
            np.testing.assert_array_equal(a, copy)
        self.assertEqual(json.dumps([p.layout, p.portraits, p.reports]), meta)

    def test_empty_evidence_and_unavailable_geometry_are_no_ops(self):
        for shape in ((2, 60), (60, 2), (60, 60)):
            p, image, locked = sheet(shape)
            if shape == (60, 60):
                p.layout['panels'] = []
            out, info = pig.restore(p, image, locked)
            self.assertEqual(info['status'], 'unavailable')
            self.assertEqual(info['changed'], 0)
            np.testing.assert_array_equal(out, image)
        p, image, locked = sheet(source=173)
        out, info = pig.restore(p, image, locked)
        self.assertEqual(info['status'], 'no_evidence')
        np.testing.assert_array_equal(out, image)

    def test_invalid_images_and_masks_fail_before_writing(self):
        p, image, locked = sheet()
        cases = [
            (p, image[:-1], locked), (p, image.astype('f'), locked),
            (replace(p, candidate=image[..., :2]), image, locked),
            (replace(p, candidate=image.astype('f')), image, locked),
            (p, image, locked[1:]), (p, image, locked.astype(np.uint8)),
            (replace(p, lock=p.lock[:, 1:]), image, locked),
            (replace(p, lock=p.lock.astype(np.uint8)), image, locked),
        ]
        for q, layer, mask in cases:
            with self.assertRaises(ValueError):
                pig.restore(q, layer, mask)


if __name__ == '__main__':
    unittest.main()
