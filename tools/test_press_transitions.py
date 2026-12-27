"""Synthetic checks of directional exposure limits and local colour transitions."""

from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))

from mip import moss_light as ml, press_edges as pe, press_finish as pf, press_pigment as pig


def paper(tone=150, shape=(96, 144)):
    g = np.full(shape, tone, np.uint8)
    base = np.repeat(g[..., None], 3, 2)
    lock = np.zeros_like(g, bool)
    fabric = np.full_like(g, 10)
    p = pf.Page(
        g=g, context=base.copy(), candidate=base.copy(), precise=base.copy(),
        lock=lock, prior=fabric, mat=fabric.copy(), owners=np.zeros_like(g),
        claims=np.zeros_like(g), strength=None, portraits=[],
        layout=dict(panels=[dict(id='scene', rect=[0, 0, *shape[::-1]])]), reports={},
    )
    return p, base, lock.copy()


def diff(a, b):
    return np.any(a != b, axis=2)


def jump(a, b):
    return int(np.abs(a.astype(np.int16) - b).max())


def seams(gray, base, proposal):
    """Independently count *pixels* at either end of a new unsupported edge."""
    bad = np.zeros_like(gray, bool)
    for axis in (0, 1):
        def step(a):
            return np.abs(np.diff(a.astype(np.int16), axis=axis))
        edge = (step(gray) < 5) & (step(base).max(2) < 6) & (step(proposal).max(2) >= 12)
        if axis == 0:
            bad[:-1] |= edge
            bad[1:] |= edge
        else:
            bad[:, :-1] |= edge
            bad[:, 1:] |= edge
    return bad


class PressTransitionTest(unittest.TestCase):
    def tone(self, p, image, locked):
        proposed, info = pig.restore(p, image, locked)
        out, guard = pig.constrain(p, image, proposed, locked)
        self.assertGreater(info['changed'], 100)
        self.assertNotIn('declined', guard)
        self.assertGreater(int(diff(out, image).sum()), 100)
        self.assertFalse(seams(p.g, image, out).any())
        return out

    def blend(self, p, base, image, locked):
        prior = seams(p.g, base, image)
        copies = [a.copy() for a in (base, image, locked, p.g, p.context)]
        out, info = pig.blend_edges(p, base, image, locked)
        self.assertEqual(info['sites'], int(prior.sum()))
        self.assertEqual(info['changed'], int(diff(out, image).sum()))
        self.assertFalse(seams(p.g, base, out).any())
        self.assertEqual(info.get('remaining', 0), 0)
        self.assertEqual(out.shape, base.shape)
        self.assertEqual(out.dtype, base.dtype)
        hold = locked | ~diff(image, base)
        np.testing.assert_array_equal(out[hold], base[hold])
        if np.array_equal(ml.luma(image), ml.luma(base)):
            np.testing.assert_array_equal(ml.luma(out), ml.luma(base))
        for a, copy in zip((base, image, locked, p.g, p.context), copies):
            np.testing.assert_array_equal(a, copy)
        json.dumps(info, allow_nan=False)
        return out, info

    def test_only_the_brighter_side_can_use_the_full_paper_gap(self):
        p, image, locked = paper(215)
        image[:, :72] = [255, 233, 211]
        image[:, 72:] = [240, 218, 196]
        p.candidate[:] = [208, 186, 164]
        control = self.tone(p, image, locked)
        self.assertLess(jump(control[:, 71], control[:, 72]), 6)
        # One neutral column stops the left correction. The darker side may
        # only exceed it by the ordinary 3.25-level budget plus rounding.
        p.candidate[:, 70] = 190
        out = self.tone(p, image, locked)
        np.testing.assert_array_equal(out[:, 70], image[:, 70])
        gap = jump(image[:, 71], image[:, 72])
        self.assertLessEqual(jump(out[:, 71], out[:, 72]), gap + 4)

    def test_paper_cutoff_is_independent_of_reading_direction(self):
        p, image, locked = paper(211)
        p.g[:, 72:] = 210
        p.candidate[:] = [211, 189, 167]
        image[:, :72] = [255, 233, 211]
        image[:, 72:] = [225, 203, 181]
        direct = self.tone(p, image, locked)
        reverse = self.tone(replace(p, g=p.g[:, ::-1].copy()), image[:, ::-1].copy(), locked)
        np.testing.assert_array_equal(direct, reverse[:, ::-1])

    def test_a_single_tint_dot_has_no_preferred_axis(self):
        p, image, locked = paper(221, (97, 97))
        image[:] = 255
        p.candidate[:] = [115, 223, 255]
        p.candidate[48, 48] = [255, 180, 110]
        self.assertTrue(np.all(ml.luma(p.candidate) == 194))
        out = self.tone(p, image, locked)
        np.testing.assert_array_equal(out, out.swapaxes(0, 1))
        np.testing.assert_array_equal(out[47, 48], out[48, 47])

    def test_nearby_hues_stay_on_their_own_side_and_keep_luminance(self):
        p, base, locked = paper()
        image = base.copy()
        image[:, :72] = [195, 140, 84]
        image[:, 72:] = [105, 160, 216]
        np.testing.assert_array_equal(ml.luma(image), ml.luma(base))
        out, log = self.blend(p, base, image, locked)
        self.assertEqual(log['sites'], 2 * p.g.shape[0])
        self.assertGreater(log['changed'], 100)
        self.assertTrue(np.all(out[:, :72, 0] >= out[:, :72, 2]))
        self.assertTrue(np.all(out[:, 72:, 0] <= out[:, 72:, 2]))
        np.testing.assert_array_equal(out[:, :48], image[:, :48])
        np.testing.assert_array_equal(out[:, 96:], image[:, 96:])

    def test_disconnected_proposals_match_separate_passes(self):
        p, base, locked = paper(shape=(96, 192))
        parts = []
        combined = base.copy()
        for region, paint in ((np.s_[:, 25:65], [195, 140, 84]),
                              (np.s_[:, 115:162], [105, 160, 216])):
            image = base.copy()
            combined[region] = image[region] = paint
            out, info = self.blend(p, base, image, locked)
            self.assertGreater(info['changed'], 0)
            parts.append(out)
        both, _ = self.blend(p, base, combined, locked)
        np.testing.assert_array_equal(both[:, :96], parts[0][:, :96])
        np.testing.assert_array_equal(both[:, 96:], parts[1][:, 96:])
        np.testing.assert_array_equal(both[:, 40:48], combined[:, 40:48])
        np.testing.assert_array_equal(both[:, 134:140], combined[:, 134:140])

    def test_corner_transitions_do_not_wrap_onto_the_opposite_edge(self):
        for corner in (np.s_[:30, :40], np.s_[:30, -40:], np.s_[-30:, :40], np.s_[-30:, -40:]):
            with self.subTest(corner=corner):
                p, base, locked = paper()
                image = base.copy()
                image[corner] = [195, 140, 84]
                out, info = self.blend(p, base, image, locked)
                self.assertGreater(info['changed'], 0)
                np.testing.assert_array_equal(out[::95, ::143], image[::95, ::143])

    def test_existing_edges_in_scan_or_base_do_not_trigger_fading(self):
        for reason in ('scan', 'base'):
            with self.subTest(reason=reason):
                p, base, locked = paper()
                image = base.copy()
                image[:, 72:] = [195, 140, 84]
                if reason == 'scan':
                    p.g[:, 72:] = 175
                else:
                    base[:, 72:] = [143, 151, 164]
                out, log = self.blend(p, base, image, locked)
                self.assertEqual((log['sites'], log['changed']), (0, 0))
                np.testing.assert_array_equal(out, image)

    def test_luminance_pass_preserves_ink_and_reserved_text(self):
        p, base, locked = paper(180)
        for layer in (p.g, p.context, p.candidate, base):
            layer[:, 72] = 15
        locked[:, 72] = True
        locked[27:50, 45:61] = True
        image = base.copy()
        image[16:80, 31:113] = 160
        image[locked] = base[locked]
        out, info = self.blend(p, base, image, locked)
        self.assertGreater(info['changed'], 0)
        self.assertTrue(diff(out, base)[63, 94])
        self.assertFalse(pe.blocked(pe.geometry(p.g, p.context, base), ml.luma(out)).any())

    def test_interruption_midway_keeps_both_layers_intact(self):
        p, base, locked = paper(shape=(96, 192))
        image = base.copy()
        image[:, 25:65] = [195, 140, 84]
        image[:, 115:162] = [105, 160, 216]
        copies = [z.copy() for z in (base, image, locked)]
        for stop_at in (1, 2, 4):
            polls = iter([False] * (stop_at - 1) + [True])
            with self.assertRaises(InterruptedError):
                pig.blend_edges(p, base, image, locked, lambda: next(polls))
            for z, copy in zip((base, image, locked), copies):
                np.testing.assert_array_equal(z, copy)

    def test_strong_tint_cannot_move_a_seam_further_inside_the_surface(self):
        y, x = np.indices((96, 144))
        for mask in (x >= 72, x >= y + 24):
            with self.subTest(pixels=int(mask.sum())):
                p, base, locked = paper()
                image = base.copy()
                image[mask] = [255, 126, 0]
                np.testing.assert_array_equal(ml.luma(image), ml.luma(base))
                out, log = self.blend(p, base, image, locked)
                self.assertGreater(log['changed'], 0)
                self.assertEqual(log['remaining'], 0)
                # Check the whole ramp, including the end of the fade.
                for axis in (0, 1):
                    self.assertLess(int(np.abs(np.diff(out.astype('i2'), axis=axis)).max()), 12)
                np.testing.assert_array_equal(out[10, 125], image[10, 125])

    def test_transition_budget_includes_the_existing_five_level_step(self):
        p, base, locked = paper()
        base[:, 79:] = [150, 151, 145]
        image = base.copy()
        image[:, 72:] = [195, 140, 84]
        image[:, 79:] = [195, 141, 79]
        self.assertEqual(jump(base[:, 78], base[:, 79]), 5)
        self.assertEqual(jump(image[:, 78], image[:, 79]), 5)
        out, log = self.blend(p, base, image, locked)
        self.assertGreater(log['changed'], 0)
        self.assertLess(jump(out[:, 78], out[:, 79]), 12)
        np.testing.assert_array_equal(out[:, 110:], image[:, 110:])

    def test_nearby_fault_cannot_fade_a_correct_tint_across_ink(self):
        p, base, locked = paper()
        for layer in (p.g, p.context, p.candidate, base):
            layer[:, 72] = 15
        p.lock[:, 72] = locked[:, 72] = True
        image = base.copy()
        image[:, 73:] = [195, 140, 84]
        control, log = self.blend(p, base, image, locked)
        self.assertEqual(log['sites'], 0)
        image[:, 68] = [195, 140, 84]
        out, _ = self.blend(p, base, image, locked)
        self.assertTrue(diff(out, image)[:, 68].all())
        np.testing.assert_array_equal(out[:, 72:], control[:, 72:])

    def test_chroma_only_sites_keep_y_when_nearby_exposure_needs_projection(self):
        p, base, locked = paper(211)
        p.g[:, 72] = 167
        base[:] = 240
        base[:, 72] = 218
        p.context[:] = p.candidate[:] = base
        ref = pe.geometry(p.g, p.context, base)
        for damaged in (False, True):
            with self.subTest(damaged=damaged):
                image = base.copy()
                if damaged:
                    image[:, 70] = 220
                    image[:, 72] = [244, 211, 186]
                else:
                    image[:] = 221
                    image[:, 72] = 178
                    image[48, 72] = [244, 211, 186]
                same = ml.luma(image) == ml.luma(base)
                self.assertTrue(same[48, 72] and diff(image, base)[48, 72])
                self.assertEqual(bool(pe.blocked(ref, ml.luma(image)).any()), damaged)
                out, log = self.blend(p, base, image, locked)
                self.assertGreater(log['changed'], 0)
                np.testing.assert_array_equal(ml.luma(out)[same], ml.luma(base)[same])
                self.assertFalse(pe.blocked(ref, ml.luma(out)).any())
                panels = p.layout['panels']
                baseline = ml.inspect(p.g, p.context, base, p.lock, panels)
                pf.validate(p, baseline, panels, out, locked)


if __name__ == '__main__':
    unittest.main()
