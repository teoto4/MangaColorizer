# ruff: noqa: E402
"""Small, deterministic counterexamples for the optional print proof."""

from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from mip import press_slope as slope, press_relief_guard as guard, moss_light as ml
from mip import press_pigment as pg, press_edges as pe


def live():
    return False


def fit(g, start, wanted):
    bound = slope.budget(g)
    weight = np.ones(g.size, "f")
    trial = wanted.copy(order="C")
    slope.soften(start, wanted, trial, weight, bound, live)
    slope.check(g, start, trial)
    return trial


class Slope(unittest.TestCase):
    def test_uniform_surface_adjusts_smoothly_on_both_axes(self):
        for axis in (0, 1):
            g = np.full((61, 93), 181, "u1")
            original = np.repeat(g[..., None], 3, 2)
            target = original.copy()
            np.swapaxes(target, axis, 0)[:30] -= 58
            pressure = target.copy()
            final = fit(g, original, target)
            self.assertTrue(np.array_equal(pressure, target))
            self.assertTrue(np.array_equal(final[:3, :3], target[:3, :3]))
            self.assertTrue(np.array_equal(final[target == original], original[target == original]))
            self.assertLessEqual(int(np.abs(np.diff(final.astype("i2"), axis=axis)).max()), 5)
            self.assertGreater(int(np.unique(final).size), 7)

    def test_budget_is_independent_of_printed_colour_and_row_wrap(self):
        g = np.full((33, 53), 178, "u1")
        old = np.repeat(g[..., None], 3, axis=2)
        target = old.copy()
        target[:, :, 2] -= np.arange(53, dtype="u1")[None, :] * 2
        # The last column and next first column are not neighbours.
        slope.check(g, old, target)
        self.assertTrue(np.array_equal(fit(g, old, target), target))
        limits = slope.budget(g)
        for i in (0, 1):
            self.assertEqual(int(limits[i][0]), 5)
            self.assertGreaterEqual(int(limits[i][-1]), 510)

    def test_channel_jump_does_not_authorize_another_colour(self):
        g = np.full((72, 72), 180, "u1")
        for b in (38, 39, 40):
            old = np.repeat(g[..., None], 3, 2)
            old[:, 36:] = (180, 172, 180 + b)
            want = old.copy()
            want[:, :36, :2] = (218, 161)
            want[:, 36:, :2] = (144, 191)
            self.assertTrue(np.array_equal(ml.luma(want), ml.luma(old)))
            final = fit(g, old, want)
            edge = cv2.absdiff(final[:, 35, :], final[:, 36, :])
            self.assertLessEqual(int(edge[:, 0].max()), 5)
            self.assertTrue((final[:, 0, 0] == 218).all())
            self.assertTrue((final[:, -1, 0] == 144).all())

    def test_taper_keeps_full_contrast_at_real_ink(self):
        g = np.full((35, 43), 218, "u1")
        g[:, 21] = 12
        old = np.repeat(g[..., None], 3, 2)
        proposal = old.copy()
        proposal[:, :21] = (113, 61, 24)
        self.assertTrue(np.array_equal(fit(g, old, proposal), proposal))

    def test_rotation_and_reflection_do_not_change_rounding_order(self):
        rng = np.random.default_rng(42)
        g = rng.integers(129, 201, (39, 63), dtype="u1")
        old = np.repeat(g[..., None], 3, 2)
        wanted = old.copy()
        wanted[4:29, 7:41] = (82, 166, 224)
        wanted[15:32, 41:58] = (156, 111, 85)
        abc = fit(g, old, wanted)
        for op in (np.fliplr, np.flipud, np.rot90):
            out = fit(*(op(item).copy() for item in (g, old, wanted)))
            self.assertTrue(np.array_equal(op(abc), out))

    def test_touched_wave_matches_a_new_full_check(self):
        g = np.full((60, 83), 160, "u1")
        old = np.repeat(g[..., None], 3, 2)
        wanted = np.full_like(old, 104)
        a = wanted.copy()
        strength = np.ones(g.size, "f")
        touched = np.array([0, 82, 83, 1451, g.size - 1])
        a.reshape(-1, 3)[touched] = old.reshape(-1, 3)[touched]
        strength[touched] = 0.0
        b = a.copy()
        limits = slope.budget(g)
        slope.soften(old, wanted, a, strength.copy(), limits, live, touched)
        slope.soften(old, wanted, b, strength, limits, live)
        self.assertTrue(np.array_equal(a, b))
        slope.check(g, old, a)

    def test_individually_legal_changes_can_fail_together(self):
        g = np.full((48, 51), 150, "u1")
        old = np.repeat(g[..., None], 3, 2)
        a = old.copy()
        a[:, :24, 0] -= 5
        b = a.copy()
        b[:, 24:, 0] += 5
        slope.check(g, old, a)
        slope.check(g, a, b)
        with self.assertRaises(ValueError):
            slope.check(g, old, b)
        slope.check(g, old, fit(g, old, b))

    def test_observed_soft_strokes_and_polarity_survive(self):
        g = np.full((96, 128), 222, "u1")
        g[16:82] = np.arange(96, 224, dtype="u1")
        g[47:50, 8:108] -= 20
        old = np.repeat(g[..., None], 3, 2)
        trial = old.copy()
        trial[17:81, 50:104] -= 55
        p = SimpleNamespace(g=g, context=old)
        lock = np.all(trial == old, axis=2)
        final, audit = guard.project(p, old, trial, old, lock, live)
        self.assertTrue(np.array_equal(final[lock], old[lock]))
        self.assertTrue(np.any(final != old))
        self.assertGreater(audit["full_checks"], 0)
        self.assertFalse(pg._seams(g, old, final).any())
        slope.check(g, old, final)
        y = ml.luma(final)
        self.assertFalse(pe.blocked(pe.geometry(g, old, old), y).any())
        for high, low, limit in guard.stroke_pairs(g, ml.luma(old), ~lock):
            self.assertTrue((y.ravel()[high] - y.ravel()[low] >= limit).all())

    def test_interruption_before_propagating_a_wave(self):
        g = np.full((48, 48), 173, "u1")
        original = np.repeat(g[..., None], 3, 2)
        trial = original.copy()
        trial[5:28, 7:22] -= 65
        with self.assertRaises(InterruptedError):
            slope.soften(
                original, trial, trial.copy(), np.ones(g.size, "f"), slope.budget(g), lambda: True
            )

    def test_existing_false_edges_can_shrink_but_cannot_reverse(self):
        g = np.full((44, 66), 196, "u1")
        old = np.full((*g.shape, 3), 168, "u1")
        old[:, 33:] = (230, 202, 162)
        repair = old.copy()
        repair[:, 33:] = (168, 168, 168)
        self.assertTrue(np.array_equal(fit(g, old, repair), repair))
        invalid = old.copy()
        invalid[:, 33:] = (95, 158, 168)
        with self.assertRaises(ValueError):
            slope.check(g, old, invalid)
        out = fit(g, old, invalid)
        self.assertGreaterEqual(int(out[6, 33, 0]), 163)

    def test_luma_is_checked_independently_of_rgb(self):
        g = np.full((36, 52), 180, "u1")
        old = np.full((*g.shape, 3), 180, "u1")
        old[:, 26:] = (230, 155, 180)
        flat = old.copy()
        flat[:, 26:] = (230, 180, 180)
        # G alone has less contrast. Combined Y would suddenly have more.
        self.assertEqual(int(ml.luma(old)[6, 25]), int(ml.luma(old)[6, 26]))
        with self.assertRaises(ValueError):
            slope.check(g, old, flat)
        result = fit(g, old, flat)
        self.assertLessEqual(int(ml.luma(result)[6, 26]), 185)

    def test_single_column_or_row_has_no_phantom_neighbours(self):
        for shape in ((1, 49), (39, 1), (1, 1)):
            scan = np.full(shape, 165, "u1")
            old = np.repeat(scan[..., None], 3, 2)
            result = fit(scan, old, old)
            self.assertTrue(np.array_equal(old, result))


if __name__ == "__main__":
    unittest.main()
