# ruff: noqa: E402
"""Synthetic print details. No calibrated coordinates or external images."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "engine")]
from mip import (
    press_inlay as inlay,
    press_exposure as exposure,
    moss_light as ml,
    press_chroma as color,
    press_atelier,
)


def rotate(angle, height, width=8, tone=174, breaks=0, target="trim", jitter=0, arc=0):
    scale = height / 380
    y, x = (np.indices((height, height), dtype="f") - height / 2) / scale
    rad = angle * np.pi / 180.0
    u = np.cos(rad) * x + np.sin(rad) * y
    v = -np.sin(rad) * x + np.cos(rad) * y + arc * (u / 95) ** 2
    g = np.full(x.shape, tone, dtype="u1")
    if target == "one":
        g[v < 0] = 246
    if target == "mismatch":
        g[v < 0] = 75
    if target == "plain":
        g[:] = 255
    if target == "ink":
        g[:] = 10
    on = (np.abs(u) < 92) & (np.abs(v) < width / 2)
    if target != "shine":
        mark = (np.abs(u) < 94) & (np.abs(v) < width / 2 + 2)
        if breaks:
            mark[(np.abs(u - 17) < breaks) & (v > 0)] = False
        g[mark] = 21
    g[on] = 251
    if target == "flat":
        g[on] = 221
    if jitter:
        g = np.clip(
            g.astype("f") + np.random.default_rng(591).normal(size=g.shape) * jitter, 0, 255
        ).astype("u1")
    a = np.full(g.shape + (3,), 155, dtype="u1")
    a[on] = [233, 235, 248]
    if target == "red":
        a[on] = [255, 160, 119]
    if target == "dark":
        a[on] = [117, 130, 142]
    changed = np.ones_like(g, bool)
    changed[g < 140] = False
    return g, a, changed, on


class InlayTests(unittest.TestCase):
    def test_scale_and_angle(self):
        for angle in range(0, 180, 15):
            for height, width in [(245, 5), (370, 9), (570, 8), (380, 13), (612, 5)]:
                with self.subTest(angle=angle, height=height, width=width):
                    g, a, move, trim = rotate(angle, height, width)
                    reserve, marks = inlay.printed(g, a, move)
                    self.assertTrue(np.array_equal(trim, reserve))
                    self.assertEqual(len(marks), 1)
                    self.assertEqual(marks[0]["hits"], int(trim.sum()))

    def test_marks_or_local_shine_do_not_define_trim(self):
        for role in ("one", "plain", "shine", "ink", "flat", "mismatch", "red", "dark"):
            for angle in (30, 60, 90, 135, 165):
                with self.subTest(role=role, angle=angle):
                    g, a, move, _ = rotate(angle, 365, 7, target=role)
                    reserve, marks = inlay.printed(g, a, move)
                    self.assertFalse(reserve.any())
                    self.assertFalse(marks)

    def test_gap_in_one_edge_does_not_drop_the_whole_mark(self):
        for angle in (15, 35, 90, 125):
            g, a, move, trim = rotate(angle, 365, 7, breaks=6)
            reserve, marks = inlay.printed(g, a, move)
            self.assertTrue(np.array_equal(trim, reserve))
            self.assertEqual(len(marks), 1)

    def test_curve_and_scan_noise(self):
        for options in [dict(jitter=6), dict(arc=18), dict(arc=31)]:
            for angle in (0, 15, 30, 120):
                g, a, move, trim = rotate(angle, 365, 7, **options)
                reserve, marks = inlay.printed(g, a, move)
                self.assertGreater((trim & reserve).sum() / trim.sum(), 0.99)
                self.assertFalse((reserve & ~trim).any())

    def test_partial_proposal_and_immutable_inputs(self):
        g, a, move, trim = rotate(105, 355, 8)
        move[:] = False
        ans, proof = inlay.printed(g, a, move)
        self.assertFalse(ans.any())
        self.assertFalse(proof)
        move[trim] = True
        move[:170] = False
        for array in (g, a, move):
            array.setflags(write=False)
        reserve, marks = inlay.printed(g, a, move)
        self.assertTrue(np.array_equal(trim, reserve))
        self.assertEqual(marks[0]["hits"], int(move.sum()))
        self.assertLess(marks[0]["hits"], int(trim.sum()))

    def test_cancel_and_receipt(self):
        g, a, m, t = rotate(65, 345, 6)
        with self.assertRaises(InterruptedError):
            inlay.printed(g, a, m, lambda: True)
        self.assertIn(inlay, press_atelier.Atelier.modules)

    def test_no_read_through_opposite_page_boundary(self):
        g, a, m, _ = rotate(0, 370, 9)
        g = np.roll(g, -185, axis=0)
        a = np.roll(a, -185, axis=0)
        m = np.roll(m, -185, axis=0)
        held, votes = inlay.printed(g, a, m)
        self.assertFalse(held.any())
        self.assertFalse(votes)


class HueTests(unittest.TestCase):
    def setUp(self):
        self.white = np.full((28, 32, 3), 235, "u1")
        self.p = SimpleNamespace(context=self.white.copy(), precise=self.white.copy())
        self.blue = np.full_like(self.white, (117, 155, 222))
        self.idx = np.where(self.white[:, :, 0] > 128)
        self.valid = np.ones(len(self.idx[0]), bool)
        self.axis = exposure.unit(np.median(color.lab(self.blue[self.idx])[:, 1:], 0))

    def support(self, secondary=None, prior=10, proposed=14):
        return exposure.dye_support(
            self.p, secondary, self.idx, self.valid, self.axis, prior, proposed, 0.99, 0.99
        )

    def test_no_single_draft_justification_for_weak_tint(self):
        self.assertEqual(self.support(), 0)
        self.assertEqual(self.support(self.white), 0)
        warm = np.full_like(self.white, (239, 119, 53))
        self.assertEqual(self.support(warm), 0)
        self.p.precise[:] = warm
        self.p.context[:] = warm
        self.assertEqual(self.support(), 0)

    def test_supported_and_saturated_colour(self):
        self.assertGreater(self.support(self.blue), 0.96)
        self.p.context[:] = self.blue
        self.assertGreater(self.support(), 0.96)
        self.p.context[:] = self.white
        self.assertGreater(self.support(None, 34, 41), 0.96)

    def test_partial_sample_cannot_assert_a_whole_material(self):
        cue = self.white.copy()
        cue[:4] = self.blue[:4]
        self.assertEqual(self.support(cue), 0)
        self.valid[: 4 * 32] = False
        self.assertEqual(self.support(cue), 0)
        cue[4:] = self.blue[4:]
        self.assertGreater(self.support(cue), 0.96)

    def test_colour_decision_and_luminance_are_independent(self):
        rgb = np.array([[172, 192, 209], [166, 169, 189], [173, 192, 220]], "u1")
        level = ml.luma(rgb[None])[0]
        ink = color.lab(rgb)[:, 1:]
        sat = color.norm(ink)
        factor = np.ones(3, "f")
        delta = np.array([19, 40, 43], "f")
        out = []
        for support in (0.0, 1.0):
            a = exposure.pigment(
                rgb,
                level,
                delta,
                ink,
                sat,
                factor,
                False,
                self.axis,
                self.axis,
                18.0,
                33.0,
                72.0,
                0.99,
                0.99,
                support,
            )
            self.assertTrue(np.array_equal(ml.luma(a[None])[0], level - delta))
            out.append(color.lab(a)[:, 1:])
        self.assertLess(color.norm(out[0] - ink).max(), 1.1)
        self.assertGreater(color.norm(out[1]).mean(), sat.mean() + 3.0)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    unittest.main()
