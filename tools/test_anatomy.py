"""Offline contracts for the point tool. Real annotated clicks use benchmark_anatomy.py."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from mip import anatomy as part
import object_mask as om


class TestParts(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((120, 160), 175, np.uint8)
        self.blocked = np.zeros_like(self.gray, bool)
        self.mask = self.blocked.copy()
        self.mask[40:70, 50:90] = True
        self.box = [0, 0, 160, 120]
        self.actor = dict(face=[8, 8, 25, 30], rect=[5, 5, 110, 110],
                          card=dict(key="C1", skin="кремовая"))
        self.job = dict(chapter=dict(guide=dict(cast=[self.actor]),
                                     rects=[self.actor["rect"], [0, 0, 140, 115]]),
                        _labels=np.full_like(self.gray, 3))

    def test_keywords(self):
        for text, kind in [("кожа руки", "skin"), ("ноготь", "nail"), ("ногти", "nail"),
                           ("сосок", "detail"), ("ареола", "detail"), ("палец", "finger"),
                           ("кисть", "hand"), ("рукав", None), ("кожаный ремень", None)]:
            self.assertEqual(part.profile(text), kind)
            if kind:
                self.assertEqual(om.kind(text), 1)
        self.assertEqual(om.kind("Белая майка"), 3)

    def test_independent_scales(self):
        rows = [(0, .8, self.mask), (0, .7, self.mask)]
        self.assertIsNone(part.consensus(rows, "skin"))
        large = np.ones_like(self.mask)
        rows.extend([(1, .6, self.mask), (2, .99, large)])
        chosen, votes = part.consensus(rows, "skin")
        self.assertEqual(votes, 2)
        np.testing.assert_array_equal(chosen, self.mask)

    def test_owner(self):
        self.assertIs(part.owner(self.job, (60, 55), self.box), self.actor)
        self.job["chapter"]["guide"]["cast"].append(dict(
            face=[90, 20, 107, 40], rect=self.box, card=dict(key="C2")))
        self.assertIsNone(part.owner(self.job, (60, 55), self.box))

    def test_stroke_and_holes(self):
        self.blocked[:, 69] = True
        self.mask[51:53, 56:58] = False
        m = part.refine(self.gray, self.mask, self.blocked, (60, 55), "skin")
        self.assertFalse(m[:, 69].any())
        self.assertTrue(m[52, 57] and m[52, 77])
        self.assertFalse(m[10, 10])

    def test_enclosed_colour(self):
        rgb = np.full((*self.gray.shape, 3), [12, 144, 221], np.uint8)
        np.testing.assert_array_equal(part.recover_cast(self.gray, rgb, self.mask, self.blocked), self.mask)
        self.gray[39:71, 49:97] = 0
        self.gray[40:70, 50:96] = 195
        out = part.recover_cast(self.gray, rgb, self.mask, self.blocked)
        self.assertTrue(out[54, 94])
        self.assertFalse(out[54, 97])

    def test_point_card_and_exact(self):
        rgb = np.full((*self.gray.shape, 3), [100, 145, 210], np.uint8)
        dot = self.blocked.copy()
        dot[52:59, 57:64] = True
        def fix(**kw):
            return om.contextual(self.gray, rgb, dot, [self.box], self.job, kw, self.blocked)
        with patch.object(part, "select", return_value=(self.mask, dict(profile="skin", actor="C1"))) as select:
            result, mask, meta = fix(material="skin", expand=True, mode="auto")
            self.assertEqual(meta["donor"], "card")
            np.testing.assert_array_equal(mask, self.mask)
            np.testing.assert_array_equal(result[~mask], rgb[~mask])
            _, exact, _ = fix(material="skin", expand=False, mode="color", color="#ffd8ba")
            np.testing.assert_array_equal(exact, dot)
            select.assert_called_once()

    def test_detail_abstains(self):
        rgb = np.repeat(self.gray[:, :, None], 3, axis=2)
        with patch.object(part, "select", return_value=None), self.assertRaisesRegex(ValueError, "неоднозначна"):
            om.contextual(self.gray, rgb, self.mask, [self.box], self.job,
                          dict(material="ноготь", expand=True, mode="auto"), self.blocked)


if __name__ == "__main__":
    unittest.main(verbosity=2)
