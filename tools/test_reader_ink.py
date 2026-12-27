# ruff: noqa: E402
"""Small geometric checks for detached endings in anti-aliased dialogue."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from mip import reader_ink as ink

B = [32, 32, 97, 58]


def letters():
    g = np.full((99, 130), 255, "u1")
    for x in (32, 55, 78):
        g[32:58, x : x + 6] = 0
        g[32:37, x : x + 19] = 0
        g[46:51, x : x + 16] = 0
    return g


class Halo(unittest.TestCase):
    def test_one_antialias_pixel_may_touch_each_stem(self):
        for turn in range(4):
            g = letters()
            g[32:58, 31] = 159
            img = np.ascontiguousarray(np.rot90(g, turn))
            x, y, r, b = B
            shape = g.shape
            for _ in range(turn):
                x, y, r, b = y, shape[1] - r, b, shape[1] - x
                shape = shape[::-1]
            self.assertGreaterEqual(ink._halo(img, [x, y, r, b]), 0.80)

    def test_neighbouring_ink_and_detached_grey_never_grant_a_margin(self):
        for level, pad, side in [(134, 1, 0), (155, 2, 0), (170, 1, 1)]:
            g = letters()
            g[32:58, 32 - pad] = level
            if side:
                g[42, 32] = 255
            self.assertLess(ink._halo(g, B), 0.8)

    def test_short_supported_ending_survives_detection(self):
        grey = letters()
        grey[32:58, 31] = 159
        with patch.object(ink, "check", return_value=None):
            proposals = ink.detect(grey)
        self.assertIn(B, [p["box"] for p in proposals])
        self.assertTrue(any(p["method"] == "halo" and p["box"] == B for p in proposals))

    def test_touching_a_page_edge_is_still_unsupported(self):
        g = letters()
        self.assertEqual(ink._halo(g[:, 32:], [0, 32, 65, 58]), 0.0)


if __name__ == "__main__":
    unittest.main()
