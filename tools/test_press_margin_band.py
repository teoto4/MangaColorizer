"""Synthetic checks for the caption reserve and the surrounding colour ramp."""

import heapq
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ENGINE = Path(__file__).resolve().parents[1] / 'engine'
if ENGINE.is_dir():
    sys.path.insert(0, str(ENGINE))

from mip import press_margin_band as band


def sheet(shape=(33, 59), boundary=17):
    g = np.full(shape, 146, np.uint8)
    old = np.full((*shape, 3), [138, 146, 154], np.uint8)
    page = SimpleNamespace(g=g, candidate=old, lock=np.zeros(shape, bool))
    text = np.zeros(shape, bool)
    text[:, :boundary] = True
    painted = old.copy()
    painted[~text] = [182, 124, 165]
    return page, painted, text


def shortest_paths(g, rgb, seeds, radius):
    """Scalar Dijkstra oracle with explicit bounds, independent of flattened indices."""
    h, w = g.shape
    distance = np.full(g.shape, np.inf)
    distance[seeds] = 0.0
    queue = [(0.0, y, x) for y, x in zip(*np.nonzero(seeds))]
    heapq.heapify(queue)
    while queue:
        value, y, x = heapq.heappop(queue)
        if value > distance[y, x]:
            continue
        for i, j in ((y + 1, x), (y - 1, x), (y, x - 1), (y, x + 1)):
            if not (0 <= i < h and 0 <= j < w):
                continue
            gray = abs(int(g[i, j]) - int(g[y, x]))
            colour = max(abs(int(a) - int(b)) for a, b in zip(rgb[i, j], rgb[y, x]))
            cost = 1.0 + 0.43 * max(0, gray - 2, colour - 2)
            if value + cost <= radius and value + cost < distance[i, j]:
                distance[i, j] = value + cost
                heapq.heappush(queue, (distance[i, j], i, j))
    return distance


class CaptionMargin(unittest.TestCase):
    def test_smooths_the_added_step_without_diffusing_source_colour(self):
        page, painted, text = sheet()
        painted[::2, 17:] = [117, 146, 192]
        before = painted.copy()
        old = page.candidate.copy()
        result, stats = band.caption_margin(page, painted, text)
        touched = np.any(result != before, axis=2)
        self.assertGreater(int(touched.sum()), 100)
        self.assertEqual(stats['changed'], int(touched.sum()))
        self.assertEqual(stats['anchors'], len(text))
        np.testing.assert_array_equal(result[text], before[text])
        np.testing.assert_array_equal(result[:, 29:], before[:, 29:])
        self.assertTrue(np.all(result >= np.minimum(old, before)))
        self.assertTrue(np.all(result <= np.maximum(old, before)))
        delta = np.max(np.abs(result.astype(np.int16) - old), axis=2)
        self.assertTrue(np.all(np.diff(delta[:, 16:30], axis=1) >= 0))
        self.assertLessEqual(int(np.max(np.diff(delta[:, 16:24], axis=1))), 4)
        np.testing.assert_array_equal(page.candidate, old)
        np.testing.assert_array_equal(painted, before)

    def test_rectangle_counts_each_inside_corner_once(self):
        page, painted, text = sheet(boundary=0)
        text[8:23, 9:29] = True
        painted[text] = page.candidate[text]
        result, stats = band.caption_margin(page, painted, text)
        self.assertEqual(stats['anchors'], 2 * (15 + 20) - 4)
        delta = np.max(np.abs(result.astype(np.int16) - page.candidate), axis=2)
        self.assertLessEqual(int(delta[7:24, 8:30].max()), 7)
        self.assertLessEqual(int(delta[7, 9:29].max()), 4)
        self.assertFalse(np.any(result[text] != painted[text]))

    def test_ink_or_an_existing_rgb_edge_stops_the_band(self):
        for source in ('g', 'candidate'):
            with self.subTest(source=source):
                page, painted, text = sheet()
                getattr(page, source)[:, 22] = 15
                page.lock[:, 22] = True
                page.lock[8:12, 17:21] = True
                painted[:, 22] = 15
                painted[8:12, 17:21] = [12, 43, 74]
                result, stats = band.caption_margin(page, painted, text)
                self.assertGreater(stats['changed'], 0)
                np.testing.assert_array_equal(result[page.lock], painted[page.lock])
                np.testing.assert_array_equal(result[:, 23:], painted[:, 23:])
                self.assertLess(int(result[0, 17, 0]), int(painted[0, 17, 0]))

    def test_seed_thresholds_use_the_original_gray_and_rgb_contrast(self):
        for source, contrast, extra, expected in (
            ('g', 0, 3, False), ('g', 0, 4, True),
            ('g', 19, 4, True), ('g', 20, 40, False),
            ('candidate', 19, 3, False), ('candidate', 20, 40, False),
        ):
            with self.subTest(source=source, contrast=contrast, extra=extra):
                page, painted, text = sheet()
                getattr(page, source)[:, 17:] -= contrast
                painted[:] = page.candidate[:, :1]
                painted[:, 17:, 2] -= contrast + extra
                result, stats = band.caption_margin(page, painted, text)
                self.assertEqual(stats['anchors'], len(text) if expected else 0)
                if not expected:
                    np.testing.assert_array_equal(result, painted)
                    self.assertEqual(stats['changed'], 0)

    def test_shortest_paths_match_bounded_grid_including_row_ends(self):
        rng = np.random.default_rng(413)
        g = rng.integers(134, 142, size=(11, 23), dtype=np.uint8)
        rgb = rng.integers(71, 80, size=(*g.shape, 3), dtype=np.uint8)
        g[1:9, 6] = 10
        rgb[7, 11:17, 0] = 240
        seeds = np.zeros_like(g, bool)
        seeds[0, 0] = seeds[-1, -1] = seeds[5, 10] = True
        expected = shortest_paths(g, rgb, seeds, 11)
        actual = band.gate_curve(g, rgb, seeds, 11, lambda: False)
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
        self.assertTrue(np.isinf(actual[0, -1]))
        self.assertTrue(np.isinf(actual[-1, 0]))

    def test_no_boundary_or_tiny_image(self):
        for shape, boundary in (((17, 21), 0), ((17, 21), 21), ((2, 19), 4)):
            with self.subTest(shape=shape, boundary=boundary):
                page, painted, text = sheet(shape, boundary)
                result, stats = band.caption_margin(page, painted, text)
                np.testing.assert_array_equal(result, painted)
                self.assertEqual(stats, dict(anchors=0, changed=0))

    def test_rejects_mismatched_images_and_mask_types(self):
        page, painted, text = sheet()
        for image, mask in (
            (painted[:-1], text), (painted.astype(np.float32), text),
            (painted, text[:, :-1]), (painted, text.astype(np.uint8)),
        ):
            with self.subTest(image=image.shape, mask=mask.shape, dtype=mask.dtype):
                with self.assertRaises(ValueError):
                    band.caption_margin(page, image, mask)

    def test_interrupt_leaves_input_unchanged(self):
        page, painted, text = sheet()
        before = painted.copy()
        with self.assertRaises(InterruptedError):
            band.caption_margin(page, painted, text, lambda: True)
        np.testing.assert_array_equal(painted, before)


if __name__ == '__main__':
    unittest.main()
