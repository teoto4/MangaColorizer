"""Synthetic, CPU-only checks for the scan lettering guard."""

import importlib.util
import json
from pathlib import Path
import unittest

import cv2
import numpy as np


_PATH = Path(__file__).resolve().parents[1] / "engine" / "mip" / "cloth_lettering.py"
_SPEC = importlib.util.spec_from_file_location("cloth_lettering", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
restore = _MODULE.restore


def _print(scan, text, x=26, y=94):
    layer = np.full_like(scan, 255)
    cv2.putText(layer, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.05, 17,
                2, cv2.LINE_AA)
    np.minimum(scan, layer, out=scan)
    l, t, w, h = cv2.boundingRect((layer < 255).astype(np.uint8))
    return [l - 2, t - 2, l + w + 2, t + h + 2]


def _render(scan):
    # Lighter ink and a slight paper tint, including at the antialiased edge.
    v = (65 + scan.astype(float) * 185 / 255).astype(np.uint8)
    return np.dstack((v, v + 2, v + 4))


class LetteringTests(unittest.TestCase):
    def setUp(self):
        self.scan = np.full((160, 440), 255, np.uint8)
        self.box = _print(self.scan, "MOSS")
        self.rgb = _render(self.scan)

    def check_result(self, scan, rgb, boxes, expected):
        before_scan, before_rgb = scan.copy(), rgb.copy()
        out, changed, notes = restore(scan, rgb, boxes)
        json.dumps(notes, allow_nan=False)
        np.testing.assert_array_equal(scan, before_scan)
        np.testing.assert_array_equal(rgb, before_rgb)
        self.assertEqual(changed.dtype, np.bool_)
        self.assertEqual(out.dtype, np.uint8)
        np.testing.assert_array_equal(out, expected)
        np.testing.assert_array_equal(changed, np.any(out != rgb, axis=2))
        self.assertEqual(notes["changed_pixels"], int(changed.sum()))
        self.assertEqual(notes["boxes"], notes["accepted"] + sum(notes["rejected"].values()))
        return out, notes

    def assert_untouched(self, scan, rgb, boxes):
        self.check_result(scan, rgb, boxes, rgb)

    def test_exact_print_and_antialias_preserve_tinted_paper(self):
        ink = self.scan < 255
        expected = self.rgb.copy()
        expected[ink] = self.scan[ink, None]
        result, notes = self.check_result(self.scan, self.rgb, [self.box], expected)
        self.assertEqual(notes["changed_boxes"], 1)
        self.assert_untouched(self.scan, result, [self.box])

    def test_only_confirmed_word_inside_balloon(self):
        ink = self.scan < 255
        _print(self.scan, "ALONE", 160)
        cv2.ellipse(self.scan, (156, 80), (149, 56), 0, 0, 360, 10, 4)
        cv2.line(self.scan, (320, 40), (350, 130), 8, 2)
        rgb = _render(self.scan)
        rgb[:, 310:] = (42, 16, 205)
        expected = rgb.copy()
        expected[ink] = self.scan[ink, None]
        self.check_result(self.scan, rgb, [self.box], expected)

    def test_line_and_duplicate_boxes_order_independent(self):
        second = _print(self.scan, "INK", 160)
        line = [self.box[0], self.box[1], second[2], second[3]]
        rgb = _render(self.scan)
        ink = self.scan < 255
        expected = rgb.copy()
        expected[ink] = self.scan[ink, None]
        self.check_result(self.scan, rgb, [line], expected)
        for boxes in ([line, self.box, second], [second, self.box, line, line]):
            self.check_result(self.scan, rgb, np.array(boxes, np.float32), expected)

    def test_reject_box_only_where_colour_is_present(self):
        first = self.scan < 255
        second = _print(self.scan, "INK", 160)
        rgb = _render(self.scan)
        rgb[(self.scan < 120) & ~first] = (95, 10, 5)
        expected = rgb.copy()
        expected[first] = self.scan[first, None]
        self.check_result(self.scan, rgb, [self.box, second], expected)

    def test_no_colour_in_ink_paper_or_outer_guard(self):
        l, t, _, _ = self.box
        y, x = np.argwhere(self.scan < 40)[0]
        for row, col in ((y, x), (t, l), (t - 1, l)):
            with self.subTest(row=row, col=col):
                rgb = self.rgb.copy()
                rgb[row, col] = (180, 90, 180)
                self.assert_untouched(self.scan, rgb, [self.box])

    def test_shadow_or_grey_substrate_on_either_side(self):
        scan = np.minimum(self.scan, 218)
        self.assert_untouched(scan, self.rgb, [self.box])
        self.assert_untouched(self.scan, np.minimum(self.rgb, 238), [self.box])

    def test_shifted_words_in_both_axes(self):
        for dy, dx in ((0, 1), (-1, 0), (2, 1), (0, -5)):
            with self.subTest(dx=dx, dy=dy):
                rgb = np.roll(self.rgb, (dy, dx), axis=(0, 1))
                self.assert_untouched(self.scan, rgb, [self.box])

    def test_shift_of_one_glyph_in_long_word(self):
        scan = np.full_like(self.scan, 255)
        box = _print(scan, "LETTERING")
        last = _print(scan, "T", 242)
        rgb = _render(scan)
        l, t, r, b = last
        rgb[t:b, l:r] = np.roll(rgb[t:b, l:r], 1, axis=1)
        box[2] = last[2]
        self.assert_untouched(scan, rgb, [box])

    def test_intersecting_art_and_interior_rule(self):
        l, t, r, b = self.box
        for start, end in (((l - 10, t), (r + 10, b)), ((l, t - 6), (r, t - 6))):
            with self.subTest(start=start):
                scan = self.scan.copy()
                cv2.line(scan, start, end, 10, 2)
                self.assert_untouched(scan, _render(scan), [[l - 2, t - 10, r + 2, b]])

    def test_added_ink_and_missing_render(self):
        rgb = self.rgb.copy()
        l, t, r, b = self.box
        rgb[t:b, (l + r) // 2] = 45
        self.assert_untouched(self.scan, rgb, [self.box])
        self.assert_untouched(self.scan, np.full_like(rgb, 255), [self.box])
        faint = 250 - (255 - self.rgb) // 10
        self.assert_untouched(self.scan, faint, [self.box])

    def test_stray_art_inside_loose_word_box(self):
        l, t, r, b = self.box
        box = [l - 5, t - 10, r + 28, b + 3]
        for mark in ("short_rule", "vertical_rule", "scratch", "ring", "dot"):
            with self.subTest(mark=mark):
                scan = self.scan.copy()
                if mark == "short_rule":
                    cv2.line(scan, (l, t - 5), (l + 12, t - 5), 0, 1)
                elif mark == "vertical_rule":
                    cv2.line(scan, (r + 11, t), (r + 11, b), 0, 1)
                elif mark == "scratch":
                    cv2.line(scan, (l + 3, t - 6), (l + 23, b - 7), 0, 1)
                elif mark == "ring":
                    cv2.circle(scan, (r + 12, b - 16), 10, 0, 1)
                else:
                    cv2.circle(scan, (r + 10, b - 11), 2, 0, -1)
                self.assert_untouched(scan, _render(scan), [box])

    def test_ambiguous_shape_and_clipped_word(self):
        scan = np.full_like(self.scan, 255)
        cv2.circle(scan, (65, 80), 12, 0, 2)
        self.assert_untouched(scan, _render(scan), [self.box])
        l, t, r, b = self.box
        self.assert_untouched(self.scan, self.rgb, [[l + 6, t, r, b]])

    def test_empty_invalid_or_outside_boxes(self):
        for boxes in (None, [], [None, [], [1, 2], [4, 5, np.nan, 60],
                                 [-10, 45, 122, 114], [0, 60, 160, 121],
                                 [5, 6, 5, 40], [13, 42, 480, 105]]):
            self.assert_untouched(self.scan, self.rgb, boxes)

    def test_invalid_images(self):
        for scan, rgb in ((self.scan.astype(float), self.rgb),
                          (self.scan, self.rgb[:, 1:]), (self.scan, self.scan)):
            with self.assertRaises(ValueError):
                restore(scan, rgb, [self.box])


if __name__ == "__main__":
    unittest.main()
