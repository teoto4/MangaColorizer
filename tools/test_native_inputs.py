"""Source pixel and placement checks, with no network or installed models required."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import book_pairs as bp
import ai_plan
import book_quality
import dialogue_detail
import manga_ai as ai
import scan_advice
import scan_regions
from test_manga_ai import answer, surface


def pattern(w, h):
    y, x = np.ogrid[:h, :w]
    grid = ((x * 193 + y * 137) % 256).astype("uint8")
    return Image.fromarray(np.stack([grid, 255 - grid, grid ^ 99], axis=-1))


class NativeAnalysis(unittest.TestCase):
    def assertPixels(self, actual, source):
        self.assertEqual((actual.size, actual.mode), (source.size, source.mode))
        self.assertEqual(bp.sha(actual.tobytes()), bp.sha(source.tobytes()))

    def test_all_providers_receive_native_pngs_without_exif(self):
        src = pattern(1353, 1921)
        src.info["comment"] = "private"
        restored = src.convert("L")
        restored.putpixel((1352, 1920), 255)
        cover = pattern(1753, 511)
        data = dict(order=[2, 9], images=["first", "copy", "cover"], restored_pages=[2])
        calls = []

        def check(folder, files, prompt, cfg):
            self.assertEqual(len(files), 3)
            for name, expected in zip(files, (src, restored, cover), strict=True):
                with Image.open(folder / name) as frame:
                    self.assertEqual(frame.format, "PNG")
                    self.assertFalse(frame.info)
                    self.assertPixels(frame, expected)
            calls.append(prompt)
            return dict(status="ok", reason="", summary="two", cast=[], continuity="")

        with patch.dict(ai.TRANSPORTS, dict.fromkeys(ai.LABELS, check), clear=True):
            for provider in ai.LABELS:
                ai.ask(provider, "overview", data, [src, restored, cover])
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(set(calls)), 1)
        self.assertNotIn("image_long_side", ai.settings())

    def test_misaligned_or_missing_companion_rejected_before_transport(self):
        full = pattern(333, 1763)
        wrong = pattern(333, 1762)
        with patch.dict(ai.TRANSPORTS, {"codex": self.fail}):
            with self.assertRaisesRegex(ValueError, "Размер"):
                ai.ask(
                    "codex", "page", dict(images=["scan", "restored"], restored_pages=[5]), [full, wrong]
                )
            with self.assertRaisesRegex(ValueError, "номеров"):
                ai.ask(
                    "codex",
                    "overview",
                    dict(order=[2, 5], images=["a", "b"], restored_pages=[5]),
                    [full, full],
                )

    def test_overview_keeps_pairs_together_even_for_sparse_selections(self):
        selected = [0, 2, 3, 7, 9, 10, 12]
        views = {"3": "a", "4": "b", "10": "c"}
        self.assertEqual(
            list(ai_plan.overview_groups(selected, 8, views)), [(0, [0, 2]), (2, [3, 7]), (4, [9, 10, 12])]
        )
        self.assertEqual(list(ai_plan.overview_groups(selected, 4)), [(0, selected[:4]), (4, selected[4:])])
        rows = [pattern(301 + i, 1705 + i) for i in range(4)]
        ref = rows[2].convert("L")
        prepared = {2: SimpleNamespace(record={"changed": 1}, comparison=lambda: (ref, []))}
        data = {}
        with patch.object(ai_plan, "source", side_effect=lambda row: row):
            frames = ai_plan.overview_images(rows, [0, 2, 3], data, prepared)
        self.assertEqual(data["restored_pages"], [3])
        self.assertEqual(len(data["images"]), 4)
        for frame, expected in zip(frames, [rows[0], rows[2], ref, rows[3]], strict=True):
            self.assertPixels(frame, expected)

    def test_target_neighbours_and_cover_keep_their_grids(self):
        pages = [pattern(320 + i, 1750 + i) for i in range(4)]
        rows = [dict(mode="preserve" if i == 0 else "native", pos=i) for i in range(4)]

        def receive(name, task, data, images):
            self.assertEqual(task, "page")
            for frame, i in zip(images, [2, 1, 3, 0], strict=True):
                self.assertPixels(frame, pages[i])
            payload, packed = scan_advice.attach(data, images, 3, images[0].convert("L"), [[0, 0, 50, 100]])
            self.assertEqual(payload["restored_pages"], [3])
            self.assertPixels(packed[0], pages[2])
            self.assertPixels(packed[1], pages[2].convert("L"))
            sheet = packed[2]
            for i, index in enumerate([1, 3, 0]):
                img = pages[index]
                x = (i % 2) * (sheet.width // 2) + (sheet.width // 2 - img.width) // 2
                y = (i // 2) * (sheet.height // 2) + 22
                self.assertPixels(sheet.crop((x, y, x + img.width, y + img.height)), img)
            return answer(surface())

        with patch.object(ai_plan, "source", side_effect=lambda row: pages[row["pos"]]):
            ai_plan.analyze(rows, 2, [0, 1, 2, 3], [], dict(pages=[]), "codex", ask=receive)

    def test_review_strip_keeps_full_colour_neighbours(self):
        with TemporaryDirectory() as work:
            folder = Path(work) / "Remake"
            folder.mkdir()
            pages = [pattern(379, 1893), pattern(510, 1701)]
            for i, frame in enumerate(pages):
                frame.save(folder / f"{i}.png")
            peers = [dict(name=str(i)) for i in range(2)]
            with patch.object(bp, "read_page", side_effect=peers):
                result = book_quality.strip(folder.parent, peers)
            self.assertEqual(result.size, (889, 1893))
            self.assertPixels(result.crop((0, 0, 379, 1893)), pages[0])
            self.assertPixels(result.crop((379, 0, 889, 1701)), pages[1])

    def test_dialogue_crops_are_pasted_not_scaled(self):
        page = pattern(1800, 1024)
        boxes = [(8, 8, 508, 528), (680, 70, 710, 90), (1024, 330, 1320, 470)]
        out, _ = dialogue_detail.sheet(page, boxes)
        self.assertPixels(out.crop((8, 12, 524, 548)), page.crop((0, 0, 516, 536)))
        x = 532 + (390 - 46) // 2
        y = (out.height - 36) // 2
        self.assertPixels(out.crop((x, y, x + 46, y + 36)), page.crop((672, 62, 718, 98)))


class NativeDetector(unittest.TestCase):
    def test_windows_keep_every_pixel_and_map_boxes_back(self):
        for w, h in [(1353, 1921), (585, 1777), (911, 813)]:
            with self.subTest(w=w, h=h):
                pixels = np.asarray(pattern(w, h).convert("L"))
                seen = np.zeros_like(pixels, dtype=bool)
                offsets = [(x, y) for y in scan_regions._starts(h) for x in scan_regions._starts(w)]
                remaining = iter(offsets)

                def run(_outputs, inputs):
                    x, y = next(remaining)
                    crop = pixels[y : y + 1024, x : x + 1024]
                    t, l, b, r = map(int, inputs["meta"][0, 7:11])
                    self.assertEqual(inputs["meta"][0, 11], 1)
                    actual = np.rint(inputs["image"][0, t:b, l:r, 0] + 123.7).astype("uint8")
                    np.testing.assert_array_equal(actual, crop)
                    seen[y : y + 1024, x : x + 1024] = True
                    return np.array(
                        [[[t / 1023, l / 1023, (b - 1) / 1023, (r - 1) / 1023, 1, 0.99]]]
                    ), np.ones((1, 1, 8, 8, 3), "f")

                session = SimpleNamespace(
                    run=run,
                    get_inputs=lambda: [SimpleNamespace(name=k) for k in ("image", "meta", "anchors")],
                )
                detections = list(scan_regions.predict(session, pixels))
                self.assertTrue(seen.all())
                self.assertEqual([(x, y) for _, x, y, _ in detections], offsets)
                for _, x, y, mask in detections:
                    self.assertEqual(mask.shape, pixels[y : y + 1024, x : x + 1024].shape)

    def test_reflected_grid_stays_registered_and_cannot_start_a_second_edit(self):
        gray = np.asarray(pattern(1401, 1753).convert("L"))
        snapshot = gray.copy()
        labels = np.zeros_like(gray)
        labels[1500:1530, 1150:1170] = 3
        labels[1500:1503, 1172:1177] = 1
        expected = labels.copy()
        expected[1503:1530, 1150:1180] = 3

        def second_pass(_session, image):
            self.assertEqual(image.shape, (1024, 1024))
            np.testing.assert_array_equal(image, gray[-1024:, -1024:][:, ::-1])
            candidate = np.ones((30, 30), bool)
            candidate[-3:, :] = False
            yield 2, 1401 - 1180, 1500 - (1753 - 1024), candidate[::-1]
            yield 2, 300, 200, np.ones((25, 25), bool)

        with (
            patch.object(scan_regions, "_detect_tile", side_effect=second_pass),
            patch.object(scan_regions, "has_grid", return_value=True),
        ):
            scan_regions._check_grid(None, gray, labels)
        np.testing.assert_array_equal(gray, snapshot)
        np.testing.assert_array_equal(labels, expected)

    def test_no_grid_does_not_invoke_another_detector(self):
        gray = np.zeros((1111, 1729), np.uint8)
        with (
            patch.object(scan_regions, "predict", return_value=[]),
            patch.object(scan_regions, "_detect_tile", side_effect=AssertionError),
        ):
            self.assertFalse(scan_regions.detect(None, gray).any())

    def test_ambiguous_isolated_ink_is_protected_but_uniform_bars_are_retained(self):
        labels = np.zeros((400, 420), np.uint8)
        labels[12:22, 7:85] = 2
        labels[150:160, 100:130] = 2
        labels[160:170, 128:163] = 2
        labels[305:320, 240:291] = 1
        gray = np.where(labels == 2, 0, 255).astype("uint8")
        expected = labels.copy()
        expected[150:170] = 0
        scan_regions._protect_ink(gray, labels)
        np.testing.assert_array_equal(labels, expected)

    def test_sparse_marks_retain_corners(self):
        mark = np.zeros((3401, 1935), np.uint8)
        mark[0, 0] = mark[-1, -1] = 1
        boxes = scan_advice.regions(mark)
        self.assertEqual(len(boxes), 2)
        self.assertEqual(boxes[0][:2], [0, 0])
        self.assertEqual(boxes[-1][2:], [1000, 1000])
