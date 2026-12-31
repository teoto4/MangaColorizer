"""Synthetic pages only. No weights, GPU, personal scans or remote advisers."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import book_pairs as bp
import ai_color
import book_quality
import moss_shelf as shelf
import scan_restore as restore
import scan_regions as regions


class RegionTest(unittest.TestCase):
    def test_partition(self):
        for h, w in ((1800, 1200), (1168, 410), (255, 262)):
            mask = np.zeros((h, w), np.uint8)
            mask[:, w // 2 :] = 1
            mask[-2:, :] = 1
            mask[:2, :2] = 1
            counts = np.zeros_like(mask)
            for rect, take in regions.windows(mask, 512):
                self.assertEqual(regions.pad(mask[rect], 512).shape, (512, 512))
                counts[rect] += take
            np.testing.assert_array_equal(mask, counts)

    def test_classification(self):
        gray = np.full((300, 320), 130, np.uint8)
        gray[5:20, 20:160] = 0
        gray[60:75, 40:180] = 255
        y, x = np.indices((100, 100))
        gray[110:210, 120:220] = ((x // 9 + y // 9) % 2) * 130 + 50
        bar = np.ones((15, 140), bool)
        grid = np.ones((100, 100), bool)
        m = regions.classify(
            gray, [(1, 20, 5, bar), (1, 40, 60, bar), (2, 120, 110, grid), (2, 0, 180, grid)]
        )
        self.assertEqual((m[8, 60], m[70, 100], m[145, 130], m[225, 30]), (2, 1, 3, 0))

    def test_routing(self):
        gray = np.full((256, 256), 180, np.uint8)
        marks = np.zeros_like(gray)
        for i in [1, 2, 3]:
            marks[i * 30 : i * 30 + 6, 10:190] = i

        def fake_moss(home, source, selected, target, notify):
            target[selected] = 75
            return 1

        with (
            patch.object(restore, "model_file"),
            patch.object(regions, "model"),
            patch.object(regions, "inpaint", return_value=np.full((512, 512), 90, np.uint8)),
            patch.object(restore, "moss_tiles", side_effect=fake_moss),
        ):
            for mode, black in (("auto", 90), ("moss-black", 75)):
                image, counts = restore.restore(None, gray, marks, mode, lambda *a: None)
                np.testing.assert_array_equal(image[marks == 0], gray[marks == 0])
                self.assertEqual((image[31, 12], image[61, 12], image[91, 12]), (90, black, 75))
                self.assertEqual(counts, dict(lama=1, moss=1))

    def test_no_detections(self):
        gray = np.zeros((300, 300), np.uint8)
        with (
            patch.object(restore, "moss_tiles", side_effect=AssertionError),
            patch.object(regions, "model", side_effect=AssertionError),
        ):
            a, c = restore.restore(None, gray, gray, "auto", None)
            self.assertEqual(c, dict(lama=0, moss=0))
            np.testing.assert_array_equal(a, gray)


class ShelfTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        for module in (bp, shelf):
            self.enterContext(patch.object(module, "ROOT", self.root))
        self.enterContext(patch.object(bp, "detector", return_value=None))
        self.enterContext(patch.object(bp.layout, "layout", return_value=([], [])))
        self.enterContext(patch.object(restore, "settings", return_value={}))
        (self.root / "engine").mkdir()
        (self.root / "engine/restore_moss.py").touch()
        self.src = self.root / "input/Sample"
        self.src.mkdir(parents=True)
        self.gray = np.full((512, 512), 183, np.uint8)
        self.gray[5:15, :] = 48
        self.gray[100:120, 60:230] = 0
        for i in (1, 2):
            Image.fromarray(self.gray).save(self.src / f"{i:02}.png")
        self.rows = bp.inventory(self.root / "input", "Sample")
        self.scan = self.rows[0]["scan"]
        self.base = bp.folder("Sample")
        path = self.root / "Logs/raw.png"
        path.parent.mkdir(exist_ok=True)
        Image.fromarray(np.repeat(self.gray[..., None], 3, axis=2)).save(path)
        self.raw = dict(file="Logs/raw.png", sha256=bp.digest(path))
        self.context = dict(prompt="blue sky", analysis=dict(status="ok"))
        self.enterContext(patch.object(restore, "model_file"))
        self.enterContext(patch.object(regions, "model"))
        self.predict = self.enterContext(
            patch.object(regions, "predict", return_value=[(1, 60, 100, np.ones((20, 170), bool))])
        )
        self.enterContext(patch.object(regions, "inpaint", return_value=np.full((512, 512), 155, np.uint8)))

        def fake_moss(home, gray, mask, target, notify):
            target[mask] = 140
            return 1

        self.enterContext(patch.object(restore, "moss_tiles", side_effect=fake_moss))

    def prepared(self):
        return restore.prepare(self.scan, "auto", lambda *a: None)

    def test_cache_integrity(self):
        info = self.prepared()
        self.assertEqual(info, self.prepared())
        self.predict.assert_called_once()
        (restore.folder(info["key"]) / "restored.png").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.prepared()

    def test_native_scan(self):
        job = self.root / "Logs/job"

        def worker(job, prepared, log):
            scan = job / "scans/001.png"
            with Image.open(scan) as im:
                self.assertEqual(im.size, (512, 512))
                self.assertEqual(im.getpixel((75, 111)), 155)
                self.assertEqual(im.getpixel((30, 80)), 183)
                self.assertEqual(im.info["MangaColorizer.restore"], prepared["restoration"])
            log.write_text("SCENE_PROBE " + "a" * 64 + "\n")

        ctx = dict(self.context, restoration=self.prepared())
        with (
            patch.object(ai_color.release, "worker", side_effect=worker),
            patch.object(ai_color.release, "verify", return_value=(self.root / self.raw["file"], self.raw)),
        ):
            self.assertEqual(ai_color.render_planned(job, self.rows[0], ctx), self.raw)

    def test_original_and_quality(self):
        ctx = dict(self.context, restoration=self.prepared())
        item = bp.publish(self.scan, self.raw, context=ctx)
        gray, *_ = book_quality.layers(self.base, item)
        self.assertEqual(gray[110, 130], 155)
        self.assertEqual(bp.digest(self.src / "01.png"), self.scan["sha256"])
        self.assertEqual(bp.read_page(self.base, "01"), item)
        bp.restored_path(self.base, "01", True).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            bp.read_page(self.base, "01")

    def test_single_repaint(self):
        saved = bp.publish(self.scan, self.raw, context=self.context)
        s = shelf.Session()
        key = s.choose("Sample")["key"]
        with self.assertRaises(ValueError):
            s.start(key, "alt-pair", [0, 1], restore="auto")
        with self.assertRaises(ValueError):
            s.start(key, "pair", [0], provider="local", restore="moss-black")
        with (
            patch.object(ai_color, "render_planned", return_value=self.raw) as render,
            patch.object(ai_color, "produce", side_effect=AssertionError("unexpected adviser")),
        ):
            for mode in ("auto", "moss-black"):
                s.start(key, "alt-pair", [0], restore=mode)
                s.worker.join(8)
                self.assertEqual(s.task["phase"], "done", s.task)
                key = s.choose("Sample")["key"]
                page = s.snapshot()["pages"][0]
                self.assertEqual(page["alt-restore"]["mode"], mode)
                for v in ["alt-pair", "alt-remake", "alt-restored", "alt-mask"]:
                    self.assertTrue(s.path(key, 0, v).is_file())
            self.assertEqual(render.call_count, 2)
            self.assertEqual(len(list((self.base / "Versions").glob("*/Original/*.png"))), 2)
        self.assertEqual(saved, bp.read_page(self.base, "01"))
        self.assertFalse((self.base / ".pages/02.json").exists())
        self.assertEqual(self.scan["sha256"], bp.digest(self.src / "01.png"))

    def test_preserve_and_refusal(self):
        bp.publish(self.scan, self.raw, context=self.context)
        bp.note_refusal(self.base, self.rows, 0)
        s = shelf.Session()
        key = s.choose("Sample")["key"]
        with self.assertRaises(ValueError):
            s.start(key, "alt-pair", [0], restore="auto")
        with self.assertRaises(ValueError):
            bp.repaint(self.base, self.rows[0], "auto", lambda *a: None)
        self.assertFalse(bp.can_repaint(dict(context=self.context, cover=True)))
        self.assertFalse(bp.can_repaint(dict(context={"prompt": "x"})))
        self.predict.assert_not_called()


if __name__ == "__main__":
    unittest.main()
