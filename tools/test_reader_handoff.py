# ruff: noqa: E402
"""Exercise the private consumer with a fully reconstructed synthetic reader reply."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import sys

import numpy as np
from PIL import Image
from hashlib import sha256

ROOT = Path(__file__).absolute().parents[1]
sys.path[:0] = [str(ROOT / "engine"), str(ROOT / "tools")]
import test_reader as fixture
from mip import press_dialogue as cue, press_review, reader_assets as files, reader_process


class Handoff(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "input").mkdir()
        (self.root / "models" / "reader").mkdir(parents=True)
        override = patch.object(files, "ROOT", self.root)
        override.start()
        self.addCleanup(override.stop)
        self.source = self.root / "input" / "plain.png"
        Image.new("L", fixture.SIZE, 244).save(self.source)
        key = sha256(self.source.read_bytes()).hexdigest()
        self.record = fixture.encode(
            fixture.response(key, fixture.proposal("ОН ПИСАЕТ?", fixture.BOX))
        )
        self.page = SimpleNamespace(
            g=np.full(fixture.SIZE[::-1], 244, "u1"),
            layout=fixture.layout(key),
            reports={"source": key},
        )
        self.job = dict(
            source=self.source,
            source_hash=key,
            config=dict(personal_guidance=False, light_proof=True),
        )
        self.args = (self.root, self.page, self.job, lambda: False)

    def test_allowed_and_reduced(self):
        with patch.object(reader_process, "run", return_value=self.record):
            item = press_review._dialogue(*self.args)
        self.assertEqual(item["status"], "ok")
        self.assertEqual(item["groups"], 1)
        self.assertEqual(item["signals"][0]["review_target"], "panel_geometry")
        self.assertFalse(item["allow_automatic_action"])
        self.assertNotIn(str(self.root), str(item))
        self.assertNotIn("ПИСАЕТ", str(item))

    def test_no_incorrect_mode(self):
        with patch.object(reader_process, "run") as worker:
            for cfg in (
                {},
                {"light_proof": True},
                dict(personal_guidance=True, light_proof=True),
                dict(personal_guidance=False, light_proof="true"),
            ):
                self.job.update(config=cfg)
                self.assertEqual(press_review._dialogue(*self.args)["status"], "disabled")
            worker.assert_not_called()

    def test_missing_and_stale(self):
        with patch.object(reader_process, "run") as worker:
            self.page.reports["source"] = "0" * 64
            self.assertEqual(cue.observe(*self.args)["status"], "invalid")
            self.page.reports["source"] = self.job["source_hash"]
            self.job.pop("source")
            self.assertEqual(cue.observe(*self.args)["status"], "unavailable")
            worker.assert_not_called()

    def test_failures_have_no_raw_text(self):
        with patch.object(cue.reader, "observe", side_effect=RuntimeError("PRIVATE")):
            item = press_review._dialogue(*self.args)
        self.assertFalse(item["signals"])
        self.assertNotIn("PRIVATE", str(item))
        self.assertEqual(item["status"], "unavailable")

    def test_grid_size_and_stamp(self):
        self.page.g = np.zeros((80, 120), "u1")
        with patch.object(reader_process, "run", return_value=self.record):
            item = press_review._dialogue(*self.args)
        self.assertEqual(item["status"], "invalid")
        self.assertFalse(item["signals"])

    def test_stop(self):
        with self.assertRaises(InterruptedError):
            press_review._dialogue(*self.args[:-1], lambda: True)

    def test_failed_or_missing_installs(self):
        with patch.object(
            cue.reader,
            "observe",
            return_value=dict(status="deferred", reason="timeout", signals=[1]),
        ):
            item = press_review._dialogue(*self.args)
        self.assertEqual(item["status"], "deferred")
        self.assertFalse(item["signals"])
        self.assertEqual(
            cue.observe(self.root / "elsewhere", *self.args[1:])["status"], "unavailable"
        )


if __name__ == "__main__":
    unittest.main()
