# ruff: noqa: E402
"""Cropped geometry checks on synthetic pages with an in-memory RF-DETR double."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from mip import panel_evidence as evidence, scene_layout as layout


def canvas():
    g = np.arange(360 * 600, dtype=np.uint32).reshape(360, 600).astype("u1")
    return SimpleNamespace(
        g=g,
        layout=dict(
            panels=[
                dict(id="left", rect=[-3, 30, 225, 314]),
                dict(id="right", rect=[368, 22, 601, 323]),
            ]
        ),
    )


class Session:
    def __init__(self):
        self.tensors = []

    def run(self, names, feed):
        if names != ["dets", "labels"]:
            raise AssertionError(names)
        self.tensors.append(feed["input"])
        boxes = np.zeros((1, 300, 4), "f")
        logits = np.full((1, 300, 5), -16, "f")
        boxes[0, :3] = np.array(
            [[0.25, 0.25, 0.20, 0.25], [0.25, 0.25, 0.20, 0.25], [0.80, 0.60, 0.25, 0.25]]
        )
        # Class 3 is body. The second row is deliberately redundant.
        logits[0, 0, 3] = 3.0
        logits[0, 1, 3] = 1.0
        logits[0, 2, 2] = 2.0
        return boxes, logits


class Windows(unittest.TestCase):
    def test_long_panels_are_revisited_in_overlapping_views(self):
        for shape in ((273, 981), (993, 340)):
            h, w = shape
            page = np.ones(shape, bool)
            rows = [dict(rect=[0, 0, w, h])] * 2
            views = evidence.windows(rows, page)
            self.assertEqual(len(views), 2)
            counts = np.zeros(shape, "u1")
            for frame, (x, y, r, b) in views:
                self.assertEqual(frame, 0)
                counts[y:b, x:r] += 1
            self.assertEqual(counts.min(), 1)
            self.assertGreater((counts == 2).sum(), 0)

    def test_skip_identical_or_empty_whole_page(self):
        page = canvas()
        # A square full-page crop has the same RF-DETR input. Wide pages
        # are split into two informative windows by the preceding test.
        page.g = page.g[:, :360]
        req = np.zeros_like(page.g, bool)
        with patch.object(layout.back, "weights", side_effect=AssertionError):
            for on in (False, True):
                if on:
                    page.layout["panels"] = [dict(id="full", rect=[0, 0, 360, 360])]
                    req[:] = True
                data = evidence.inspect(ROOT, page, req, lambda: False)
                self.assertEqual(data["status"], "not-needed")
                self.assertFalse(data["views"] or data["proposals"])

    def test_volume_is_bounded_even_with_duplicate_panels(self):
        rows = [
            dict(rect=[i * 101, j * 101, i * 101 + 100, j * 101 + 100])
            for j in range(5)
            for i in range(6)
        ]
        zones = np.ones((504, 606), bool)
        areas = evidence.windows(rows * 12, zones)
        self.assertEqual(len(areas), evidence.MAX_VIEWS)
        self.assertEqual(len({tuple(z[1]) for z in areas}), len(areas))

    def test_real_decode_uses_one_session_and_preserves_source_coordinates(self):
        p = canvas()
        mask = np.ones_like(p.g, bool)
        p.g.setflags(write=False)
        net = Session()
        with (
            patch.object(layout.back, "weights", return_value={"layout": Path(__file__)}),
            patch.object(layout.pc, "detector", return_value=net) as ctor,
        ):
            result = evidence.inspect(ROOT, p, mask, lambda: False)
        ctor.assert_called_once()
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["scan"], sha256(p.g).hexdigest())
        self.assertEqual(result["model_sha256"], sha256(Path(__file__).read_bytes()).hexdigest())
        self.assertEqual(len(result["views"]), 2)
        self.assertEqual(len(result["proposals"]), 4)
        self.assertEqual(set(v["panel"] for v in result["views"]), {"left", "right"})
        for tensor in net.tensors:
            self.assertEqual(tensor.shape, (1, 3, 576, 576))
            self.assertEqual(tensor.dtype, np.float32)
        self.assertFalse(np.array_equal(*net.tensors))
        for row in result["proposals"]:
            view = result["views"][row["view"]]
            x, y, r, b = view["rect"]
            a, t, c, e = row["rect"]
            self.assertTrue(x <= a < c <= r and y <= t < e <= b)
            if view["panel"] == "right":
                self.assertGreaterEqual(a, 368)
        letters, figures = evidence.caution(p.g, result["proposals"])
        self.assertTrue(figures.any() and letters.any())
        self.assertFalse((figures & letters).any())
        self.assertFalse((figures | letters)[:, 288].any())

    def test_weights_change_during_inference_aborts_observation(self):
        p = canvas()
        with TemporaryDirectory() as root:
            file = Path(root) / "layout-shape"
            file.write_bytes(b"fixture")

            class Changing(Session):
                def run(self, names, feed):
                    with file.open("ab") as f:
                        f.write(b"x")
                    return super().run(names, feed)

            with (
                patch.object(layout.back, "weights", return_value={"layout": file}),
                patch.object(layout.pc, "detector", return_value=Changing()),
            ):
                with self.assertRaises(ValueError):
                    evidence.inspect(ROOT, p, np.ones_like(p.g, bool), lambda: False)

    def test_model_rejection_and_interruption_are_not_empty_detections(self):
        p = canvas()
        with patch.object(layout.back, "weights", side_effect=ValueError("incompatible")):
            with self.assertRaisesRegex(ValueError, "incompatible"):
                evidence.inspect(ROOT, p, np.ones_like(p.g, bool), lambda: False)
            with self.assertRaises(InterruptedError):
                evidence.inspect(ROOT, p, np.ones_like(p.g, bool), lambda: True)

    def test_no_invention_from_nonfinite_predictions(self):
        net = Session()
        a, b = net.run(["dets", "labels"], {"input": 0})
        b[0, 0, 3] = float("nan")
        with patch.object(net, "run", return_value=(a, b)):
            with self.assertRaises(ValueError):
                layout.predict(net, canvas().g)


if __name__ == "__main__":
    unittest.main()
