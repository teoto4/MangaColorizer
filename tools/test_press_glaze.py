# ruff: noqa: E402
"""Pure synthetic coverage for the dialogue / geometry / colour separation."""

from hashlib import sha256
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import cv2

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from mip import press_panel_link as link, press_glaze as ink, reader, reader_evidence as rules
from mip import reader_process, press_stream_rims as shape, press_streak as streak
from mip import press_stream_film as film, press_stream_sam as sam, press_slope, press_atelier


def idle():
    return False


def panels():
    digest = sha256(b"synthetic drawing").hexdigest()
    rows = []
    for i, area in enumerate(([120, 0, 240, 160], [0, 0, 120, 160]), 1):
        key = "p-" + rules._fingerprint([digest, area])[:20]
        rows.append(dict(rect=area, method="rf-detr", score=0.90, id=key, reading_order=i))
    layout = dict(source=digest, version="scene-layout-1", panels=rows)
    g = np.full((160, 240), 160, "u1")
    g[:60] = 77
    g[:, 122:] += 2
    m = np.where(g < 100, 3, 1).astype("u1")
    z = np.zeros_like(g)
    page = SimpleNamespace(
        g=g,
        lock=z.astype(bool),
        prior=m,
        mat=m.copy(),
        owners=z,
        claims=z.copy(),
        reports=dict(source=digest),
        layout=layout,
        captions=(),
    )
    sig = dict(
        kind="material",
        status="hypothesis",
        concept="urine",
        source_sha256=digest,
        allow_automatic_action=False,
        panel_match="unique_overlap",
        polarity="positive",
        region=None,
        scope="present",
        basis="action",
        panel=rows[1]["id"],
        speech_act="question",
        direct_form="action_question",
        geometry_review=True,
        review_target="panel_geometry",
        panel_query=False,
        trigger_lines=["l004"],
        trigger_support=["eslav", "windows"],
        group=2,
        flags=["question", "outside_literal_phrases"],
    )
    geo = rules.geometry(layout, digest, [240, 160])
    report = dict(
        status="ok",
        worker_sha256=reader_process.WORKER_SHA,
        version=reader.VERSION,
        allow_automatic_action=False,
        source_sha256=digest,
        geometry_sha256=rules._fingerprint(geo),
        signals=[sig],
        size=[240, 160],
        objections=[],
    )
    rgb = np.zeros(g.shape + (3,), "u1")
    rgb[m == 3] = [37, 53, 85]
    rgb[m == 1] = [217, 169, 155]
    return page, report, rgb


def one(g, side, stop):
    m = np.zeros_like(g)
    if g[-1, -1] == 162:
        m[84:116, 68:95] = 210
    return ([dict(confidence=m)] if m.any() else []), {}


class Link(unittest.TestCase):
    def setUp(self):
        self.p, self.r, self.rgb = panels()
        self.s = self.r["signals"][0]

    def check(self, found, why=None, hook=one):
        hit, log = link.correspond(self.p, self.r, self.rgb, hook, idle)
        self.assertEqual(hit is not None, found, log)
        if why:
            self.assertEqual(log["reason"], why, log)
        return log

    def test_exact_neighbor(self):
        item = self.check(True, "previous")
        self.assertIsNone(item["identity"])
        self.assertNotEqual(item["source"], item["target"])
        self.assertTrue(item["continuity"]["matched"])

    def test_same_frame_is_independent(self):
        self.s["panel"] = self.p.layout["panels"][0]["id"]
        self.check(True, "within")

    def test_no_shape_and_duplicate(self):
        self.check(False, "shape-not-found", lambda *_: ([], {}))
        self.check(False, "competing-shapes", lambda g, *_: ([dict(confidence=g)], {}))

    def test_shape_does_not_depend_on_balloon_position(self):
        self.s["text_rect"] = [1, 4, 27, 17]
        a = self.check(True)
        self.s["text_rect"] = [80, 125, 94, 156]
        self.assertEqual(a, self.check(True))

    def test_incomplete_or_unbound(self):
        for key, value in dict(
            version="stale",
            worker_sha256="",
            source_sha256="wrong",
            size=[160, 240],
            geometry_sha256="0",
            allow_automatic_action=True,
        ).items():
            with patch.dict(self.r, {key: value}):
                self.check(False, "stale-reading")
        for key, value in dict(
            polarity="negative",
            scope="future",
            panel_match="unknown",
            status="fact",
            source_sha256="older",
            region=[3, 4],
            allow_automatic_action=True,
            speech_act="reported",
            basis="past_action",
            review_target="original_letters",
            flags=["weak_ocr"],
            trigger_support=["windows"],
            geometry_review=False,
        ).items():
            with patch.dict(self.s, {key: value}):
                self.check(False)

    def test_conflicting_reading(self):
        self.r["signals"].append(dict(self.s, concept="water"))
        self.check(False, "ambiguous-dialogue")

    def test_hyphen_requires_independent_confirmation(self):
        self.s.update(
            trigger_lines=["l002", "l003"],
            trigger_support=[],
            flags=["question", "below_high", "ocr_disagreement"],
        )
        self.check(False, "unconfirmed-break")
        self.s.update(splice_verdict="uncertain")
        self.check(False)
        self.s.update(splice_verdict="corroborated")
        self.check(True, "previous")
        self.s["flags"].append("possible_retraction")
        self.check(False)

    def test_denial_vs_prior_exclamation(self):
        first = self.p.layout["panels"][0]["id"]
        item = dict(panel=first, concepts=["*"])
        self.r["objections"] = [item]
        self.check(True)
        item["concepts"] = ["urine"]
        self.check(False, "denial")
        item.update(panel=self.s["panel"], concepts=["*"])
        self.check(False, "denial")

    def test_no_forward_or_time_hint_propagation(self):
        self.r["signals"].append(dict(self.s, kind="time_of_day", concept="night"))
        self.check(False, "shape-not-found")
        self.r["signals"].pop()
        self.s.update(speech_act="statement", direct_form="literal", panel_query=True, flags=[])
        self.check(False, "shape-not-found")

    def test_scene_transition(self):
        self.rgb[:, :120] = self.rgb[:, :120, ::-1]
        self.check(False, "scene-break")

    def test_weak_materials_and_overlays(self):
        self.p.mat[:] = 0
        self.check(False, "scene-break")
        self.p.layout["overlays"] = [1]
        self.check(False, "overlay")

    def test_no_weak_layout(self):
        row = self.p.layout["panels"][0]
        row.update(reading_order=2)
        self.check(False, "order")
        row.update(reading_order=1, score=0.14)
        self.check(False, "weak-layout")

    def test_wrong_grid_and_stop(self):
        with self.assertRaises(ValueError):
            link.correspond(
                self.p, self.r, self.rgb, lambda *_: ([{"confidence": self.p.g}], {}), idle
            )
        with self.assertRaises(InterruptedError):
            link.correspond(self.p, self.r, self.rgb, one, lambda: True)

    def test_no_network_for_unusable_evidence(self):
        self.s.update(concept="tears")
        with patch.object(sam, "Detector") as model:
            out, log = ink.proposal(
                ROOT, self.p, self.rgb, self.rgb, self.p.lock, None, self.rgb, self.r, idle
            )
        self.assertIs(out, self.rgb)
        self.assertEqual(log["changed"], 0)
        model.assert_not_called()


class Geometry(unittest.TestCase):
    def test_constant_direction_is_not_a_stream(self):
        g = np.full((640, 320), 176, "u1")
        band = np.zeros_like(g)
        band[15:615, 110:151] = 1
        g[band != 0] = 154
        for y in range(32, 602, 23):
            cv2.circle(g, (130, y), 4, 255, -1)
        self.assertEqual(shape.detect(g, band, band, band)["reason"], "straight_or_uniform")
        self.assertFalse(film.detect(g, band, band, band)["confidence"].any())

    def test_wrong_or_disputed_inputs(self):
        g = np.full((600, 320), 164, "u1")
        band = np.zeros_like(g, dtype=bool)
        band[:, 80:127] = True
        other = np.roll(band, 32, axis=1)
        self.assertEqual(
            shape.detect(g, band, np.roll(band, 80, axis=1), band)["reason"], "insufficient_support"
        )
        self.assertEqual(shape.detect(g, band, other, band)["reason"], "disagreeing_masks")
        self.assertEqual(shape.detect(g, band, band, other)["reason"], "disagreeing_masks")
        for a, b in ((g.astype("f"), band), (g, band[:-1]), (g, band.astype("f"))):
            with self.assertRaises(ValueError):
                shape.detect(a, b)
        blank = np.zeros_like(g)
        self.assertFalse(shape.detect(g, blank)["confidence"].any())
        self.assertFalse(streak.proposals(g, 600))
        with self.assertRaises(InterruptedError):
            streak.proposals(g, 600, lambda: True)

    def test_saturated_or_uniform_tone(self):
        for g in (110, 181, 225):
            self.assertIsNone(film._tones(np.full(1024, g, "u1"), {}))

    def test_search_proposes_connected_glare_but_does_not_classify_it(self):
        rng = np.random.default_rng(16)
        g = np.full((1090, 400), 171, "u1")
        for i in range(15, 1070, 11):
            a = 134 + int(rng.integers(-19, 20))
            cv2.circle(g, (a, i), 3, 254, -1)
        r = streak.proposals(g, 1100)
        self.assertTrue(r)
        self.assertNotIn("concept", r[0])
        self.assertTrue(102 <= r[0]["point"][0] <= 170)
        for row in r:
            x, y, b, d = row["box"]
            self.assertTrue(0 <= x < b <= 400 and 0 <= y < d <= 1090)

    def test_invalid_segmentation(self):
        class Model:
            @staticmethod
            def decode(*args):
                return np.full((1, 3, 256, 256), np.nan, "f"), np.ones(3, "f")

        with self.assertRaises(ValueError):
            sam._mask(Model, None, None, (20, 20), [], [])

    def test_no_detector_on_flat_paper(self):
        model = sam.Detector(ROOT)
        hits, _ = model(np.full((320, 300), 255, "u1"), 720, idle)
        self.assertFalse(hits)
        self.assertIsNone(model.encoder)


class Glaze(unittest.TestCase):
    def setUp(self):
        p, r, _ = panels()
        self.p, self.r = p, r
        self.rgb = np.full(p.g.shape + (3,), [193, 166, 153], "u1")
        self.field = np.zeros_like(p.g, "f")
        self.weight = np.zeros_like(p.g)
        self.weight[85:115, 140:170] = 235

    def apply(self):
        before = self.rgb.copy()
        changed, info = ink.tint(
            self.p, self.rgb, self.rgb, self.p.lock, self.field, self.weight, idle
        )
        self.assertTrue(np.array_equal(before, self.rgb))
        self.assertTrue(np.array_equal(ink.ml.luma(changed), ink.ml.luma(before)))
        self.assertFalse(np.any(changed[self.weight == 0] != before[self.weight == 0]))
        press_slope.check(self.p.g, before, changed)
        return changed, info

    def test_transparency_protects_original_lighting(self):
        out, info = self.apply()
        self.assertGreater(info["changed"], 320)
        self.assertTrue(np.array_equal(self.rgb[self.weight == 0], out[self.weight == 0]))
        self.assertLess(out[99, 155, 2], self.rgb[99, 155, 2])

    def test_refuse_vivid_pigment(self):
        self.rgb[:] = [80, 20, 190]
        self.assertEqual(self.apply()[1]["reason"], "prior-pigment")

    def test_glares_locks_claims_and_skin(self):
        for x, m, value in [
            (142, self.p.g, 252),
            (143, self.p.g, 27),
            (144, self.p.mat, 10),
            (145, self.p.prior, 3),
            (146, self.p.owners, 3),
            (147, self.p.claims, 7),
            (148, self.field, 0.75),
            (149, self.p.lock, True),
        ]:
            m[88:91, x] = value
        out, info = self.apply()
        self.assertGreater(info["changed"], 250)
        self.assertTrue(np.array_equal(out[88:91, 142:150], self.rgb[88:91, 142:150]))

    def test_oversize_or_occluded(self):
        self.weight[:] = 200
        self.assertEqual(self.apply()[1]["reason"], "size-or-occlusion")
        self.weight[:] = 0
        self.assertEqual(self.apply()[1]["reason"], "size-or-occlusion")

    def test_final_audit_rejects_an_escaping_edit(self):
        atelier = press_atelier.Atelier(ROOT, self.field, panels=[], checks=[])
        altered = self.rgb.copy()
        altered[90, 1] = [250, 50, 5]
        self.p.lock[90, 1] = True
        with patch.object(
            ink, "proposal", return_value=(altered, dict(changed=1, status="hypothesis"))
        ):
            with self.assertRaises(ValueError):
                atelier._film(
                    self.p,
                    self.rgb,
                    self.rgb,
                    self.p.lock,
                    self.rgb,
                    self.rgb,
                    [],
                    lambda _: [],
                    idle,
                )


if __name__ == "__main__":
    unittest.main()
