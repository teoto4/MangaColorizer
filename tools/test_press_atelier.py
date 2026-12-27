# ruff: noqa: E402
"""Small, in-memory counterexamples. No models, artist files or human corrections."""

from pathlib import Path
from types import SimpleNamespace
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np
import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "engine"), str(ROOT / "tools")]
import test_moss_checks as pre
import test_press_finish as finish
import test_press_integration as integration
from mip import bridge, moss_checks, moss_light as ml, moss_second
from mip import press_atelier as atelier, press_material, press_finish as pf, press_spatial
from mip import press_islands, press_exposure, press_relief_guard as guard, press_pigment
from mip.runtime import digest


def report():
    return dict(
        model=dict(status="hypothesis", revision="first", scan="ink", report="surface"),
        second=dict(
            status="abstained",
            version=moss_second.VERSION,
            adapter=moss_second.ADAPTER,
            source="ink",
            secondary="auxiliary",
            aligned=0.976,
            transfer=dict(changed=0),
        ),
        consensus=dict(
            status="no-conflict",
            source="ink",
            first="surface",
            secondary="auxiliary",
            revision="first",
        ),
    )


def page(light=False):
    n = 384 if light else 256
    g = np.full((n, n), 235, "u1")
    box = np.s_[95:145, 95:145]
    g[93:147, 93:147] = 0
    g[box] = 221
    if light:
        # A fine grey stroke is easy to miss in a large, detailed page.
        yy, xx = np.indices(g.shape)
        elsewhere = (yy < 93) | (yy >= 147) | (xx < 93) | (xx >= 147)
        g[elsewhere] = np.where((xx[elsewhere] // 4) % 2, 70, 238)
        g[box] = np.r_[np.full(20, 170, "u1"), np.linspace(170, 245, 30, dtype="u1")]
    rgb = np.repeat(g[..., None], 3, axis=2)
    raw = rgb.copy()
    ctx = rgb.copy()
    if not light:
        rgb[box] = (218, 220, 235)
        raw[box] = (207, 221, 255)
        ctx[box] = (165, 200, 255)
    else:
        raw[box] = np.r_[np.full(20, 19, "u1"), np.linspace(19, 148, 30, dtype="u1")][None, :, None]
    return SimpleNamespace(
        g=g,
        mat=np.full_like(g, 10),
        prior=np.full_like(g, 10),
        owners=np.full_like(g, 1),
        claims=np.zeros_like(g, "i2"),
        field=np.full(g.shape, -0.45, "f"),
        lock=g <= 32,
        held=g <= 32,
        current=rgb,
        unaltered=rgb.copy(),
        base=rgb.copy(),
        draft=raw,
        secondary=ctx.copy() if not light else None,
        candidate=rgb.copy(),
        context=ctx,
        precise=ctx.copy(),
        captions=(),
        layout=dict(panels=[dict(id="scene", rect=[0, 0, n, n])]),
        reports=report(),
        portraits=[dict(id="a"), dict(id="b")],
        strength=None,
    )


def seal(p):
    for v in vars(p).values():
        if isinstance(v, np.ndarray):
            v.setflags(write=False)


def run(p, *, stop=lambda: False, free=8 << 30, validator=None):
    seal(p)
    ps = p.layout["panels"]
    checks = ml.inspect(p.g, p.context, p.candidate, p.lock, ps)
    previous = ml.inspect(p.g, p.context, p.current, p.lock, ps)
    extra = (p.secondary, 0.976) if p.secondary is not None else None
    review = atelier.Atelier(ROOT, p.field, checks=checks, panels=ps, auxiliary=extra)

    def validate(out):
        return pf.validate(p, checks, ps, out, pf.text_mask(p))

    with (
        patch.object(press_material.Material, "details", return_value=(p.current, previous, {})),
        patch.object(press_spatial, "_free", return_value=free),
    ):
        after, checked, trace = review.details(
            p, p.base, p.current, [], p.held, p.draft, previous, validator or validate, stop
        )
    proof = trace["exposure"]
    json.dumps(proof, allow_nan=False)
    assert all(v["retained"] >= u["retained"] and v["passed"] for v, u in zip(checked, previous))
    assert np.array_equal(after[p.held | p.lock], p.current[p.held | p.lock])
    assert np.count_nonzero(np.any(after != p.current, axis=2)) == proof["changed"]
    return after, proof


class Options(unittest.TestCase):
    def test_isolated_clean_switch(self):
        cfg = pre.configuration()
        flags = dict(
            consensus=True, finish=True, proof=True, spatial=True, material=True, light=True
        )
        with patch.object(moss_checks.ip, "active", return_value=None):

            def turn(**changes):
                moss_checks.configure(ROOT, cfg, True, "moss_plus", **dict(flags, **changes))

            turn()
            self.assertIs(cfg["light_proof"], True)
            turn(light=False)
            self.assertNotIn("light_proof", cfg)
            for value in (0, 1, "yes", None, {}, []):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    turn(light=value)
            for key in ("material", "spatial", "proof", "finish", "consensus"):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    turn(**{key: False})
                self.assertNotIn("light_proof", cfg)
            with self.assertRaises(ValueError):
                turn(jpg=True)
            cfg.update(fix_memory=True)
            with self.assertRaises(ValueError):
                turn()

    def test_reuse_only_if_handoff_matches_both_receipts(self):
        rgb = object()
        aux = rgb, 0.976
        self.assertIs(atelier.handoff(report(), aux), rgb)
        for group, key, value in (
            ("second", "source", "a"),
            ("second", "aligned", 0.91),
            ("second", "adapter", "older"),
            ("second", "secondary", "stale"),
            ("second", "transfer", dict(changed=1)),
            ("second", "status", "applied"),
            ("consensus", "revision", "new"),
            ("consensus", "status", "unavailable"),
            ("consensus", "first", "another"),
            ("model", "scan", "b"),
            ("model", "status", "error"),
        ):
            with self.subTest(group=group, key=key):
                d = report()
                d[group][key] = value
                self.assertIsNone(atelier.handoff(d, aux))
        for value in (0.8999999, 1.1, float("nan")):
            d = report()
            d["second"]["aligned"] = round(value, 5)
            self.assertIsNone(atelier.handoff(d, (rgb, value)))
        self.assertIsNone(atelier.handoff({}, None))

    def test_publication_requires_bound_switch(self):
        pub = integration.Publication("run")
        self.addCleanup(pub.doCleanups)
        pub.setUp()
        where = pub.moss / "plus/report.json"
        proof = pub.j["color_pass"]["moss_plus"]
        pub.j["config"].update(spatial_proof=True, material_proof=True, light_proof=True)
        pub.j["color_pass"]["version"] = proof["version"] = atelier.VERSION
        proof["press"]["review"]["version"] = atelier.VERSION

        def put():
            where.write_text(
                json.dumps({k: v for k, v in proof.items() if k != "report_sha256"}),
                encoding="utf8",
            )
            proof["report_sha256"] = digest(where)
            pub.emit(pub.out)

        put()
        metrics, receipt = bridge.audit_png(pub.root, pub.path)
        self.assertEqual(metrics["protected_errors"], 0)
        self.assertEqual(receipt["lettering"], "verified")
        for key in ("light_proof", "material_proof", "spatial_proof"):
            pub.j["config"][key] = False
            put()
            with self.subTest(key=key), self.assertRaises(ValueError):
                bridge.audit_png(pub.root, pub.path)
            pub.j["config"][key] = True

    def test_missing_optional_input_preserves_publication(self):
        run = finish.Sheet("run")
        self.addCleanup(run.doCleanups)
        run.setUp()
        run.job["config"].update(
            color_proof=True, spatial_proof=True, material_proof=True, light_proof=True
        )
        image, checks, doc = run.call()
        self.assertEqual(doc["version"], atelier.VERSION, doc.get("review"))
        self.assertEqual(doc["review"]["exposure"]["status"], "unavailable")
        self.assertTrue(all(c["passed"] for c in checks))
        np.testing.assert_array_equal(image[run.page.lock], run.page.context[run.page.lock])
        for file in (
            "press_tint",
            "press_exposure",
            "press_islands",
            "press_relief_guard",
            "press_atelier",
            "registration",
        ):
            self.assertIn(file, doc["review"]["code"])

    def test_review_is_compact_and_reports_skips(self):
        ui = integration.CompactComparison("run")
        self.addCleanup(ui.doCleanups)
        ui.setUp()
        f = ui.work / "moss/plus/press/print.png"
        f.parent.mkdir(parents=True)
        Image.new("RGB", (50, 60), (4, 95, 111)).save(f)
        original = ui.visit

        def visit():
            ui.job["config"].update(spatial_proof=True, material_proof=True, light_proof=True)
            original()

        ui.visit = visit
        for status, number, warn in (
            ("hypothesis", 54, False),
            ("abstained", 0, False),
            ("insufficient-memory", 0, True),
            ("declined", 0, True),
        ):
            item = ui.trial(
                atelier.VERSION,
                dict(
                    prior=digest(f),
                    status="hypothesis",
                    exposure=dict(status=status, changed=number),
                ),
            )
            self.assertEqual(item["mode"], "MOSS+ 1.9")
            self.assertEqual(item["warning"], warn)
            self.assertEqual(set(item["variants"]), {"scan", "beforeproof", "result"})
            self.assertTrue(any("светотень" in row.lower() for row in item["notes"]))
        self.assertTrue(ui.trial(press_material.VERSION, dict(status="fallback"))["warning"])


class Boundaries(unittest.TestCase):
    def test_positive_tint_needs_independent_evidence(self):
        p = page()
        before = p.current.copy()
        after, d = run(p)
        self.assertTrue(d.get("auxiliary"))
        self.assertGreater(d["changed"], 2000, d)
        self.assertGreater(int(after[110, 110, 2]), int(before[110, 110, 2]) + 9)
        self.assertFalse(press_pigment._seams(p.g, p.current, after).any())
        np.testing.assert_array_equal(p.current, before)
        p.secondary = None
        unchanged, d = run(p)
        self.assertFalse(d.get("auxiliary"))
        self.assertEqual(d["status"], "no-evidence")
        np.testing.assert_array_equal(unchanged, before)

    def test_one_owner_two_materials_and_unknown(self):
        for other in (0, 3, 10):
            p = page()
            z = np.s_[103:115, 110:122]
            p.mat[z] = p.prior[z] = other
            p.claims[z] = 1 if other == 3 else 0
            p.current[z] = p.unaltered[z] = p.base[z] = (221, 221, 221)
            p.context[z] = p.precise[z] = (239, 136, 35)
            out, d = run(p)
            self.assertGreater(d["changed"], 1700, d)
            np.testing.assert_array_equal(out[z], p.current[z])

    def test_rival_person_even_on_one_pixel_in_fringe(self):
        p = page()
        p.owners[96, 95] = 2
        after, d = run(p)
        self.assertEqual(d["status"], "no-evidence")
        np.testing.assert_array_equal(after, p.current)
        p = page()
        p.claims[96, 95] = 2
        np.testing.assert_array_equal(run(p)[0], p.current)

    def test_reflection_at_narrow_gap_does_not_assign_by_id(self):
        def draw(orientation, key):
            p = page()
            p.g[95:145, 120] = 0
            p.g[121, 120] = 221
            p.lock = p.held = p.g <= 32
            for image in (
                p.current,
                p.unaltered,
                p.candidate,
                p.context,
                p.precise,
                p.secondary,
                p.draft,
                p.base,
            ):
                image[p.lock] = 0
            p.owners[:, 121:] = 2
            p.owners[121, 120] = key
            if orientation:
                for name, arr in vars(p).items():
                    if isinstance(arr, np.ndarray):
                        setattr(p, name, np.ascontiguousarray(arr[:, ::-1]))
            result, d = run(p)
            self.assertGreater(d["changed"], 2300)
            np.testing.assert_array_equal(result[121, 135 if orientation else 120], (218, 220, 235))
            return result[:, ::-1] if orientation else result

        for key in (1, 2):
            np.testing.assert_array_equal(draw(False, key), draw(True, key))

    def test_regions_do_not_cross_frames_or_insets(self):
        for layout in (
            [dict(id="left", rect=[0, 0, 120, 256]), dict(id="right", rect=[120, 0, 256, 256])],
            [dict(id="all", rect=[0, 0, 256, 256]), dict(id="inset", rect=[110, 110, 133, 133])],
        ):
            p = page()
            p.layout["panels"] = layout
            out, doc = run(p)
            self.assertEqual(doc["status"], "no-evidence", doc)
            np.testing.assert_array_equal(out, p.current)

    def test_held_ink_and_foreign_material_remain_original(self):
        p = page()
        p.lock[100:112, 103:114] = True
        p.context[p.lock] = p.current[p.lock]
        p.held[115:118, 102:107] = True
        p.mat[120:130, 123:131] = p.prior[120:130, 123:131] = 1
        p.field[120:130, 123:131] = 0.12
        p.mat[106:113, 125:132] = 4
        after, log = run(p)
        self.assertGreater(log["changed"], 1200, log)
        at = (p.mat != 10) | p.held | p.lock
        np.testing.assert_array_equal(after[at], p.current[at])

    def test_white_outline_in_two_resolutions(self):
        for shape in ((384, 384), (1408, 1024)):
            g = np.full(shape, 175, "u1")
            g[103:137, 105:115] = 243
            g[105:135, 107:113] = 12
            mask, boxes = press_islands.outlined_marks(g, lambda: False)
            self.assertEqual(len(boxes), 1)
            self.assertTrue(mask[106:134, 105:115].all())
            self.assertFalse(mask[90:100, 100:115].any())

    def test_stroke_survives_on_high_frequency_page(self):
        for step in (32, 8, 5, 4, 3, 2, 1):
            p = page(True)
            for x in range(-9, 10):
                p.g[103:135, 106 + x] = min(170, 138 + abs(x) * step)
            for a in (p.current, p.context, p.candidate, p.base, p.unaltered, p.precise):
                a[103:135, 97:116] = p.g[103:135, 97:116, None]
            out, log = run(p)
            y = ml.luma(out)
            with self.subTest(step=step):
                self.assertNotEqual(log.get("status"), "declined", log)
                self.assertTrue((y[103:135, 105] > y[103:135, 106]).all())
                self.assertTrue((y[103:135, 107] > y[103:135, 106]).all())
                self.assertFalse(press_pigment._seams(p.g, p.base, out).any())
                if step >= 5:
                    self.assertGreater(log["changed"], 0, log)

    def test_saturated_emblems_inside_a_neutral_surface(self):
        for size in (4, 8):
            p = page(True)
            z = np.s_[109 : 109 + size, 99 : 99 + size]
            rgb = press_exposure.pe.exact(
                np.broadcast_to(np.uint8([253, 151, 90]), (size, size, 3)).copy(),
                p.g[z].astype("f"),
            )
            for arr in (p.current, p.context, p.precise, p.base, p.candidate, p.draft, p.unaltered):
                arr[z] = rgb
            out, doc = run(p)
            self.assertGreater(doc["changed"], 1750, doc)
            np.testing.assert_array_equal(out[z], rgb)

    def test_antialiased_mark_not_flat_fold(self):
        for letter in ("A", "K"):
            for thick, band in ((3, 2), (2, 2), (5, 3)):
                g = np.full((512, 512), 176, "u1")
                ink = np.zeros_like(g)
                cv2.putText(
                    ink, letter, (100, 134), cv2.FONT_HERSHEY_SIMPLEX, 1.22, 255, 1, cv2.LINE_AA
                )
                if thick >= 3:
                    ink = cv2.dilate(
                        ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thick, thick))
                    )
                white = cv2.dilate(
                    ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
                )
                g[:] = np.uint8(np.rint(g + (243.0 - g) * white / 255))
                g[:] = np.uint8(np.rint(g + (12.0 - g) * ink / 255))
                avoid, marks = press_islands.outlined_marks(g, lambda: False)
                self.assertEqual(len(marks), 1)
                self.assertTrue(avoid[g >= 231].all())
                self.assertGreater(int(np.sum(g >= 231)), 100)
        g = np.full((830, 830), 235, "u1")
        cv2.ellipse(g, (110, 119), (4, 16), 0, 0, 360, 12, -1)
        self.assertFalse(press_islands.outlined_marks(g, lambda: False)[0].any())

    def test_soft_stroke_inside_edit_has_no_bright_halo(self):
        for value in (169, 164, 159, 153):
            p = page(True)
            p.g[103:135, 106] = value
            for layer in (p.current, p.context, p.precise, p.base, p.candidate, p.unaltered):
                layer[103:135, 106] = value
            out, doc = run(p)
            self.assertGreater(doc["changed"], 1800, doc)
            luma = ml.luma(out)[109:129, :]
            self.assertTrue((luma[:, 106] < np.minimum(luma[:, 105], luma[:, 107])).all())
            self.assertLess(float(np.max(luma[:, 105] - luma[:, 102])), 6.0)

    def test_panel_acceptance_retracts_a_whole_edited_object(self):
        p = page()
        ps = [dict(id="inset", rect=[100, 100, 120, 120])]
        trial = p.current.copy()
        trial[111:133, 101:141] = (197, 172, 137)
        trial[132:138, 96:97] = (177, 172, 131)

        def record(score):
            return [
                dict(panel=key, candidate_match=x, retained=100, passed=True)
                for key, x in [("inset", score), ("whole-page", 0.99)]
            ]

        a = record(0.92)
        with patch.object(ml, "inspect", return_value=record(0.87)):
            lifted, plan, _ = guard.ramp_back(p, p.current, trial, ps, a, a, 0)
            self.assertEqual([x["panel"] for x in plan], ["inset"])
            np.testing.assert_array_equal(lifted[113, 114], lifted[130, 138])
            np.testing.assert_array_equal(lifted[132:138, 96:97], trial[132:138, 96:97])
            ref = record(0.92)
            ref[0]["panel"] = "another"
            with self.assertRaises(ValueError):
                guard.ramp_back(p, p.current, trial, ps, ref, a, 0)


class Transaction(unittest.TestCase):
    def test_preexisting_seam_is_not_licensed_by_a_later_veto(self):
        p = page()
        z = np.s_[103:115, 110:122]
        p.current[z] = p.unaltered[z] = (221, 221, 221)
        p.context[z] = p.precise[z] = (239, 136, 35)
        self.assertTrue(press_pigment._seams(p.g, p.base, p.current).any())
        out, trace = run(p)
        self.assertEqual(trace["status"], "declined")
        self.assertIs(out, p.current)

    def test_validation_may_only_drop_optional_layer(self):
        def veto(trial):
            raise ValueError("bad result")

        p = page()
        result, trace = run(p, validator=veto)
        self.assertEqual(trace["status"], "declined")
        self.assertEqual(trace["reason"], "bad result")
        self.assertIs(result, p.current)

    def test_reject_writes_on_reserved_pixel_and_miscount(self):
        p = page()

        def proposal(*args):
            changed = p.current.copy()
            changed[94, 94] = 1
            return changed, dict(status="hypothesis", changed=1)

        with patch.object(press_exposure, "paint", side_effect=proposal):
            out, trace = run(p)
            self.assertEqual(trace["status"], "declined")
            self.assertIs(out, p.current)
        with patch.object(
            press_exposure, "paint", return_value=(p.current.copy(), dict(changed=3))
        ):
            self.assertEqual(run(p)[1]["status"], "declined")

    def test_memory_guard_and_cancel(self):
        p = page()
        with patch.object(press_exposure, "paint", side_effect=AssertionError) as draw:
            self.assertEqual(run(p, free=0)[1]["status"], "insufficient-memory")
            draw.assert_not_called()
        with self.assertRaises(InterruptedError):
            run(p, stop=lambda: True)
        with patch.object(press_exposure, "paint", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                run(p)
        with self.assertRaises(InterruptedError):
            list(press_islands.cells(p.g, lambda: True))

    def test_malformed_observations(self):
        for name, value in (
            ("field", np.full((256, 256), np.nan, "f")),
            ("claims", np.full((256, 256), -1, "i2")),
            ("claims", np.full((256, 256), 256, "u2")),
            ("secondary", np.zeros((2, 2, 3), "u1")),
            ("precise", np.zeros((256, 256), "u1")),
        ):
            p = page()
            setattr(p, name, value)
            result, log = run(p)
            self.assertEqual(log["status"], "declined", name)
            self.assertIs(result, p.current)


if __name__ == "__main__":
    unittest.main()
