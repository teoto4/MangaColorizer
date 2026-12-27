# ruff: noqa: E402
"""Lamp, paper, signs and foreign-shape counterexamples, entirely synthetic."""

from pathlib import Path
from types import SimpleNamespace
import json
import sys
import unittest
from unittest.mock import patch
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "engine"), str(ROOT / "tools")]
import test_press_atelier as examples
from mip import press_atelier, press_atmosphere as atmosphere, panel_evidence
from mip import moss_light as ml, press_slope as slope, press_exposure


def live():
    return False


def wall(n=384, size=128):
    p = examples.page()
    g = np.full((n, n), 244, "u1")
    for x in range(-96, n + 80, 18):
        cv2.line(g, (x, 0), (x + 64, n - 1), 42, 1, cv2.LINE_AA)
    i, j = (n - size) // 2, (n + size) // 2
    g[i - 3 : j + 3, i - 3 : j + 3] = 12
    g[i:j, i:j] = 184
    rgb = np.repeat(g[..., None], 3, axis=2)
    src = rgb.copy()
    src[i:j, i:j] = 163
    return SimpleNamespace(
        g=g,
        before=rgb,
        current=rgb,
        context=rgb.copy(),
        precise=rgb.copy(),
        base=rgb.copy(),
        unaltered=src.copy(),
        candidate=src,
        draft=rgb.copy(),
        secondary=None,
        mat=np.zeros_like(g),
        prior=np.zeros_like(g),
        owners=np.zeros_like(g),
        claims=np.zeros_like(g, "i2"),
        field=np.full(g.shape, -0.45, "f"),
        captions=[],
        portraits=[],
        reports=p.reports,
        strength=None,
        lock=g <= 32,
        held=g <= 32,
        layout=dict(panels=[dict(id="scene", rect=[0, 0, n, n])], texts=[]),
        lo=i,
        hi=j,
        mid=n // 2,
        inner=np.s_[i:j, i:j],
    )


def propose(p):
    original = vars(p).copy()
    examples.seal(p)
    out, info = atmosphere.propose(ROOT, p, p.current, p.held, p.field, live)
    json.dumps(info, allow_nan=False)
    assert all(v is vars(p)[name] for name, v in original.items())
    assert np.array_equal(out[p.held], p.current[p.held])
    return out


class Background(unittest.TestCase):
    def test_return_of_a_real_shadow_and_no_unregistered_silhouette(self):
        a, b = wall(), wall()
        c = a.mid
        b.draft[c - 25 : c + 30, c - 12 : c + 13] = 64
        b.draft[c - 25 : c - 4, c - 34 : c + 34] = (61, 120, 56)
        with patch.object(
            press_exposure,
            "paint",
            side_effect=lambda p, img, *a: (img, dict(status="no-evidence", changed=0)),
        ):
            answer, proof = examples.run(a)
            other, _ = examples.run(b)
        self.assertEqual(proof["background"]["status"], "hypothesis")
        self.assertGreater(proof["background"]["changed"], 13000)
        self.assertTrue(np.array_equal(answer, other))
        self.assertLess(float(ml.luma(answer)[c, c]), 172)
        self.assertEqual(int(np.ptp(answer[c - 25 : c + 30, c - 34 : c + 34])), 0)
        slope.check(a.g, a.current, answer)

    def test_neighbour_pigment_cannot_tint_a_neutral_wall(self):
        for divider in (0, 2):
            p = wall()
            c = p.mid
            right = np.s_[p.lo : p.hi, c + divider : p.hi]
            p.g[p.lo : p.hi, c : c + divider] = 13
            p.lock = p.held = p.g <= 32
            for image in (p.unaltered, p.candidate, p.draft):
                image[right] = (232, 143, 84)
            proposal = propose(p)
            left = proposal[c - 40 : c + 40, c - 12 : c]
            self.assertTrue((np.ptp(left, axis=2) == 0).all())
            self.assertLess(float(left.mean()), 180)

    def test_pigment_strength_requires_matching_local_evidence(self):
        p = wall()
        p.current[p.inner] = (157, 188, 199)
        p.unaltered[p.inner] = (95, 167, 196)
        p.candidate[p.inner] = (95, 167, 196)
        out = propose(p)
        original = p.current[p.mid, p.mid].astype(int)
        sky = out[p.mid, p.mid].astype(int)
        self.assertGreater(sky[2] - sky[0], original[2] - original[0])
        self.assertLess(float(ml.luma(out)[p.mid, p.mid]), float(ml.luma(p.current)[p.mid, p.mid]))

    def test_lamp_and_window_do_not_depend_on_one_channel_or_one_pixel(self):
        for height, width, level, rgb in [
            (40, 40, 240, (237, 240, 245)),
            (40, 40, 240, (237, 240, 246)),
            (43, 30, 234, 234),
            (44, 30, 234, 234),
            (45, 30, 234, 234),
            (81, 115, 255, (225, 240, 255)),
        ]:
            p = wall()
            x = p.mid - width // 2
            y = p.mid - height // 2
            bright = np.s_[y : y + height, x : x + width]
            p.g[y - 2 : y + height + 2, x - 2 : x + width + 2] = 12
            p.g[bright] = level
            p.before[bright] = rgb
            p.unaltered[bright] = p.candidate[bright] = level - 52
            p.draft[bright] = 96
            p.held = p.lock = p.g <= 32
            self.assertTrue(np.array_equal(propose(p)[bright], p.before[bright]))

    def test_small_tilted_sound_text_retains_its_original_core(self):
        for level in (229, 230, 252):
            p = wall()
            glyph = np.zeros_like(p.g)
            cv2.putText(glyph, "K", (157, 214), cv2.FONT_HERSHEY_SIMPLEX, 1.9, 255, 4, cv2.LINE_AA)
            matrix = cv2.getRotationMatrix2D((p.mid, p.mid), 23, 1)
            glyph = cv2.warpAffine(glyph, matrix, p.g.shape[::-1])
            z = glyph == 255
            self.assertGreater(z.sum(), 90)
            u = glyph.astype("f") / 255.0
            p.g = np.rint((1 - u) * p.g + level * u).astype("u1")
            p.current[:] = np.repeat(p.g[..., None], 3, 2)
            result = propose(p)
            self.assertTrue(np.array_equal(result[z], p.current[z]))

    def test_each_of_the_semantic_protections_is_sufficient(self):
        for name, value in (
            ("field", 0.4),
            ("mat", 3),
            ("prior", 10),
            ("claims", 2),
            ("owners", 1),
            ("held", True),
            ("lock", True),
        ):
            p = wall()
            z = np.s_[p.lo + 36 : p.lo + 90, p.lo + 32 : p.lo + 75]
            getattr(p, name)[z] = value
            result = propose(p)
            self.assertTrue(np.array_equal(result[z], p.before[z]), name)
            self.assertTrue((result != p.before).any(), name)

    def test_text_faces_and_panel_body_observation_only_exclude(self):
        p = wall()
        p.portraits = [dict(head=[142, 139, 167, 163])]
        p.captions = [[140, 195, 174, 217]]
        observation = dict(proposals=[dict(kind="body", rect=[200, 147, 236, 230])])
        with patch.object(panel_evidence, "inspect", return_value=observation):
            image = propose(p)
        for x, y, r, b in (
            p.portraits[0]["head"],
            p.captions[0],
            observation["proposals"][0]["rect"],
        ):
            self.assertTrue(np.array_equal(image[y:b, x:r], p.before[y:b, x:r]))
        self.assertTrue(np.any(image != p.before))

    def test_proposal_already_preserves_the_original_lighting(self):
        p = wall()
        p.unaltered = p.current.copy()
        p.draft[p.inner] = 39
        with patch.object(panel_evidence, "inspect", side_effect=AssertionError):
            self.assertIs(propose(p), p.current)

    def test_optional_layer_failure_keeps_confirmed_material_and_proof(self):
        p = examples.page()
        with patch.object(atmosphere, "propose", side_effect=ValueError("not available")):
            after, log = examples.run(p)
        self.assertEqual(log["background"]["status"], "declined")
        self.assertGreater(log["material_changed"], 0)
        self.assertEqual(log["changed"], log["material_changed"])
        self.assertTrue(np.any(after != p.current))

    def test_abstain_if_the_background_reaches_a_subject(self):
        p = examples.page()

        def invalid(root, page, frozen, *args):
            change = frozen.copy()
            change[187, 92] = (100, 101, 103)
            return change, dict(status="proposal")

        with patch.object(atmosphere, "propose", side_effect=invalid):
            after, log = examples.run(p)
        self.assertEqual(log["background"]["status"], "declined")
        self.assertTrue(np.array_equal(after[187, 92], p.current[187, 92]))
        self.assertGreater(log["material_changed"], 0)

    def test_low_commit_interruption_and_code_fingerprint(self):
        p = wall()
        with self.assertRaises(InterruptedError):
            atmosphere.propose(ROOT, p, p.before, p.held, p.field, lambda: True)
        with patch.object(atmosphere, "propose", side_effect=AssertionError) as draw:
            _, log = examples.run(p, free=0)
            self.assertEqual(log["status"], "insufficient-memory")
            draw.assert_not_called()
        for module in (panel_evidence, panel_evidence.scene, atmosphere, slope):
            self.assertIn(module, press_atelier.Atelier.modules)

    def test_a_single_protected_class_speck_cannot_leave_a_light_ring(self):
        p = wall(size=212)
        p.mat[p.mid, p.mid] = 1
        p.prior[p.mid, p.mid] = 1
        result = propose(p)
        y = ml.luma(result)
        self.assertEqual(y[p.mid, p.mid], 184)
        zone = y[p.mid - 6 : p.mid + 7, p.mid - 6 : p.mid + 7]
        self.assertLessEqual(float(np.ptp(zone)), 3.0)
        self.assertLess(float(y[p.mid, p.mid + 82]), 171.0)


class Balance(unittest.TestCase):
    @staticmethod
    def panel(p, *, rect=None, proposals=()):
        box = rect if rect is not None else [p.lo, p.lo, p.hi, p.hi]
        inspection = dict(views=[dict(rect=box)], proposals=list(proposals))
        with patch.object(panel_evidence, "inspect", return_value=inspection):
            return propose(p)

    @staticmethod
    def tint(y, a, b):
        return press_exposure.reflect(np.array([y], "f"), np.array([[a, b]], "f"))[0]

    def swatch(self, print_c=22, moss=9, precise=38, shadow=False):
        p = wall(size=200)
        # One registered light loss keeps the original early out meaningful.
        p.current[p.inner] = self.tint(172, 0, print_c)
        p.unaltered[p.inner] = p.candidate[p.inner] = self.tint(162 if shadow else 172, 0, moss)
        p.unaltered[p.lo : p.lo + 32, p.lo : p.hi] = p.candidate[p.lo : p.lo + 32, p.lo : p.hi] = (
            145
        )
        p.precise[p.inner] = self.tint(172, 0, precise)
        return p

    def test_strong_secondary_cast_is_not_a_pigment_source(self):
        for alternate in (38, -38):
            p = self.swatch(precise=alternate)
            trial = self.panel(p)
            a, b = p.before[p.mid, p.mid], trial[p.mid, p.mid]
            self.assertEqual(
                int(ml.luma(p.before)[p.mid, p.mid]), int(ml.luma(trial)[p.mid, p.mid])
            )
            self.assertLess(float(b[1]) - b[2], float(a[1]) - a[2] - 5)
            self.assertGreater(float(b[1]) - b[2], 10)

    def test_two_vivid_estimates_do_not_cancel_each_other(self):
        p = self.swatch(print_c=42, moss=14, precise=65)
        np.testing.assert_array_equal(self.panel(p)[p.mid, p.mid], p.current[p.mid, p.mid])

    def test_neutral_or_faint_print_is_not_drained_or_painted_from_precise(self):
        for c in (0, 4, 8):
            p = self.swatch(print_c=c, moss=0, precise=48)
            np.testing.assert_array_equal(self.panel(p)[p.mid, p.mid], p.current[p.mid, p.mid])

    def test_agreeing_moderate_colour_is_not_after_the_fact_neutralized(self):
        p = self.swatch(print_c=19, moss=14, precise=16)
        np.testing.assert_array_equal(self.panel(p)[p.mid, p.mid], p.current[p.mid, p.mid])

    def test_only_reviewed_interiors_can_receive_chroma_only_changes(self):
        p = self.swatch()
        uninspected = propose(p)
        ref = p.current[p.mid]
        np.testing.assert_array_equal(uninspected[p.mid], ref)
        inspected = self.panel(p, rect=[p.lo, p.lo, p.mid, p.hi])
        self.assertTrue(np.any(inspected[p.mid, p.mid - 45] != ref[p.mid - 45]))
        np.testing.assert_array_equal(inspected[p.mid, p.mid :], ref[p.mid :])

    def test_colour_only_obeys_text_material_owner_and_body(self):
        for name, value in (
            ("owners", 3),
            ("prior", 1),
            ("claims", 5),
            ("mat", 1),
            ("field", 0.3),
            ("lock", True),
            ("held", True),
        ):
            p = self.swatch()
            getattr(p, name)[p.mid - 6 : p.mid + 7, p.mid - 6 : p.mid + 7] = value
            proposal = self.panel(p)
            np.testing.assert_array_equal(proposal[p.mid, p.mid], p.current[p.mid, p.mid])
            self.assertTrue(np.any(proposal[p.mid, p.mid + 50] != p.current[p.mid, p.mid + 50]))
        for what in ("text", "body"):
            p = self.swatch()
            mark = dict(kind=what, rect=[p.mid - 12, p.mid - 12, p.mid + 12, p.mid + 12])
            proposal = self.panel(p, proposals=[mark])
            np.testing.assert_array_equal(proposal[p.mid, p.mid], p.current[p.mid, p.mid])

    def test_spatial_support_can_never_fill_a_white_hole_by_itself(self):
        z = np.ones((25, 25), bool)
        x = np.ones(z.sum(), "f")
        value = np.full_like(x, 3.0)
        value[[77, 88]] = 0.0
        fit = x.copy()
        fit[112] = -1.0
        force = x.copy()
        force[187] = 0.0
        r = atmosphere._coherent(z, 5, force, x, fit, value, 21.0 * x, np.full(z.shape, 40.0, "f"))
        self.assertGreater(r[312], 0.98)
        np.testing.assert_array_equal(r[[77, 88, 112, 187]], [0.0] * 4)

    def test_very_low_light_budget_does_not_change_requested_luminance(self):
        p = self.swatch(shadow=True)
        measured = self.panel(p)
        s = ml.luma(measured)[p.mid, p.mid]
        self.assertLess(s, 172)
        self.assertGreaterEqual(s, 160)


if __name__ == "__main__":
    unittest.main()
