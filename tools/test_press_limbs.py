# ruff: noqa: E402
"""Small, deterministic limb and garment counterexamples without weights."""

from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from mip import press_limbs as limb, press_arm_segments as seg, press_arm_trace as trace
from mip import press_pose_views as views, press_atelier as studio
from mip import press_slope as slope, press_chroma as color, moss_light as ml

BOX = (0, 0, 240, 200)
PALM = (15, 75, 92, 155)


def work():
    return False


def six(side=0, confidence=3.0):
    pts = np.full((24, 3), confidence, "f")
    pts[:3, :2] = ((185, 110), (143, 118), (83, 122))
    pts[3:, :2] = (67, 122)
    return [
        views.View(0, BOX, side ^ int(flip), pad, flip, pts.copy())
        for pad in views.PADS
        for flip in (False, True)
    ]


def make_regions():
    y, x = np.indices((200, 240))

    def rect(left, t, r, b):
        return (x >= left) & (x < r) & (y >= t) & (y < b)

    palm, arm = rect(32, 102, 82, 130), rect(90, 101, 210, 135)
    g = np.full(arm.shape, 35, "u1")
    g[arm | palm] = 210
    page = SimpleNamespace(
        g=g,
        claims=np.zeros_like(g),
        owners=np.ones_like(g),
        lock=np.zeros_like(g, bool),
        mat=np.ones_like(g),
        prior=np.ones_like(g),
        portraits=[dict(frame="P")],
        reports={},
        layout=dict(panels=[dict(rect=list(BOX), id="P")]),
    )
    base = np.repeat(g[..., None], 3, 2)
    base[palm] = (237, 174, 152)
    page.context = base.copy()
    page.context[arm] = (238, 193, 166)
    page.precise = page.context.copy()
    return page, base, palm, arm


def surface(region, index):
    y, x = np.nonzero(region)
    return seg.Surface(
        index,
        tuple(limb._bounds((y, x))),
        y,
        x,
        1,
        (1.0, 0.0, 1.0, -0.01, 1.0, 1.0, 1.0, 1.0),
        "target",
    )


class Arm(unittest.TestCase):
    def setUp(self):
        self.p, self.old, self.palm, self.arm = make_regions()
        self.a = surface(self.arm, 1)
        self.b = surface(self.palm, 2)
        self.labels = self.arm.astype("i") + 2 * self.palm
        self.field = np.zeros_like(self.p.g, "f")
        self.field[self.palm] = 0.55

    def identify(self, sight):
        return list(seg.identify(self.labels, sight, PALM, [self.a], [self.b]))

    def test_six_coherent_views_see_foreshortened_arm(self):
        for side in (0, 1):
            main, hand, details = self.identify(six(side))[0]
            self.assertIs(main, self.a)
            self.assertIs(hand, self.b)
            self.assertEqual(details["side"], side)
            self.assertEqual(details["reason"], "shoulder-to-wrist")

    def test_contradictory_views_do_not_complete_the_chain(self):
        obs = six()
        self.assertFalse(self.identify(obs[:-1]))
        self.assertFalse(self.identify(obs[:-1] + [obs[0]]))
        self.assertFalse(self.identify(six(confidence=1.2)))
        for v in obs[::2]:
            v.joints[1, 1] += 60
        self.assertFalse(self.identify(obs))

    def test_no_bridge_past_missing_wrist_or_across_a_split_contour(self):
        obs = six()
        for v in obs:
            v.joints[2, 0] = 157
        self.assertFalse(self.identify(obs))
        self.labels[:, 90:133] = 0
        self.assertFalse(self.identify(six()))

    def test_candidate_requires_corroborating_pigment_and_two_material_maps(self):
        def regions(mate):
            _, palms, arms = seg.discover(self.p, self.old, self.p.lock, self.field, mate, work)
            return len(palms), len(arms)

        self.assertEqual(regions(self.p.context), (1, 1))
        self.assertEqual(regions(None), (1, 0))
        self.assertEqual(regions(self.old), (1, 0))
        self.p.prior[self.arm] = 10
        self.assertEqual(regions(self.p.context), (1, 0))
        self.p.prior[self.arm] = 1
        self.p.owners[110:112, 120:122] = 2
        self.assertEqual(regions(self.p.context), (1, 0))

    def test_palm_visibility_and_unique_owner_are_mandatory(self):
        h = seg.hand_shapes
        detector = dict(
            method=h.VERSION,
            detector=h.MODEL,
            proposals=[dict(rect=PALM, score=0.91, views=["page640", "page960", "tile"])],
        )
        row = dict(quality=0.9, figure=0, index=1, frame="P", portrait="A")
        figures = dict(rows=[row], figures=[dict(score=0.85, rect=BOX)])
        self.p.portraits[0]["id"] = "A"
        self.p.reports.update(hands=detector, owners=figures)

        def eligible():
            return list(seg.proposals(self.p, [self.a], [self.b]))

        self.assertEqual(len(eligible()), 1)
        row["overlay"] = True
        self.assertFalse(eligible())
        row["overlay"] = False
        figures["rows"].append(row.copy())
        self.assertFalse(eligible())
        figures["rows"].pop()
        detector["proposals"][0]["views"].pop()
        self.assertFalse(eligible())

    def test_fill_only_the_inside_of_an_identified_crease(self):
        cut = self.arm.copy()
        cut[111, 111:116] = False
        self.p.g[111, 111] = 27
        self.p.lock[111, 112] = True
        self.p.claims[111, 113] = 1
        self.p.owners[111, 114] = 2
        detected = np.zeros_like(cut)
        detected[seg.inner_edges(self.p, self.p.lock, surface(cut, 1))] = True
        self.assertTrue(detected[111, 115])
        self.assertFalse(detected[111, 111:115].any())
        self.assertFalse(detected[~self.arm].any())

    def test_small_figure_needs_both_continuity_and_distinct_loss(self):
        y, x = np.nonzero(self.arm)
        sheet = SimpleNamespace(
            y=y, x=x, actor=0, box=BOX, frame=1, g=210, anchor=x > 156, deficit=x < 118
        )
        self.assertEqual(len(list(trace.lines(sheet, six()))), 1)
        sheet.deficit = x < 92
        self.assertEqual(len(list(trace.lines(sheet, six()))), 0)
        sheet.deficit = x < 118
        sheet.x = sheet.x.copy()
        sheet.x[(x > 96) & (x < 142)] = 154
        self.assertFalse(list(trace.lines(sheet, six())))

    def test_skin_tone_needs_a_real_sample_and_keeps_highlights(self):
        skin = self.old[self.palm]
        pixels = np.repeat(np.array([45, 201, 253, 253], "u1")[:, None], 3, 1)
        self.assertIsNone(limb._tones(skin[:50], pixels, None))
        self.assertIsNone(limb._tones(skin[:, ::-1], pixels, None))
        value, ab, offset = limb._tones(skin, pixels, np.array([0, 0, 0, 255]))
        self.assertEqual(value[0], 45)
        self.assertEqual(offset, 23)
        self.assertGreater(value[3], value[2])
        self.assertLess(float(np.linalg.norm(ab[3])), float(np.linalg.norm(ab[2])))
        self.assertTrue(np.all(ab[1] > 5))

    def test_band_vetoes_metal_glints_and_an_unrelated_donor(self):
        p = self.p
        p.g.fill(205)
        field = np.full_like(self.field, 0.7)
        old = np.full_like(self.old, 202)
        old[130:172, 65:175] = (245, 185, 168)
        support = np.zeros_like(p.lock)
        support[70:100, 72:165] = True
        extra = np.full_like(old, (242, 200, 170))
        p.context = extra
        p.precise = extra
        stats = dict(
            center=(120, 110),
            normal=(0, -1),
            band_width=110,
            band_height=28,
            proximal_owner=1,
            owner_support=1.0,
            transects=23,
            paired_transects=17,
            repeated_disks=3,
            samples=[dict(x=x, y=141, owner=1, weight=0.8) for x in (100, 110, 120)],
        )
        hit = dict(mask=support, support=support, stats=stats, sheen=p.g)
        for k, name in enumerate(("hardware", "glints", "outside")):
            hit[name] = np.zeros_like(p.lock)
            hit[name][75 + k, 81:85] = True

        def bands(mate=extra):
            return list(limb._bands(p, old, p.lock, field, mate, np.ones_like(p.g), work))

        with patch.object(limb.cuffs, "detect", return_value=[hit]):
            self.assertFalse(bands(None))
            at = bands()[0].at
            self.assertEqual(len(at[0]), support.sum() - 12)
            for name in ("hardware", "glints", "outside"):
                self.assertFalse(hit[name][at].any())
            stats["owner_support"] = 0.70
            self.assertFalse(bands())
            stats["owner_support"] = 1.0
            p.owners[130:180] = 2
            self.assertFalse(bands())

    def test_plain_rectangle_alone_is_not_a_cuff(self):
        p = self.p
        p.g.fill(194)
        p.g[85:118, 70:163] = 15
        self.assertFalse(
            list(
                limb.cuffs.detect(
                    p.g, p.prior, p.mat, self.field, p.lock, p.claims, p.owners, stop=work
                )
            )
        )

    def link(self):
        return limb.Transfer(
            np.nonzero(self.arm), np.nonzero(self.palm), 1, dict(reason="shoulder-to-wrist")
        )

    def attempt(self, link=None):
        return limb._develop(
            self.p,
            self.old,
            self.old,
            self.old,
            self.p.lock,
            link or self.link(),
            np.ones_like(self.p.g),
            work,
        )

    def test_tones_are_copied_locally_and_not_as_a_flat_fill(self):
        self.old[self.arm] = np.arange(180, 214, dtype="u1").repeat(120)[:, None]
        before = self.old.copy()
        self.p.lock[118, 153] = True
        self.p.claims[114, 192] = 1
        self.old[125, 148] = (239, 8, 1)
        before[125, 148] = (239, 8, 1)
        at, pixels, note = self.attempt()
        self.assertTrue(np.array_equal(before, self.old))
        self.assertTrue(self.arm[at].all())
        self.assertLess(note["after_ab_distance"], note["before_ab_distance"])
        self.assertGreater(len(np.unique(ml.luma(pixels[None]))), 20)
        result = before.copy()
        result[at] = pixels
        self.assertTrue(
            np.array_equal(
                result[self.p.lock | (self.p.claims > 0)], before[self.p.lock | (self.p.claims > 0)]
            )
        )
        self.assertTrue(np.array_equal(result[125, 148], before[125, 148]))
        self.assertEqual(len(note["coordinates_yx_sha256"]), 64)
        self.assertGreater(float(np.median(color.lab(pixels)[:, 1])), 4.0)
        slope.check(self.p.g, before, result)

    def test_wrong_figure_or_frame_cannot_donate(self):
        p = self.p
        frame = np.ones_like(p.g)
        frame[self.palm] = 2
        self.assertIsNone(
            limb._develop(p, self.old, self.old, self.old, p.lock, self.link(), frame, work)
        )
        p.portraits[0]["frame"] = "Q"
        self.assertIsNone(self.attempt())
        p.portraits[0]["frame"] = "P"
        p.owners[119, 176] = 2
        self.assertIsNone(self.attempt())
        p.owners[119, 176] = 1
        p.claims[120, 55] = 1
        self.assertIsNone(self.attempt())
        p.claims[120, 55] = 0
        p.owners[self.palm] = 2
        self.assertIsNone(self.attempt())

    def propose(self, proposals, *, field=None, mate=None):
        p = self.p
        with (
            patch.object(limb.press_spatial, "_free", return_value=10**11),
            patch.object(limb.press_finish, "text_mask", return_value=p.lock),
            patch.object(limb.press_islands, "outlined_marks", return_value=(p.lock, {})),
            patch.object(limb, "_arms", return_value=proposals),
            patch.object(limb, "_bands", return_value=[]),
        ):
            return limb.propose(
                ROOT,
                p,
                self.old,
                self.old,
                self.old,
                p.lock,
                self.field if field is None else field,
                mate,
                work,
            )

    def test_incomplete_or_competing_claims_return_prior_proof(self):
        for n, reason in ((0, "no-evidence"), (2, "surface-budget"), (11, "ambiguous-crowd")):
            proposal, note = self.propose([self.link()] * n)
            self.assertIs(proposal, self.old)
            self.assertEqual(note["reason"], reason)
            self.assertEqual(note["changed"], 0)
        first = self.link()
        piece = limb.Transfer(
            tuple(a[:1850] for a in first.at), first.source, first.actor, first.evidence
        )
        proposal, note = self.propose([piece, piece])
        self.assertIs(proposal, self.old)
        self.assertEqual(note["reason"], "competing-claims")
        rgb, note = self.propose([self.link()])
        self.assertEqual(note["status"], "proposal")
        self.assertEqual(note["changed"], np.any(rgb != self.old, axis=2).sum())
        self.assertTrue(np.array_equal(rgb[~self.arm], self.old[~self.arm]))

    def test_invalid_inputs_and_stop(self):
        with self.assertRaises(ValueError):
            self.propose([], field=self.field.astype("d"))
        with self.assertRaises(ValueError):
            self.propose([], mate=self.old[:-1])
        self.field[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.propose([])
        with self.assertRaises(InterruptedError):
            limb.propose(
                ROOT,
                self.p,
                self.old,
                self.old,
                self.old,
                self.p.lock,
                self.field,
                None,
                lambda: True,
            )

    def test_budget_and_absence_of_context_have_a_safe_exit(self):
        with patch.object(limb.press_spatial, "_free", return_value=0):
            proof, note = limb.propose(
                ROOT, self.p, self.old, self.old, self.old, self.p.lock, self.field, None, work
            )
        self.assertIs(proof, self.old)
        self.assertEqual(note["reason"], "insufficient-memory")
        self.assertEqual(
            seg.request(self.p, self.old, self.p.lock, self.field, None, work), (None, [])
        )

    def test_failed_panel_guard_keeps_material(self):
        p = self.p
        earlier = self.old
        sheet = SimpleNamespace(auxiliary=None, root=ROOT, skin=self.field, panels=[], checks=[])
        old = earlier.copy()
        old[self.arm] -= 1
        trial = earlier.copy()
        trial[self.arm] -= 2
        reports = [dict(panel="P", passed=True, retained=125)]

        def proposal(root, page, start, prior, *args):
            self.assertFalse(prior.flags.writeable)
            return trial, dict(status="proposal", changed=int(self.arm.sum()))

        with (
            patch.object(limb, "propose", side_effect=proposal),
            patch.object(studio.guard, "proof", return_value=(old, dict(budgets=[0]))),
        ):
            final, checks, note = studio.Atelier._limbs(
                sheet,
                p,
                old,
                old,
                p.lock,
                earlier,
                reports,
                reports,
                lambda _: self.fail("must not publish"),
                work,
            )
        self.assertIs(final, earlier)
        self.assertIs(checks, reports)
        self.assertEqual(note["reason"], "panel-budget")
        self.assertEqual(note["changed"], 0)


class Boundaries(unittest.TestCase):
    def setUp(self):
        self.p, self.old, self.palm, self.arm = make_regions()
        self.p.portraits[0]["id"] = "A"
        self.p.captions = []
        detector = seg.hand_shapes
        self.p.reports.update(
            hands=dict(
                detector=detector.MODEL,
                method=detector.VERSION,
                proposals=[dict(rect=PALM, score=0.91, views=["page640", "page960", "tile"])],
            ),
            owners=dict(
                rows=[dict(quality=0.9, figure=0, index=1, frame="P", portrait="A")],
                figures=[dict(score=0.85, rect=BOX)],
            ),
        )
        self.field = np.zeros_like(self.p.g, "f")
        self.field[self.palm] = 0.55

    def examine(self, sight=None, prior=None):
        p = self.p
        if prior is None:
            prior = self.old
        if sight is None:
            sight = six()
        with (
            patch.object(limb.press_spatial, "_reserve", return_value=True),
            patch.object(limb.press_spatial, "_free", return_value=10**11),
            patch.object(limb, "local", return_value=SimpleNamespace(is_file=lambda: True)),
            patch.object(limb.pose, "infer", return_value=sight),
        ):
            rgb, report = limb.propose(
                ROOT, p, self.old, prior, self.old, p.lock, self.field, p.context.copy(), work
            )
        return np.any(rgb != prior, 2), report

    def test_pale_cuff_or_strand_does_not_inherit_the_majority_vote(self):
        for kind, width in ((10, 9), (3, 9), (1, 45)):
            trim = self.arm.copy()
            trim[:, 90 + width :] = False
            self.field[trim] = -1
            self.p.prior[trim] = self.p.mat[trim] = kind
            self.p.context[trim] = self.p.precise[trim] = (202, 205, 208)
            mask, note = self.examine()
            self.assertFalse(mask[trim].any())
            self.assertGreater(mask[self.arm].sum(), 1000)
            self.assertEqual(note["status"], "proposal")

    def test_strong_cold_vote_is_not_two_missing_votes(self):
        warm = np.array([[238, 193, 166]], "u1")
        cold = np.array([[174, 194, 225]], "u1")
        white = np.array([[250, 250, 250]], "u1")
        for a, b, c in ((warm, cold, None), (cold, cold, warm), (warm, warm, cold)):
            accepted, coherent = seg.corroborate((a, b, c))
            self.assertFalse(accepted[0] or coherent[0])
        ok, coherent = seg.corroborate((warm, white, None))
        self.assertTrue(ok[0] and coherent[0])

    def test_neutral_strip_is_not_a_set_of_isolated_highlights(self):
        strip = self.arm.copy()
        strip[:, 135:] = False
        self.field[strip] = -0.35
        self.p.precise[strip] = self.p.context[strip] = (202, 205, 208)
        mask, note = self.examine()
        self.assertFalse(mask[strip].any())
        self.assertGreater(mask[self.arm].sum(), 1000)
        self.assertEqual(note["status"], "proposal")

    def test_disconnected_shoulder_plate_is_not_the_far_arm(self):
        side = six(1)
        for view in side:
            view.joints[:3, :2] = ((185, 42), (160, 57), (130, 65))
        patch_at = np.s_[19:35, 176:194]
        self.p.mat[:90] = self.p.prior[:90] = 10
        self.p.mat[patch_at] = self.p.prior[patch_at] = 1
        self.p.g[patch_at] = 210
        self.old[patch_at] = 210
        self.p.context[patch_at] = self.p.precise[patch_at] = (238, 193, 166)
        mask, report = self.examine(six() + side)
        self.assertTrue(mask[self.arm].any())
        self.assertFalse(mask[patch_at].any())
        self.assertEqual(len(report["views"]), 1)

    def test_neck_in_ink_cannot_attach_a_remote_sleeve(self):
        y, x = np.indices(self.p.g.shape)
        extra = ((x >= 155) & (x < 196) & (y >= 53) & (y < 90)) | (
            (x >= 175) & (x < 182) & (y >= 90) & (y < 111)
        )
        region = (self.arm & (y >= 107) & (y < 127)) | extra
        self.assertTrue(seg._tracks_arm(surface(self.arm, 1), *seg.consensus(six(), 0)))
        self.assertFalse(seg._tracks_arm(surface(region, 1), *seg.consensus(six(), 0)))

    def test_displaced_anchor_cannot_recolour_an_arm(self):
        material = self.old.copy()
        material[self.palm] = (211, 187, 172)
        material = limb.light.exact(material, ml.luma(self.old))
        self.assertTrue(np.array_equal(ml.luma(self.old), ml.luma(material)))
        mask, report = self.examine(prior=material)
        self.assertEqual(report["status"], "abstained")
        self.assertFalse(mask.any())

    def test_anonymous_actors_cannot_share_a_window_or_a_one_pixel_bridge(self):
        people = [dict(score=0.92, rect=BOX), dict(score=0.88, rect=(43, 60, 144, 184))]
        free = trace._unclaimed(people, 0, BOX, self.p.g.shape)
        self.assertFalse(free[111, 122])
        self.assertTrue(free[111, 186])
        self.assertFalse(trace._bridged(self.arm))
        self.arm[:, 139] = 0
        self.arm[119, 139] = 1
        self.assertTrue(trace._bridged(self.arm))

    def test_coincident_forearms_still_require_distinct_witnesses(self):
        good = six(1)
        self.assertIsNotNone(seg.consensus(good, 1, distal=True))
        self.assertIsNone(seg.consensus([good[0]] * 6, 1, distal=True))
        for view in good:
            view.joints[0, 2] = 0.1
        self.assertIsNone(seg.consensus(good, 1, distal=True))

    def test_narrow_fold_interior_gets_pigment_but_the_ink_does_not(self):
        shape = self.arm.copy()
        shape[112:118, 141:146] = 0
        x = dict(stats=dict(band_width=163), support=shape)
        mask = np.zeros_like(self.arm)
        mask[115, 144] = True
        self.p.g[114, 143] = 21
        self.p.owners[113, 143] = 0
        result = limb._fold(self.p, x, 1, mask)
        self.assertTrue(result[115, 142])
        self.assertFalse(result[114, 143] or result[115, 144] or result[113, 143])
        self.assertFalse(result[~self.arm].any())
        self.assertFalse(shape[115, 142])

    def test_hue_refinement_preserves_luminance_and_exposed_boundaries(self):
        ink = np.full((58, 72), 186, "u1")
        ink[:, 27] = 0
        original = np.repeat(ink[..., None], 3, 2)
        goal = original.copy()
        goal[:] = (221, 168, 173)
        goal = limb.light.exact(goal, ml.luma(original))
        allowed = np.zeros_like(ink, bool)
        allowed[:45, :43] = True
        allowed[:, 27] = False
        after = limb._refit(ink, original, original, original, allowed, goal, work)
        self.assertTrue(np.array_equal(after[~allowed], original[~allowed]))
        self.assertTrue(np.array_equal(ml.luma(after), ml.luma(original)))
        self.assertTrue(np.any(after != original))
        self.assertTrue(np.array_equal(after[7, 19], goal[7, 19]))
        slope.check(ink, original, after)


class CommonPrint(unittest.TestCase):
    def test_visible_edge_budget_is_spent_only_once(self):
        g = np.full((51, 64), 173, "u1")
        first = np.repeat(g[..., None], 3, 2)
        for axis in (0, 1):
            prior = first.copy()
            np.swapaxes(prior, axis, 0)[:23] -= 4
            desired = prior.copy()
            np.swapaxes(desired, axis, 0)[:23] -= 5
            out = desired.copy()
            slope.soften(
                prior, desired, out, np.ones(g.size, "f"), slope.budget(g), work, reference=first
            )
            self.assertTrue(np.array_equal(out[prior == desired], prior[prior == desired]))
            slope.check(g, first, out)
            self.assertTrue(np.all((out <= prior) & (out >= desired)))
            self.assertFalse(np.array_equal(out, desired))
            self.assertTrue(np.array_equal(out[0, 0], desired[0, 0]))


if __name__ == "__main__":
    unittest.main()
