"""Synthetic colour and exposure tests with no model or page input."""

import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
from mip import press_finish as pf, press_proof as proof, press_junction as pj
from mip import moss_light as ml, press_edges as pe, press_margin_band, press_pigment as pg


def case(offset=9, depth=38, rise=20, height=72, width=112):
    """A synthetic caption boundary running across a painted surface."""
    g = np.full((height, width), 210, 'u1')
    base = np.full((*g.shape, 3), (219, 222, 248), 'u1')
    context = base.copy()
    old = np.full_like(base, (224 - depth, 227 - depth, 248 - depth))
    old[:, 11 + offset : 21 + offset] += rise
    base[:, :11] = old[:, :11]
    panels = [dict(id='paper', rect=[0, 0, width, height])]
    layout = dict(panels=panels, texts=[dict(rect=[0, 0, 11, height])])
    zero = np.zeros_like(g)
    page = pf.Page(
        g, context, old, old.copy(), zero.astype(bool), zero + 3, zero, zero, zero, [], layout, {}
    )
    checks = ml.inspect(g, context, old, page.lock, panels)
    return page, base, checks, panels


def review(module, data, **kwargs):
    page, base, checks, panels = data
    return module.review(
        page, base, None, None, None, [], checks, panels, kwargs.pop('sealed', page.lock), **kwargs
    )


def stages(data):
    """Reconstruct the two candidates independently for this no-actor fixture."""
    p, base, _, _ = data
    text = pf.text_mask(p)
    lock = p.lock | text | (p.g <= 32)
    margin, _ = press_margin_band.caption_margin(replace(p, lock=lock), base, text)
    margin, _ = pe.recover(p.g, p.context, base, lock, margin, lambda: False)
    pigment, _ = pg.blend_edges(p, base, margin, lock)
    reserved = lock | np.any(pigment != margin, axis=2)
    raw, _ = pg.restore(p, pigment, reserved)
    exposed, report = pg.constrain(p, pigment, raw, reserved)
    assert 'declined' not in report
    return pigment, exposed, reserved


def compare(data):
    """Require unchanged good pages and unchanged unrelated vetoes."""
    p, base, checks, panels = data
    assert all(c['passed'] for c in checks)
    pf.validate(p, checks, panels, base, pf.text_mask(p))
    pigment, light, reserved = stages(data)
    failed = pg._seams(p.g, base, light).any()
    out, result, report = review(proof, data)
    if not failed:
        assert np.array_equal(out, light)
        return 'unchanged', 0, 0, 0
    assert pg._seams(p.g, base, light).any()
    assert not pg._seams(p.g, base, out).any() and not pg._seams(p.g, pigment, out).any()
    assert np.array_equal(pigment[reserved], out[reserved])
    assert np.all((out >= np.minimum(pigment, light)) & (out <= np.maximum(pigment, light)))
    y = ml.luma(out)
    assert np.all((y == ml.luma(light)) | np.all(out == pigment, axis=2))
    assert not pg._weak(p.g, ml.luma(pigment), y).any()
    assert all(not pe.blocked(pe.geometry(p.g, p.context, b), y).any() for b in (base, pigment))
    assert result == pf.validate(p, checks, panels, out, pf.text_mask(p))
    tone = report['pigment']
    before = int(np.any(light != pigment, axis=2).sum())
    after = int(np.any(out != pigment, axis=2).sum())
    touched = int(np.any(out != light, axis=2).sum())
    assert after == tone['changed']
    kind = 'declined' if not after else 'withdrawn' if tone['junction']['withdrawn'] else 'trimmed'
    return kind, before, after, touched


def strip(width=20):
    p, base, _, _ = case(height=9, width=width)
    p = replace(p, layout={}, g=np.full_like(p.g, 100), context=np.full_like(base, 110))
    base[:] = 110
    base[:, 2:] = 119  # The second edge is restricted by pigment only.
    pigment = np.full_like(base, 110)
    pigment[:, 0] = 100
    exposure = np.full_like(base, 100)
    exposure[:, 1], exposure[:, 2], exposure[:, 3] = 80, 82, 91
    reserved = p.lock.copy()
    reserved[:, 0] = True
    return p, base, pigment, exposure, reserved


def resolve(p, base, pigment, exposure, reserved, **kwargs):
    return pj.resolve(
        p, base, pigment, exposure, reserved, pg._seams(p.g, base, exposure), **kwargs
    )


class ReviewTests(unittest.TestCase):
    def test_native_margin_keep_y(self):
        data = case()
        self.assertEqual(compare(data), ('trimmed', 6984, 6984, 72))
        pigment, light, reserved = stages(data)
        out, result, report = review(proof, data)
        self.assertTrue(np.array_equal(ml.luma(out), ml.luma(light)))
        self.assertTrue(np.array_equal(out[reserved], pigment[reserved]))
        delta = out.astype('i2') - light
        self.assertEqual(np.count_nonzero(delta), 72)
        self.assertTrue((delta[:, 19, 2] == 1).all())
        self.assertEqual(report['pigment']['junction']['waves'], 0)
        self.assertEqual(report['pigment']['junction']['retained'], 6984)
        self.assertTrue(all(c['passed'] for c in result))

    def test_native_rollback_only_when_necessary(self):
        data = case(8, 35, 28)
        self.assertEqual(compare(data), ('withdrawn', 6912, 6840, 72))
        pigment, light, _ = stages(data)
        out, _, _ = review(proof, data)
        changed = np.any(out != light, axis=2)
        self.assertTrue(np.array_equal(out[changed], pigment[changed]))

    def test_clean_page_does_not_enter_repair(self):
        with patch.object(pj, 'resolve', side_effect=AssertionError):
            self.assertEqual(compare(case(rise=0))[0], 'unchanged')

    def test_material_is_never_used_as_a_movable_endpoint(self):
        p, base, _, panels = case()
        p = replace(p, layout={'panels': panels})
        p.prior[:] = 0
        p.g[:] = 182
        base[:] = 200
        p.context[:] = 200
        p.candidate[:] = (132, 173, 164)
        checks = ml.inspect(p.g, p.context, p.candidate, p.lock, panels)
        pigment = base.copy()
        pigment[30:40, 24:38] = (211, 194, 202)
        held = np.any(pigment != base, axis=2)
        light, _ = pg.restore(p, pigment, held)
        data = (p, base, checks, panels)
        # Inject one exact-Y semantic decision. All subsequent passes are real.
        with patch.object(proof.press_fringe, 'inspect', return_value=(pigment, {'changed': 140})):
            out, _, report = review(proof, data)
        joint = report['pigment']['junction']
        self.assertEqual((joint['trimmed'], joint['retained']), (48, 7924))
        self.assertTrue(np.array_equal(out[held], pigment[held]))
        self.assertTrue(np.array_equal(ml.luma(out), ml.luma(light)))

    def test_preexisting_vetoes_still_reach_caller(self):
        data = case()
        p, base, _, panels = data
        original = base.copy()
        prior = ml.inspect(p.g, p.context, base, p.lock, panels)
        for override in (dict(passed=False), dict(retained=999), dict(panel='wrong')):
            bad = [dict(prior[0], **override), *prior[1:]]
            with patch.object(pj, 'resolve', side_effect=AssertionError):
                with self.assertRaisesRegex(ValueError, 'печатного прохода'):
                    review(proof, data, previous_checks=bad)
        self.assertTrue(np.array_equal(original, base))

    def test_no_rescue_of_earlier_seam(self):
        data = case()
        p, base, _, _ = data
        damaged = base.copy()
        damaged[20, 50] = [231, 216, 248]
        self.assertTrue(pg._seams(p.g, base, damaged).any())
        with (
            patch.object(pg, 'blend_edges', return_value=(damaged, {})),
            patch.object(pg, 'restore', return_value=(damaged, {'changed': 0})),
            patch.object(pj, 'resolve', side_effect=AssertionError),
        ):
            with self.assertRaisesRegex(ValueError, 'резкая граница'):
                review(proof, data)

    def test_lost_ink_before_exposure_is_rejected(self):
        p, base, _, panels = case()
        g = np.full_like(p.g, 212)
        g[:, 40:42] = 54
        ink = np.repeat(g[..., None], 3, axis=2)
        p = replace(p, g=g, context=ink, candidate=ink, precise=ink, layout={'panels': panels})
        checks = ml.inspect(g, ink, ink, p.lock, panels)
        damaged = ink.copy()
        damaged[:, 40:42] = 212
        self.assertTrue(pe.blocked(pe.geometry(g, ink, ink), ml.luma(damaged)).any())
        with (
            patch.object(pg, 'blend_edges', return_value=(damaged, {})),
            patch.object(pj, 'resolve', side_effect=AssertionError),
        ):
            with self.assertRaisesRegex(ValueError, 'всех панелей'):
                review(proof, (p, ink, checks, panels))

    def test_local_panel_veto_returns_verified_pigment(self):
        data = case()
        pigment, _, _ = stages(data)
        calls = []

        def veto(*args):
            calls.append(1)
            if len(calls) == 3:
                raise ValueError('local panel veto')
            return pf.validate(*args)

        with patch.object(proof, 'validate', side_effect=veto):
            out, final, report = review(proof, data)
        self.assertEqual(len(calls), 3)
        self.assertTrue(np.array_equal(out, pigment))
        self.assertEqual(report['pigment']['reason'], 'local panel veto')
        self.assertEqual(report['pigment']['changed'], 0)
        self.assertEqual(report['pigment']['junction']['before'], 6984)
        self.assertEqual(report['pigment']['junction']['retained'], 0)
        self.assertTrue(all(c['passed'] for c in final))

    def test_budget_returns_verified_pigment(self):
        data = case()
        pigment, _, _ = stages(data)
        with patch.object(pj, '_LIMIT', 8):
            out, _, report = review(proof, data)
        self.assertTrue(np.array_equal(out, pigment))
        self.assertEqual(report['pigment']['reason'], 'site_limit')

    def test_context_and_sealed_pixels_survive(self):
        p, base, _, panels = case()
        sealed = p.lock.copy()
        sealed[4:12, 87:89] = True
        p.lock[40:43, 61:63] = True
        ink = np.s_[:, 45:110:9]
        p.g[ink] = 23
        base[ink] = 23
        p.candidate[ink] = 23
        p.candidate[:, 33:36] += 16
        p.candidate[p.lock] = base[p.lock]
        p.context[ink] = 23
        checks = ml.inspect(p.g, p.context, p.candidate, p.lock, panels)
        pf.validate(p, checks, panels, base, pf.text_mask(p))
        out, _, report = review(proof, (p, base, checks, panels), sealed=sealed)
        lock = p.lock | sealed | pf.text_mask(p) | (p.g <= 32)
        self.assertTrue(np.array_equal(out[lock], base[lock]))
        self.assertIn('junction', report['pigment'])
        self.assertEqual(ml.inspect(p.g, p.context, out, p.lock, panels)[0]['retained'], 1152)


class SparseTests(unittest.TestCase):
    def test_four_edges_share_one_withdrawal(self):
        p, base, _, _ = case(height=5, width=5)
        p = replace(p, layout={})
        base[:] = 200
        pigment, light = base.copy(), base.copy()
        pigment[2, 2] = 190
        light[2, 2] = 188
        reserved = np.ones_like(p.lock)
        reserved[2, 2] = False
        out, joint = resolve(p, base, pigment, light, reserved)
        self.assertEqual((joint['sites'], joint['withdrawn'], joint['restored_y']), (5, 1, 1))
        self.assertTrue(np.array_equal(out, pigment))

    def test_prefer_one_shared_pixel_over_four_optional_withdrawals(self):
        p, base, _, _ = case(height=5, width=5)
        p = replace(p, layout={})
        base[:] = 200
        pigment = base.copy()
        light = base + 1
        pigment[2, 2] = 191
        light[2, 2] = 189
        out, joint = resolve(p, base, pigment, light, p.lock)
        self.assertEqual(joint['withdrawn'], 1)
        self.assertTrue((out[2, 2] == pigment[2, 2]).all())
        self.assertEqual(int(np.any(out != light, axis=2).sum()), 1)

    def test_two_vertical_pixels_one_blue_level(self):
        p, base, _, _ = case(height=6, width=5)
        p = replace(p, layout={})
        p.g[:3] = 242
        p.g[3:] = 245
        base[:] = [219, 222, 248]
        pigment = base.copy()
        pigment[:3] = [212, 215, 239]
        light = base.copy()
        light[:3] = [193, 195, 215]
        light[3:] = [202, 205, 227]
        out, log = resolve(p, base, pigment, light, p.lock)
        self.assertEqual(log['trimmed'], 5)
        self.assertTrue(np.array_equal(ml.luma(out), ml.luma(light)))
        self.assertTrue((out[2] == [193, 195, 216]).all())
        self.assertTrue(np.array_equal(out[3:], light[3:]))
        self.assertTrue(np.array_equal(out[:2], light[:2]))

    def test_propagate_only_over_new_bad_edges(self):
        p, base, pigment, light, held = strip()
        for array in (p.g, base, pigment, light, held):
            array.flags.writeable = False
        out, log = resolve(p, base, pigment, light, held)
        self.assertEqual((log['waves'], log['withdrawn']), (3, 27))
        self.assertTrue(np.array_equal(out[:, :4], pigment[:, :4]))
        self.assertTrue(np.array_equal(out[:, 4:], light[:, 4:]))
        self.assertFalse(pg._seams(p.g, base, out).any())
        self.assertFalse(pg._seams(p.g, pigment, out).any())

    def test_input_views_and_no_row_wrap(self):
        p, base, pigment, light, held = strip()
        expected, _ = resolve(p, base, pigment, light, held)
        flip = lambda a: np.swapaxes(a[:, ::-1], 0, 1)
        p = replace(p, g=flip(p.g), context=flip(p.context), lock=flip(p.lock))
        out, _ = resolve(p, flip(base), flip(pigment), flip(light), flip(held))
        self.assertTrue(np.array_equal(out, flip(expected)))

    def test_bound_and_cancel(self):
        data = strip()
        data[3][:, 1:] = 80
        snapshot = data[3].copy()
        out, log = resolve(*data)
        self.assertIsNone(out)
        self.assertEqual(log['waves'], 8)
        calls = iter((False, False, False, False, True))
        with self.assertRaises(InterruptedError):
            resolve(*data, stop=lambda: next(calls))
        self.assertTrue(np.array_equal(snapshot, data[3]))

    def test_reserved_exposure_corruption_not_reused(self):
        data = strip()
        data[-1][3, 1] = True
        with self.assertRaisesRegex(ValueError, 'материалы'):
            resolve(*data)

    def test_only_cross_stage_seams_are_eligible(self):
        p, base, _, _ = case(height=5, width=5)
        p = replace(p, layout={})
        base[:] = 200
        light = base.copy()
        light[2, 2] = 188
        out, joint = resolve(p, base, base, light, p.lock)
        self.assertIsNone(out)
        self.assertEqual(joint['declined'], 'exposure_seam')

    def test_mixed_y_requires_weak_and_strong_checks(self):
        for module, name, reason in ((pe, 'blocked', 'strokes'), (pg, '_weak', 'fine_lines')):
            data = strip()
            with patch.object(module, name, return_value=np.ones_like(data[0].g, bool)):
                out, log = resolve(*data)
            self.assertIsNone(out)
            self.assertEqual(log['declined'], reason)

    def test_seeded_dense_conflicts(self):
        rng = np.random.default_rng(20261227)
        tested = 0
        for _ in range(512):
            h, w = map(int, rng.integers(3, 29, size=2))
            p, base, _, _ = case(height=h, width=w)
            p = replace(p, layout={})
            p.g[:] = rng.integers(197, 202, size=p.g.shape, dtype='u1')
            base[:] = rng.integers(198, 203, size=base.shape, dtype='u1')
            pigment = rng.integers(194, 206, size=base.shape, dtype='u1')
            offset = rng.integers(-3, 4, size=base.shape, dtype='i2')
            light = (pigment.astype('i2') + offset).astype('u1')
            held = rng.random(p.g.shape) < 0.17
            light[held] = pigment[held]
            self.assertFalse(pg._seams(p.g, base, pigment).any())
            self.assertFalse(pg._seams(p.g, pigment, light).any())
            fault = pg._seams(p.g, base, light)
            if not fault.any():
                continue
            tested += 1
            out, log = pj.resolve(p, base, pigment, light, held, fault)
            self.assertIsNotNone(out, log)
            self.assertTrue(np.array_equal(out[held], pigment[held]))
            self.assertTrue((out >= np.minimum(pigment, light)).all())
            self.assertTrue((out <= np.maximum(pigment, light)).all())
            self.assertFalse(pg._seams(p.g, base, out).any())
            self.assertFalse(pg._seams(p.g, pigment, out).any())
            self.assertTrue(((ml.luma(out) == ml.luma(light)) | (out == pigment).all(2)).all())
        self.assertGreater(tested, 500)


if __name__ == '__main__':
    unittest.main(verbosity=2)
