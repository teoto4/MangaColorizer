# ruff: noqa: E402
"""Material proof evaluated on synthetic pages and publication records only."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
sys.path.insert(0, str(ROOT / 'tools'))
import test_moss_checks as pre
import test_press_finish as finish
import test_press_integration as integration
from test_press_garment import _sheet, _costs
from test_press_pigment import sheet
from mip import bridge, moss_checks, moss_plus, moss_light as ml, press_spatial as sp
from mip import press_material as pm, press_costume as app, press_garment as gar
from mip import press_ensemble as ensemble, press_pigment as pg, press_chroma as color
from mip.runtime import digest


def example(count=2, linked=True):
    p, draft, held = _sheet(count, linked=linked)
    p.g[p.g == 249] = 187
    p.context[p.g == 187] = (83, 142, 215)
    p.precise = p.context.copy()
    p.reports['trace']['portrait_cost'] = _costs(p)
    p.unaltered = np.full_like(p.context, (146, 149, 157))
    image = p.unaltered.copy()
    image[p.lock] = 0
    return p, draft, image, held


class Activation(unittest.TestCase):
    def test_material_switch_is_local_and_checked(self):
        cfg = pre.configuration()
        with patch.object(moss_checks.ip, 'active', return_value=None):

            def run(**kw):
                moss_checks.configure(
                    ROOT, cfg, True, 'moss_plus', consensus=True, finish=True, proof=True, **kw
                )

            run(spatial=True, material=True)
            self.assertIs(cfg['material_proof'], True)
            run(spatial=True)
            self.assertNotIn('material_proof', cfg)
            for value in (1, 0, 'true', None, {}, []):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    run(spatial=True, material=value)
            with self.assertRaises(ValueError):
                run(material=True)
            self.assertNotIn('material_proof', cfg)
            self.assertNotIn('spatial_proof', cfg)

    def test_no_second_forward_pass(self):
        from mip import actor_memory

        p, *_ = example()
        data = ([object(), object()], [{}, {}], None, {})
        with (
            patch.object(moss_plus.portrait_context, 'affinity', return_value=[]) as lookup,
            patch.object(actor_memory, 'cost', return_value=np.eye(2)) as cost,
            patch.object(moss_plus.portrait_context, 'describe', side_effect=AssertionError),
        ):
            obj = moss_plus.portrait_cost(p.portraits, data, 'page')
            self.assertEqual(set(obj), {'source', 'ids', 'cost'})
            self.assertEqual(obj['ids'], [r['id'] for r in p.portraits])
            self.assertIsNone(moss_plus.portrait_cost(p.portraits, None, 'page'))
            self.assertIsNone(moss_plus.portrait_cost(p.portraits[:1], data, 'page'))
            self.assertIsNone(moss_plus.portrait_cost(p.portraits * 17, data, 'page'))
            self.assertIsNone(moss_plus.portrait_cost(p.portraits, ([], data[1]), 'page'))
            lookup.assert_called_once()
            cost.assert_called_once()
            cost.return_value = np.full((2, 2), np.nan)
            self.assertIsNone(moss_plus.portrait_cost(p.portraits, data, 'page'))

    def test_auto_paper_works_without_optional_pose(self):
        run = finish.Sheet('run')
        self.addCleanup(run.doCleanups)
        run.setUp()
        run.job['config'].update(color_proof=True, spatial_proof=True, material_proof=True)
        im, checks, data = run.call()
        self.assertEqual(data['version'], pm.VERSION, data.get('review'))
        self.assertEqual(data['review']['eye_guard']['changed'], 0)
        self.assertEqual(data['review']['open_hand']['changed'], 0)
        for tag in (
            'press_garment',
            'press_costume',
            'press_ensemble',
            'press_skin',
            'press_material',
            'press_chroma',
        ):
            self.assertIn(tag, data['review']['code'])
        self.assertTrue(all(c['passed'] for c in checks))
        np.testing.assert_array_equal(im[run.page.lock], run.page.context[run.page.lock])
        json.dumps(data, allow_nan=False)

    def test_publication_requires_bound_version(self):
        pub = integration.Publication('run')
        self.addCleanup(pub.doCleanups)
        pub.setUp()
        where = pub.moss / 'plus/report.json'
        proof = pub.j['color_pass']['moss_plus']
        pub.j['config'].update(spatial_proof=True, material_proof=True)
        pub.j['color_pass']['version'] = pm.VERSION
        proof['version'] = pm.VERSION
        proof['press']['review']['version'] = pm.VERSION

        def put():
            where.write_text(
                json.dumps({k: v for k, v in proof.items() if k != 'report_sha256'}),
                encoding='utf8',
            )
            proof['report_sha256'] = digest(where)
            pub.emit(pub.out)

        put()
        metrics, report = bridge.audit_png(pub.root, pub.path)
        self.assertEqual(metrics['protected_errors'], 0)
        self.assertEqual(report['lettering'], 'verified')
        pub.j['config']['material_proof'] = False
        put()
        with self.assertRaises(ValueError):
            bridge.audit_png(pub.root, pub.path)
        pub.j['config']['material_proof'] = True
        proof['press']['review']['version'] = sp.VERSION
        put()
        with self.assertRaises(ValueError):
            bridge.audit_png(pub.root, pub.path)

    def test_compact_view_has_one_print(self):
        run = integration.CompactComparison('run')
        self.addCleanup(run.doCleanups)
        run.setUp()
        path = run.work / 'moss/plus/press/print.png'
        path.parent.mkdir(parents=True)
        Image.new('RGB', (50, 60), (4, 95, 111)).save(path)
        original = run.visit

        def visit():
            run.job['config'].update(spatial_proof=True, material_proof=True)
            original()

        run.visit = visit
        v = run.trial(
            pm.VERSION,
            dict(
                prior=digest(path),
                status='hypothesis',
                costume=dict(changed=33),
                complexion=dict(status='abstained', changed=0),
            ),
        )
        self.assertEqual(v['mode'], 'MOSS+ 1.8')
        self.assertFalse(v['warning'])
        self.assertEqual(set(v['variants']), {'scan', 'beforeproof', 'result'})
        self.assertTrue(any('одежды' in note for note in v['notes']))
        for key in ('costume', 'open_hand', 'complexion'):
            with self.subTest(key=key):
                skipped = dict(status='declined', reason='test', changed=0)
                bad = run.trial(pm.VERSION, dict(status='unchanged', **{key: skipped}))
                self.assertTrue(bad['warning'])
                self.assertTrue(any('пропущен' in line for line in bad['notes']))
                safe = dict(status='no-evidence', changed=0)
                good = run.trial(pm.VERSION, dict(status='unchanged', **{key: safe}))
                self.assertFalse(good['warning'])


class HairMapIntegration(unittest.TestCase):
    def test_native_signed_labels_and_png_roundtrip(self):
        from mip import portrait_context
        import test_press_skin as skin
        import io

        p, d, im, held = example()
        rows = [dict(face=q.get('face', q['head']), head=q['head']) for q in p.portraits]
        mask = p.mat.copy()
        x, y, r, b = rows[0]['head']
        mask[y:b, x:r] = 3
        rows[0]['face'] = [x + 5, y + 6, r - 5, b - 2]
        native = portrait_context.hair_claims(p.g, mask, rows)
        native[250:290, 251:261] = 2
        data = io.BytesIO()
        Image.fromarray(native.astype('uint16')).save(data, format='PNG')
        data.seek(0)
        restored = np.asarray(Image.open(data))
        baseline = None
        for labels in (native.astype('uint8'), native, restored):
            p.claims = labels
            out, proof = app.apply(p, im, held, im, d)
            self.assertGreater(proof['changed'], 0)
            np.testing.assert_array_equal(out[labels > 0], im[labels > 0])
            sample = skin.scene()
            page = sample[0]
            page.claims = page.claims.astype(labels.dtype)
            arm, log = skin.run_case(sample)
            self.assertGreater(log['changed'], 0)
            if baseline is not None:
                np.testing.assert_array_equal(out, baseline[0])
                np.testing.assert_array_equal(arm, baseline[1])
            baseline = out, arm

    def test_bad_labels_are_not_wrapped(self):
        from mip import press_open_hand
        import test_press_skin as skin

        for value, name in ((-1, 'int16'), (256, 'uint16'), (2.5, 'float32')):
            p, d, im, held = example()
            p.claims = np.full_like(p.g, value, dtype=name)
            with self.subTest(value=value), self.assertRaises(ValueError):
                gar.maps(p, d)
            q, src, guard, *_ = skin.scene()
            q.claims = np.full_like(q.g, value, dtype=name)
            with self.subTest(value=value), self.assertRaises(ValueError):
                press_open_hand.freeze(q, src, guard)


class Clothes(unittest.TestCase):
    def test_blue_garment_retains_ink_and_locked_pixels(self):
        for count in (2, 3):
            p, d, im, seal = example(count)
            p.mat[250:290, 199:214] = 1
            p.prior[250:290, 229:242] = 1
            p.claims[250:290, 251:261] = 2
            seal[260:277, 270:291] = True
            for z in [im, d, p.context, p.g, p.precise, p.unaltered, seal]:
                z.setflags(write=False)
            out, proof = app.apply(p, im, seal, im, d)
            diff = np.any(out != im, 2)
            self.assertEqual(proof['status'], 'hypothesis')
            self.assertEqual(int(diff.sum()), proof['changed'])
            self.assertEqual(len(proof['transfers']), count)
            self.assertTrue(all(v['kind'] == 'registered' for v in proof['transfers']))
            self.assertFalse(
                np.any(
                    diff
                    & (
                        seal
                        | p.lock
                        | (p.claims > 0)
                        | (p.mat == 1)
                        | (p.prior == 1)
                        | (p.owners == 0)
                    )
                )
            )
            np.testing.assert_array_equal(ml.luma(out), ml.luma(im))
            self.assertFalse(pg._seams(p.g, im, out).any())
            self.assertGreater(int(out[265, 301, 2]) - int(im[265, 301, 2]), 10)
            json.dumps(proof, allow_nan=False)

    def test_without_direct_ownership_or_at_a_scene_cut(self):
        for kind in [
            'missing',
            'other',
            'unconnected',
            'different_tone',
            'mixed_frame',
            'unknown',
            'day_night',
            'stale',
            'prior',
            'foreign',
        ]:
            p, d, im, seal = example(linked=kind != 'unconnected')
            proof = p.reports['trace']['portrait_cost']
            if kind == 'missing':
                del p.reports['trace']['portrait_cost']
            if kind == 'stale':
                proof['ids'].reverse()
            if kind == 'other':
                proof['source'] = 'other'
            if kind == 'unknown':
                p.owners[:] = 0
            if kind == 'mixed_frame':
                p.portraits[1]['frame'] = p.portraits[0]['frame']
            if kind == 'prior':
                p.prior[:] = 1
            if kind == 'foreign':
                proof['cost'][:] = 0.40
            if kind == 'different_tone':
                side = p.g[:, 394:]
                side[side == 187] = 97
            if kind == 'day_night':
                p.reports['light'] = dict(
                    rows=[
                        dict(panel=q['frame'], light=light)
                        for q, light in zip(p.portraits, ['daylight', 'night'])
                    ]
                )
            with self.subTest(veto=kind):
                out, report = app.apply(p, im, seal, im, d)
                self.assertEqual(report['changed'], 0)
                np.testing.assert_array_equal(im, out)

    def test_registered_colours_must_match_each_other(self):
        p, d, im, seal = example()
        p.precise[:, 394:] = (225, 147, 90)
        out, report = app.apply(p, im, seal, im, d)
        self.assertEqual(report['changed'], 0)
        np.testing.assert_array_equal(im, out)

    def test_stop_and_empty_guard(self):
        p, d, im, seal = example()
        with self.assertRaises(InterruptedError):
            app.apply(p, im, seal, im, d, lambda: True)
        seal[:] = True
        self.assertIs(app.apply(p, im, seal, im, d)[0], im)

    def test_same_cool_garment_under_local_cast(self):
        # Only one camera sees the warm wall. Independent local gains
        # would give this costume incompatible colours in the three frames.
        rows = []
        for i, (current, vote) in enumerate(
            [((7, -10), (21, -12)), ((6, -11), (26, -5)), ((6, -12), (19, -24))]
        ):
            centers = np.float32([vote, vote, current, current])
            rows.append(dict(owner=i + 1, centers=centers, role='outer', tone=165))

        def estimates():
            return [app.coherent(q, [x for x in rows if x is not q]) for q in rows]

        shifts = estimates()
        self.assertTrue(all(m == 'joint' for m, v in shifts))
        c = np.stack([q['centers'][-1] for q in rows])
        y = c + np.stack([v for _, v in shifts])
        self.assertLess(float(np.ptp(y, axis=0).max()), float(np.ptp(c, axis=0).max()))
        self.assertTrue((color.norm(y) > color.norm(c)).all())
        rows[-1]['centers'][3] = (-9, 6)
        self.assertTrue(all(s is None for s in estimates()))

    def test_one_good_transitive_match_cannot_vote(self):
        p, d, im, seal = example(3)
        info = gar.maps(p, d)[3]
        group = next(g for g in info['groups'] if g['role'] == 'outer')
        link = p.reports['trace']['portrait_cost']
        peers = [dict(owner=i, tone=180, centers=np.array([[6, 7]] * 4)) for i in [2, 3]]
        self.assertTrue(app.direct_clique(p, info, group['id'], peers, link))
        link['cost'][1, 2] = link['cost'][2, 1] = 0.16
        self.assertFalse(app.direct_clique(p, info, group['id'], peers, link))


class Pigment(unittest.TestCase):
    def test_batch_boundaries_do_not_add_attenuation(self):
        from types import SimpleNamespace

        g = np.full((32, 63), 191, 'u1')
        p = SimpleNamespace(g=g)
        rgb = np.full((*g.shape, 3), 135, 'u1')
        target = rgb.copy()
        target[1::2, 1::2] = (145, 128, 145)
        target[::2, 1::2] = (119, 143, 135)
        target[:, ::3] = (110, 150, 124)
        target = color.pe.exact(target, ml.luma(rgb))
        self.assertTrue(pg._seams(g, rgb, target).any())
        with patch.object(color, '_EDGE_BATCH', 100000):
            whole = color.protect_edges(p, rgb, target, rgb)
        with patch.object(color, '_EDGE_BATCH', 51):
            reduced = color.protect_edges(p, rgb, target, rgb)
        self.assertFalse(pg._seams(g, rgb, reduced).any())
        self.assertTrue((whole != rgb).any())
        np.testing.assert_array_equal(whole, reduced)
        np.testing.assert_array_equal(ml.luma(reduced), ml.luma(rgb))

    def test_constant_luma_under_strong_gamut_compression(self):
        rng = np.random.default_rng(374)
        rgb = rng.integers(0, 256, (15000, 3), dtype='u1')
        rgb[0] = 255
        rgb[1] = 0
        target = rng.uniform(-84, 84, (len(rgb), 2)).astype('f')
        out = color.combine(rgb, target)
        self.assertEqual(out.dtype, rgb.dtype)
        np.testing.assert_array_equal(ml.luma(rgb[None]), ml.luma(out[None]))
        np.testing.assert_array_equal(rgb[:2], out[:2])

    def test_seam_across_two_verified_proofs(self):
        p, im, _ = sheet(print_rgb=(190, 190, 190))
        im[:] = 190
        p.g[:] = 222
        prior = im.copy()
        trial = im.copy()
        prior[32, 55] = trial[32, 55] = (182, 194, 190)
        trial[32, 56] = (198, 186, 190)
        self.assertTrue(pg._seams(p.g, im, trial).any())
        self.assertFalse(pg._seams(p.g, prior, trial).any())
        out = color.protect_edges(p, prior, trial, im)
        self.assertFalse(pg._seams(p.g, im, out).any())
        self.assertFalse(pg._seams(p.g, prior, out).any())
        np.testing.assert_array_equal(ml.luma(prior), ml.luma(out))
        fixed = np.all(prior == trial, 2)
        np.testing.assert_array_equal(out[fixed], prior[fixed])
        self.assertFalse(np.array_equal(out, prior))

    def test_ink_rejects_propagation(self):
        p, im, _ = sheet(print_rgb=(190, 190, 190))
        p.g[:] = 255
        p.g[:, 61] = 0
        im[:] = 190
        im[:, 61] = 0
        preview = im.copy()
        preview[:, :61] = (221, 175, 186)
        preview = color.pe.exact(preview, ml.luma(im))
        out = color.protect_edges(p, im, preview, im)
        np.testing.assert_array_equal(out, preview)
        with self.assertRaises(InterruptedError):
            color.protect_edges(p, im, preview, im, lambda: True)

    def test_abstain_on_ambiguous_opening(self):
        # High material support on either side cannot label a narrow
        # opening continuous with the hem. A wide region remains available.
        g = np.zeros((80, 90), 'u2')
        t = g.copy()
        cells = []
        for i, width in enumerate((0.52, 0.47, 0.45, 0.20), 1):
            x = i * 15
            y = 20
            g[y : y + 9, x : x + 12] = 1
            t[y : y + 9, x : x + 12] = i
            cells.append(
                dict(
                    owner=i,
                    group=1,
                    part=i,
                    box=[x, y, x + 12, y + 9],
                    contact=0.15,
                    role='facing',
                    w=width,
                    scale=width * 0.25,
                    vmin=0.72,
                )
            )
        hold = ensemble.openings(None, g, t, dict(cells=cells), range(1, 5), {'facing': 1})
        np.testing.assert_array_equal(hold, t == 4)

    def test_repeated_costume_needs_three_direct_donors(self):
        p, _, _, _ = example(count=5)
        identity = p.reports['trace']['portrait_cost']
        reference = gar.maps(p, p.context)[3]
        group = next(g for g in reference['groups'] if g['role'] == 'outer')
        rows = []
        for i in range(1, 6):
            row = dict(votes=[j for j in range(1, 6) if i != j])
            rows.append(dict(owner=i, neck=row, cut=row))
        groups = [
            dict(group, role=k, id=i + 1)
            for i, k in enumerate(['outer', 'inner', 'lower', 'sleeve'])
        ]
        report = dict(reference, poses=rows, groups=groups)

        def veto(p, r, g, owner, peer, portraits=None):
            return ['conflict'] if portraits['cost'][owner - 1, peer - 1] > 0.11 else []

        with patch.object(gar, 'pair_vetoes', side_effect=veto):
            x = identity['cost']
            x[1, 3] = x[3, 1] = 0.16
            active = list(ensemble.repeated(p, report, identity))
            self.assertEqual(active[0][0], [1, 2, 3, 4, 5])
            self.assertEqual(active[0][1], [1, 3, 5])
            x[0, 2] = x[2, 0] = 0.16
            self.assertFalse(list(ensemble.repeated(p, report, identity)))

    def test_two_independent_passes_hold_accepted_pixels(self):
        p, im, held = sheet(print_rgb=(190, 190, 190))
        p.g[:] = 235
        im[:] = 190
        stage = pm.Material(ROOT, None)
        face = im.copy()
        face[32, 55] = (182, 194, 190)
        cloth = im.copy()
        cloth[32, 56] = (198, 186, 190)

        def inspect(p, x, guard, base, draft, stop):
            self.assertTrue(guard[32, 55])
            self.assertFalse(x.flags.writeable)
            np.testing.assert_array_equal(x, im)
            return cloth, dict(changed=1, status='hypothesis')

        def check(image):
            self.assertFalse(pg._seams(p.g, im, image).any())
            return ['ok']

        skip = (im, dict(changed=0, status='abstained'))
        with (
            patch.object(sp.press_eye_guarded, 'refine', return_value=skip),
            patch.object(stage, '_hands', return_value=skip),
            patch.object(pm.press_skin, 'apply', return_value=(face, dict(changed=1))),
            patch.object(app, 'apply', side_effect=inspect),
        ):
            z, checks, note = stage.details(p, im, im, [], held, None, [], check, lambda: False)
        self.assertEqual(checks, ['ok'])
        np.testing.assert_array_equal(z[32, 55], face[32, 55])
        self.assertEqual(note['costume']['changed'], 1, note)
        self.assertEqual(note['costume']['join_pixels'], 1)
        self.assertEqual(np.count_nonzero(np.any(z != im, 2)), 2)

    def test_late_error_leaves_valid_skin(self):
        p, im, held = sheet(print_rgb=(190, 190, 190))
        p.g[:] = 185
        im[:] = 190
        face = im.copy()
        face[32, 55] = (182, 194, 190)
        skip = (im, dict(changed=0, status='abstained'))
        stage = pm.Material(ROOT, None)
        with (
            patch.object(sp.press_eye_guarded, 'refine', return_value=skip),
            patch.object(stage, '_hands', return_value=skip),
            patch.object(pm.press_skin, 'apply', return_value=(face, dict(changed=1))),
            patch.object(app, 'apply', side_effect=MemoryError),
        ):
            z, _, note = stage.details(
                p, im, im, [], held, None, [], lambda _: ['yes'], lambda: False
            )
        np.testing.assert_array_equal(z, face)
        self.assertEqual(note['costume']['status'], 'declined')


if __name__ == '__main__':
    unittest.main()
