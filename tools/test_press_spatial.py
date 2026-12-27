# ruff: noqa: E402
"""Optional spatial pass, whole-page transaction and immutable local evidence."""

import json
from pathlib import Path
import sys
import tempfile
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
from test_press_pigment import sheet
from mip import bridge, moss_checks, moss_light as ml, press_review, press_spatial as sp
from mip import press_eye_guarded as eye, press_open_hand as hand, press_hand_pose as pose
from mip import press_pose_views as views
from mip.runtime import digest


class Modes(unittest.TestCase):
    def test_explicit_and_never_inherited(self):
        cfg = pre.configuration()
        with patch.object(moss_checks.ip, 'active', return_value=None):

            def run(**kw):
                moss_checks.configure(
                    ROOT, cfg, True, 'moss_plus', consensus=True, finish=True, **kw
                )

            run(proof=True, spatial=True)
            self.assertIs(cfg['spatial_proof'], True)
            run(proof=True)
            self.assertNotIn('spatial_proof', cfg)
            for value in (1, 0, 'true', None, {}, []):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    run(proof=True, spatial=value)
            with self.assertRaises(ValueError):
                run(proof=False, spatial=True)
            self.assertNotIn('spatial_proof', cfg)
            self.assertNotIn('color_proof', cfg)

    def test_bundle_and_capacity(self):
        spec = json.loads((ROOT / 'Config/pose-weights.json').read_text('utf8'))
        self.assertEqual(spec['pose']['sha256'], pose.DIGEST)
        self.assertEqual(spec['pose']['bytes'], 229320930)
        self.assertEqual(spec['pose']['name'], sp.MODEL.name)
        self.assertEqual(spec['notice']['license'], 'apache-2.0')
        with patch.object(sp, '_free', return_value=1024**3):
            self.assertFalse(sp._reserve('rtmw', 1))
        with patch.object(sp, '_free', return_value=2 * 1024**3):
            self.assertTrue(sp._reserve('rtmw', 768 * 1024**2))
            self.assertFalse(sp._reserve('other', 10))
        with patch.object(sp, '_free', side_effect=OSError()):
            self.assertFalse(sp._reserve('rtmw', 100))

    def test_missing_and_untrusted_pose_file(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / 'wrong.onnx'
            a.write_bytes(b'wrong size')
            for path in (a, Path('relative.onnx')):
                with self.assertRaises(ValueError):
                    pose.infer(path, None, [], lambda: False)

    def test_input_rejections_before_session(self):
        p, im, lock = sheet((256, 256), print_rgb=(193, 191, 187))
        p.precise[:] = p.context[:] = (228, 193, 166)
        p.prior[:] = p.mat[:] = 1
        p.reports.update(
            hands=dict(
                detector=pose.hand_shapes.MODEL,
                method=pose.hand_shapes.VERSION,
                proposals=[
                    dict(score=0.91, rect=[90, 70, 126, 105], views=['page640', 'panel', 'tile'])
                ],
            ),
            owners=dict(figures=[dict(score=0.91, rect=[30, 20, 220, 210])]),
        )
        with patch.object(
            pose, 'infer', side_effect=AssertionError('unexpected inference')
        ) as check:

            def trial(status, **kwargs):
                out, log = hand.apply(p, im, lock, **kwargs)
                self.assertEqual(log['status'], status, log)
                self.assertIs(out, im)

            trial('unavailable')
            trial('insufficient-memory', rtmw='x')
            trial('insufficient-memory', rtmw='x', reserve=lambda stage, size: False)
            p.claims[:] = 1
            trial('no-evidence')
            p.claims[:] = 0
            lock[:] = True
            trial('no-evidence')
            lock[:] = False
            p.reports['hands']['detector'] = 'another'
            trial('no-evidence')
            check.assert_not_called()
        with self.assertRaises(InterruptedError):
            hand.apply(p, im, lock, stop=lambda: True)

    def test_auto_paper_works_without_optional_pose(self):
        run = finish.Sheet('run')
        self.addCleanup(run.doCleanups)
        run.setUp()
        run.job['config'].update(color_proof=True, spatial_proof=True)
        im, checks, data = run.call()
        self.assertEqual(data['version'], sp.VERSION, data.get('review'))
        self.assertEqual(data['review']['eye_guard']['changed'], 0)
        self.assertEqual(data['review']['open_hand']['changed'], 0)
        for tag in ('press_eye_guarded', 'press_surface', 'press_spatial', 'press_hand_pose'):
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
        pub.j['config']['spatial_proof'] = True
        pub.j['color_pass']['version'] = sp.VERSION
        proof['version'] = sp.VERSION
        proof['press']['review']['version'] = sp.VERSION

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
        proof['press']['review']['version'] = press_review.VERSION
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
            run.job['config']['spatial_proof'] = True
            original()

        run.visit = visit
        v = run.trial(
            sp.VERSION, dict(prior=digest(path), status='hypothesis', open_hand=dict(changed=33))
        )
        self.assertEqual(v['mode'], 'MOSS+ 1.7')
        self.assertFalse(v['warning'])
        self.assertEqual(set(v['variants']), {'scan', 'beforeproof', 'result'})
        self.assertTrue(any('кисти' in note for note in v['notes']))


class Transaction(unittest.TestCase):
    def setUp(self):
        self.p, self.img, self.lock = sheet(print_rgb=(190, 190, 190))
        self.img[:] = 190
        self.step = sp.Spatial(ROOT)
        self.args = [
            self.p,
            self.img,
            self.img,
            [],
            self.lock,
            None,
            ['previous'],
            lambda a: ['checked'],
            lambda: False,
        ]

    def amend(self, loc):
        trial = self.img.copy()
        trial[loc] = (193, 189, 187)
        self.assertTrue(np.array_equal(ml.luma(self.img), ml.luma(trial)))
        return trial, dict(changed=1, status='hypothesis')

    def test_disjoint_optional_changes_and_bad_union(self):
        a, b = self.amend((30, 70)), self.amend((40, 90))
        with (
            patch.object(eye, 'refine', return_value=a),
            patch.object(self.step, '_hands', return_value=b),
        ):
            out, tests, log = self.step.details(*self.args)
        self.assertEqual(sum(q['changed'] for q in log.values()), 2)
        self.assertEqual(int(np.any(out != self.img, 2).sum()), 2)
        self.assertEqual(tests, ['checked'])
        self.assertFalse(self.lock.any())
        self.assertTrue(np.all(self.img == 190))
        with (
            patch.object(eye, 'refine', return_value=a),
            patch.object(self.step, '_hands', return_value=a),
        ):
            out, tests, log = self.step.details(*self.args)
        np.testing.assert_array_equal(out, a[0])
        self.assertEqual(log['open_hand']['status'], 'declined')

    def test_late_failure_preserves_previous_verified_changes(self):
        a, b = self.amend((30, 70)), self.amend((40, 90))
        with (
            patch.object(eye, 'refine', return_value=a),
            patch.object(self.step, '_hands', return_value=b),
        ):

            def check(z):
                if np.any(z[40, 90] != self.img[40, 90]):
                    raise ValueError('rejected')
                return ['checked']

            self.args[-2] = check
            out, tests, log = self.step.details(*self.args)
        np.testing.assert_array_equal(out, a[0])
        self.assertEqual(log['open_hand']['changed'], 0)
        self.assertEqual(tests, ['checked'])

    def test_colour_may_not_overturn_prior_ink_or_exposure(self):
        self.lock[30, 70] = True
        a = self.amend((30, 70))
        b = self.img.copy()
        b[50, 80] = 90
        with (
            patch.object(eye, 'refine', return_value=a),
            patch.object(self.step, '_hands', return_value=(b, dict(changed=1))),
        ):
            out, tests, log = self.step.details(*self.args)
        np.testing.assert_array_equal(out, self.img)
        self.assertEqual(tests, ['previous'])
        self.assertTrue(all(q['status'] == 'declined' for q in log.values()))

    def test_interruption_not_suppressed(self):
        with (
            patch.object(eye, 'refine', side_effect=InterruptedError()),
            self.assertRaises(InterruptedError),
        ):
            self.step.details(*self.args)

    def test_protect_input_and_optional_metadata(self):
        def corrupt(page, image, *args):
            image[3, 3] = 0

        with (
            patch.object(eye, 'refine', side_effect=corrupt),
            patch.object(self.step, '_hands', return_value=(self.img, dict(changed=10))),
        ):
            out, tests, log = self.step.details(*self.args)
        self.assertTrue(np.all(out == 190))
        self.assertFalse(sum(row['changed'] for row in log.values()))
        self.assertEqual(tests, ['previous'])

    def test_paper_validates_previous_and_does_not_override_deliberate_light(self):
        self.args[5] = self.img.copy()
        q = self.img.copy()
        q[27, 38] += 1
        with patch.object(sp.press_paper, 'restore', return_value=(q, dict(changed=1))):
            a, tests, log = self.step.details(*self.args)
            np.testing.assert_array_equal(a, q)
            self.assertEqual(tests, ['checked'])
            self.assertEqual(log['plain_paper']['changed'], 1)
            first = self.img.copy()
            first[27, 38] -= 2
            self.args[1] = first
            a, tests, log = self.step.details(*self.args)
            np.testing.assert_array_equal(a, self.img)
            self.assertEqual(tests, ['previous'])
            self.assertEqual(log['plain_paper']['status'], 'declined')
        with (
            patch.object(sp.press_paper, 'restore', side_effect=InterruptedError()),
            self.assertRaises(InterruptedError),
        ):
            self.step.details(*self.args)

    def test_paper_transaction_refuses_chroma_and_overshoot(self):
        self.args[5] = self.img.copy()
        for value in [(190, 189, 191), (199, 199, 199), (150, 150, 150)]:
            q = self.img.copy()
            q[29, 42] = value
            with (
                self.subTest(value=value),
                patch.object(sp.press_paper, 'restore', return_value=(q, dict(changed=1))),
            ):
                a, tests, log = self.step.details(*self.args)
                np.testing.assert_array_equal(a, self.img)
                self.assertEqual(tests, ['previous'])
                self.assertEqual(log['plain_paper']['status'], 'declined')


class Keypoints(unittest.TestCase):
    def test_simcc_reverses_flip_and_checks_shape(self):
        pos = np.float32([6, 19])
        x = np.zeros((1, 133, 576), 'f')
        y = np.zeros((1, 133, 768), 'f')
        x[:, :, 128] = 3
        y[:, :, 200] = 4
        a = views._decode(x, y, 2, pos, False)
        b = views._decode(x, y, 2, pos, True)
        np.testing.assert_array_equal(a[5], np.float32([134, 219, 3]))
        np.testing.assert_array_equal(b[5], np.float32([452, 219, 3]))
        with self.assertRaises(ValueError):
            views._decode(x[:, :132], y, 1, pos, False)
        y[0, 2, 2] = np.nan
        with self.assertRaises(ValueError):
            views._decode(x, y, 1, pos, False)

    def test_paired_consensus_cannot_count_a_view_twice(self):
        b = (4, 4, 126, 126)
        q = np.full((24, 3), 4, 'f')
        q[:, :2] = np.stack([np.arange(24) + 30, np.arange(24) + 20], 1)
        a = views.View(0, b, 0, views.PADS[0], False, q)
        d = views.View(0, b, 1, views.PADS[0], True, q)
        self.assertEqual(views.gather([a]), [])
        with self.assertRaises(ValueError):
            views.gather([a, a])
        self.assertEqual(len(views.gather([a, d])), 1)
        self.assertEqual(len(views.gather([a, views.View(1, b, 1, views.PADS[0], True, q)])), 0)
        q[3, 0] = np.inf
        with self.assertRaises(ValueError):
            views.View(0, b, 1, views.PADS[0], True, q)

    def test_unknown_and_foreign_owner(self):
        p, _, _ = sheet()
        q = type('Hand', (), dict(person=[5, 5, 50, 68]))()
        p.reports['owners'] = dict(figures=[dict(rect=q.person)], rows=[])
        self.assertEqual(pose.owner(p, q, 1), 0)
        p.portraits.append(dict(id='A'))
        rows = p.reports['owners']['rows']
        rows.append(dict(figure=0, index=1, portrait='A', frame='scene'))
        self.assertEqual(pose.owner(p, q, 1), 1)
        rows[0]['portrait'] = 'B'
        self.assertIsNone(pose.owner(p, q, 1))
        rows[0]['portrait'] = 'A'
        self.assertIsNone(pose.owner(p, q, 0))
        rows.append(dict(rows[0]))
        self.assertIsNone(pose.owner(p, q, 1))

    def test_colour_jump_after_a_prior_weak_step(self):
        p, im, _ = sheet()
        a = im.copy()
        a[:, 72:, 1] += 9
        b = a.copy()
        b[:, 72:, 1] += 3
        f = hand._new_seam(p.g, a, b)
        self.assertTrue(f[:, 71:73].all())
        self.assertFalse(f[:, :70].any())


if __name__ == '__main__':
    unittest.main()
