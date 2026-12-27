# ruff: noqa: E402
"""MOSS+ 1.6 activation, rollback, output verification and viewer. Synthetic pages only."""

from contextlib import ExitStack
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

import audit_chapter
import test_comparison as compare
import test_moss_checks as pre
import test_press_finish as finish
import test_press_lettering as speech
from mip import bridge, press_bubbles, press_review, press_proof, moss_checks, moss_light
from mip.runtime import digest


class Configuration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_requires_full_explicit_chain(self):
        cfg = pre.configuration()
        with patch.object(moss_checks.ip, 'active', return_value=None):
            moss_checks.configure(
                self.root, cfg, True, 'moss_plus', consensus=True, finish=True, proof=True
            )
            for k in ('moss_checks', 'skin_consensus', 'print_finish', 'color_proof'):
                self.assertIs(cfg[k], True)
            moss_checks.configure(self.root, cfg, True, 'moss_plus', consensus=True, finish=True)
            self.assertNotIn('color_proof', cfg)
            cfg['color_proof'] = True
            moss_checks.configure(self.root, cfg, False, 'legacy')
            self.assertFalse(
                any(
                    k in cfg
                    for k in ('color_proof', 'print_finish', 'skin_consensus', 'moss_checks')
                )
            )
            for requested, consensus, normal, proof in [
                (True, True, True, 1),
                (True, True, True, 'yes'),
                (True, True, False, True),
                (True, False, True, True),
                (False, True, True, True),
                (1, True, True, True),
            ]:
                with (
                    self.subTest(req=requested, cons=consensus, normal=normal, proof=proof),
                    self.assertRaises(ValueError),
                ):
                    moss_checks.configure(
                        self.root,
                        cfg,
                        requested,
                        'moss_plus',
                        consensus=consensus,
                        finish=normal,
                        proof=proof,
                    )
                self.assertNotIn('color_proof', cfg)

    def test_package_identity(self):
        data = json.loads((ROOT / 'Config/lettering-weights.json').read_text('utf8'))
        weights = data['balloons']
        self.assertEqual(
            (weights['bytes'], weights['sha256']), (press_bubbles.SIZE, press_bubbles.MODEL)
        )
        self.assertEqual(weights['license'], 'apache-2.0')
        self.assertIsNone(press_bubbles._model(self.root))
        self.assertFalse(press_bubbles.available(self.root))
        fake = self.root / 'models/lettering/balloon.onnx'
        fake.parent.mkdir(parents=True)
        for size in (96, press_bubbles.SIZE):
            fake.write_bytes(bytes(size))
            with self.assertRaises(ValueError):
                press_bubbles._model(self.root)


class ReturnToPrint(unittest.TestCase):
    setUp = finish.Sheet.setUp
    render = finish.Sheet.call

    def test_opt_out_does_not_invoke_review(self):
        with patch.object(
            press_review, 'apply', side_effect=AssertionError('unexpected review')
        ) as mark:
            _, _, log = self.render()
        mark.assert_not_called()
        self.assertNotIn('review', log)
        self.assertEqual(log['version'], 'moss-plus-1.5')

    def test_unavailable_module_returns_checked_print(self):
        self.job['config']['color_proof'] = True
        with patch.object(press_review, 'apply', side_effect=ImportError('missing module')) as fn:
            result, checks, log = self.render()
        fn.assert_called_once()
        np.testing.assert_array_equal(result, fn.call_args.args[3])
        self.assertIs(checks, fn.call_args.args[12])
        self.assertEqual(log['version'], 'moss-plus-1.5')
        self.assertEqual(log['review']['status'], 'fallback')
        self.assertTrue(all(v['passed'] for v in checks))

    def test_cancel_during_proof_reuses_checked_image(self):
        self.job['config']['color_proof'] = True
        with patch.object(press_proof, 'review', side_effect=InterruptedError()) as review:
            result, checks, log = self.render()
        np.testing.assert_array_equal(result, review.call_args.args[1])
        self.assertIs(checks, review.call_args.kwargs['previous_checks'])
        self.assertEqual(log['version'], 'moss-plus-1.5')
        self.assertEqual(log['review']['status'], 'cancelled')
        self.assertFalse((self.folder / 'press/print.png').exists())

    def test_full_path_on_synthetic_paper(self):
        self.job['config']['color_proof'] = True
        im, checks, data = self.render()
        self.assertEqual(data['version'], 'moss-plus-1.6', str(data['review']))
        self.assertIn(data['review']['status'], ('hypothesis', 'unchanged'))
        self.assertEqual(data['review']['lettering']['status'], 'no-input')
        self.assertEqual(len(data['review']['code']), 12)
        self.assertTrue(all(q['passed'] for q in checks))
        np.testing.assert_array_equal(im[self.page.lock], self.page.context[self.page.lock])
        json.dumps(data, allow_nan=False)

    def test_failed_light_probe_preserves_print_and_original_ink(self):
        self.job['config']['color_proof'] = True
        self.page.reports['light'] = dict(status='unavailable', rows=[])
        im, checks, data = self.render()
        self.assertEqual(data['version'], 'moss-plus-1.6')
        self.assertTrue(all(q['passed'] for q in checks))
        np.testing.assert_array_equal(im[self.page.lock], self.page.context[self.page.lock])

    def test_bad_optional_detector_skips_only_paper(self):
        p, b, d, j, n = speech.setup()
        checked = moss_light.inspect(p.g, p.context, b, p.lock, [])
        args = (
            self.root,
            self.folder,
            p,
            b,
            None,
            d,
            d,
            [],
            checked,
            [],
            np.zeros_like(p.lock),
            p.lock,
            checked,
            j,
            lambda: False,
        )
        for response, mode in (
            (None, 'not-installed'),
            (ValueError('bad weights'), 'fallback'),
            (InterruptedError(), 'cancelled'),
        ):
            with ExitStack() as stack:
                if response is not None:
                    stack.enter_context(
                        patch.object(press_bubbles, 'estimate', side_effect=response)
                    )
                stack.enter_context(patch.object(press_bubbles, '_model', return_value=None))
                im, checks, state = press_review.apply(*args)
            self.assertEqual(state.get('version'), 'moss-plus-1.6', state)
            self.assertEqual(state['lettering']['status'], mode)
            self.assertTrue(all(q['passed'] for q in checks))
            np.testing.assert_array_equal(im[p.lock], b[p.lock])


class CompactComparison(unittest.TestCase):
    setUp = compare.Comparison.setUp
    visit = compare.Comparison.visit

    def trial(self, version, review):
        self.job.update(
            color_engine='moss_plus',
            config=dict(moss_checks=True, print_finish=True, color_proof=True),
        )
        self.job['color_pass'].update(
            mode='moss_plus',
            version=version,
            moss_plus=dict(
                version=version,
                detail=dict(before=15, after=7),
                press=dict(status='hypothesis', review=review),
            ),
        )
        self.visit()
        return self.view.pages[-1]

    def test_changing_print_keeps_real_pair_and_hides_internal_stages(self):
        first = self.work / 'moss/plus/press/print.png'
        first.parent.mkdir(parents=True)
        Image.new('RGB', (50, 60), (4, 95, 111)).save(first)
        review = dict(prior=digest(first), status='hypothesis', lettering=dict(changed=82))
        page = self.trial('moss-plus-1.6', review)
        self.assertTrue(page['compact'])
        self.assertFalse(page['warning'])
        self.assertEqual(set(page['variants']), {'scan', 'beforeproof', 'result'})
        self.assertEqual(self.view.read(page['variants']['beforeproof'])[0], first.read_bytes())
        self.assertTrue(any('реплик' in row for row in page['notes']))
        first.write_bytes(b'changed')
        page = self.trial('moss-plus-1.6', review)
        self.assertNotIn('beforeproof', page['variants'])
        self.assertTrue(any('недоступны' in row for row in page['notes']))

    def test_actual_fallback_is_named(self):
        page = self.trial('moss-plus-1.5', dict(status='fallback'))
        self.assertEqual(page['mode'], 'MOSS+ 1.5')
        self.assertTrue(page['warning'])
        self.assertEqual(set(page['variants']), {'scan', 'result'})
        self.assertTrue(any('1.6' in row and '1.5' in row for row in page['notes']))


class Publication(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.record = self.root / 'Logs/Trial/1'
        self.src = self.root / 'input/source.png'
        self.dst = self.root / 'Result/final.png'
        self.moss = self.record / 'color-engine/moss'
        folder = self.moss / 'plus/press'
        for path in (folder, self.src.parent, self.dst.parent):
            path.mkdir(parents=True)
        self.p, b, d, self.j, n = speech.setup()
        p = self.p
        j = self.j
        Image.fromarray(p.g).save(self.src)
        j.update(
            source=str(self.src),
            source_hash=digest(self.src),
            output=str(self.dst),
            fast=False,
            jpg=False,
            seconds=0.25,
            version='1',
            chapter=dict(hits={}),
        )
        j['config']['mode'] = 'chapter'
        p.layout['source'] = j['source_hash']

        def put(path, data):
            path.write_text(json.dumps(data), encoding='utf8')
            return digest(path)

        j['artifacts'] = put(self.root / 'artifacts.json', {})
        layout = put(self.moss / 'layout.json', p.layout)
        parent = put(
            self.moss / 'report.json', dict(layout=dict(sha256=layout), source=j['source_hash'])
        )
        checked = moss_light.inspect(p.g, p.context, b, p.lock, [])
        with patch.object(
            press_bubbles, 'estimate', return_value=(n, dict(sha256=press_bubbles.MODEL))
        ):
            self.out, _, paper = press_review._optional_paper(
                self.root,
                folder,
                p,
                b,
                b,
                d,
                None,
                np.zeros_like(p.lock),
                checked,
                [],
                j,
                lambda: False,
            )
        self.assertGreater(paper['changed'], 0)
        proof = dict(
            source=j['source_hash'],
            version=press_review.VERSION,
            parent=parent,
            press=dict(review=dict(lettering=paper)),
        )
        proof['report_sha256'] = put(self.moss / 'plus/report.json', proof)
        j['color_pass'] = dict(
            version=press_review.VERSION, moss_plus=proof, moss=dict(report_sha256=parent)
        )
        self.emit(self.out)
        self.changed = np.any(b != self.out, axis=2)

    def emit(self, rgb):
        Image.fromarray(rgb).save(self.dst)
        self.j['output_hash'] = digest(self.dst)
        self.path = self.record / 'run.json'
        self.path.write_text(json.dumps(self.j), encoding='utf8')

    def test_same_protection_across_publication_and_replay(self):
        metrics, evidence = bridge.audit_png(self.root, self.path)
        self.assertEqual(evidence.get('lettering'), 'verified')
        self.assertEqual(metrics['protected_errors'], 0)
        self.assertEqual(metrics['ink_errors'], 0)
        old, released = bridge.printed_area(self.record, self.j, self.p.g, self.out)
        np.testing.assert_array_equal(released, old & self.changed)
        self.assertEqual(metrics['legacy_differences'], int(released.sum()))
        self.assertEqual(metrics['reclassified'], int(released.sum()))
        _, _, _, mask = audit_chapter.read_job(self.record)
        np.testing.assert_array_equal(mask, old & ~released)

    def test_replacing_output_hash_cannot_extend_or_recolor_receipt(self):
        for y, x in (np.argwhere(self.changed)[0], np.argwhere(self.p.g < 20)[0]):
            forged = self.out.copy()
            forged[y, x, 0] ^= 1
            self.emit(forged)
            with self.assertRaises(ValueError):
                bridge.audit_png(self.root, self.path)
            with self.assertRaises(ValueError):
                audit_chapter.read_job(self.record)
            with self.assertRaises(ValueError):
                bridge.printed_area(self.record, self.j, self.p.g, forged)


if __name__ == '__main__':
    unittest.main()
