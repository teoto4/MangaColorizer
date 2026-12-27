"""Source ink, gutter and spill tests. CPU arrays only, no inference or user files."""

import json
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
import registration
from mip import color_engine as ce, moss_light as ml, press_bubbles as model
from mip import press_finish as pf, press_lettering as caption, press_review as edition
from mip.runtime import digest


def setup():
    g = np.full((509, 512), 239, 'u1')
    box = [100, 80, 240, 220]
    cv2.rectangle(g, (5, 5), (331, 339), 25, 3)
    cv2.circle(g, (170, 150), 72, 255, -1)
    cv2.circle(g, (170, 150), 72, 12, 2)
    cv2.putText(g, 'Hi', (133, 166), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 25, 3, cv2.LINE_AA)
    network = np.zeros((*g.shape, 2), 'u1')
    cv2.circle(network, (170, 150), 72, (255, 255), -1)
    paper = network[:, :, 0] > 128
    job = dict(
        source_hash='0' * 64,
        personal_guidance=False,
        boxes=[[], [box]],
        chapter={},
        config=dict(color_proof=True),
    )
    lock = ce.protected(g, job) | ce.lettering(g, job)
    layout = dict(texts=[dict(rect=box)], panels=[], source=job['source_hash'])
    color = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
    color[(~paper) & (g > 180)] = [233, 208, 184]
    draft = color.copy()
    color[lock] = g[lock, None]
    zero = np.zeros_like(g)
    page = pf.Page(
        g,
        color.copy(),
        color.copy(),
        color.copy(),
        lock,
        zero,
        zero.copy(),
        zero.copy(),
        zero.copy(),
        [],
        layout,
        {},
        captions=(box,),
    )
    return page, color, draft, job, network


def apply(page, base, draft, job, network, prior=None, stop=lambda: False):
    checks = ml.inspect(page.g, page.context, base, page.lock, [])
    if prior is None:
        prior = np.zeros_like(page.g, bool)
    return caption.restore(page, base, base, draft, None, prior, checks, [], job, network, stop)


class TestCaption(unittest.TestCase):
    def test_only_ink_separated_exterior(self):
        p, b, d, j, n = setup()
        out, _, audit = apply(p, b, d, j, n)
        touched = np.any(out != b, axis=2)
        self.assertGreater(touched.sum(), 200)
        self.assertFalse(np.any(touched & ((n[:, :, 0] > 0) | (p.g < 164) | ~p.lock)))
        self.assertEqual(int(touched.sum()), audit['changed'])
        self.assertEqual(audit['scope'], caption.signature(touched))
        self.assertTrue(np.all(out[touched, 0] >= out[touched, 1]))

    def test_no_vote_without_independent_colour(self):
        p, b, d, j, n = setup()
        for draft, net in (
            (d, np.zeros_like(n)),
            (d[:, :, ::-1], n),
            (cv2.cvtColor(p.g, cv2.COLOR_GRAY2RGB), n),
        ):
            out, _, audit = apply(p, b, draft, j, net)
            self.assertEqual(audit['changed'], 0)
            np.testing.assert_array_equal(out, b)

    def test_misplaced_or_disconnected_text_stays_locked(self):
        p, b, d, j, n = setup()
        n[:] = 0
        n[8:58, 20:64, :] = 255
        out, _, audit = apply(p, b, d, j, n)
        self.assertEqual(audit['changed'], 0)
        np.testing.assert_array_equal(out, b)

    def test_never_trust_a_rectangle_without_ink(self):
        p, b, d, j, n = setup()
        p.g[:] = 239
        out, _, audit = apply(p, b, d, j, n)
        self.assertEqual(audit['changed'], 0)
        np.testing.assert_array_equal(out, b)

    def test_explicit_and_previously_touched_patches_have_priority(self):
        p, b, d, j, n = setup()
        prior = np.zeros_like(p.g, bool)
        prior[:112, :] = True
        j['chapter'] = {'guide': {'areas': [dict(kind='keep', rect=[0, 178, 180, 270])]}}
        j['review'] = {'patches': [dict(rect=[170, 175, 280, 260])]}
        out, _, _ = apply(p, b, d, j, n, prior)
        keep = prior | caption.permanent(p.g, j)
        np.testing.assert_array_equal(out[keep], b[keep])

    def test_stop_and_malformed_geometry(self):
        page, base, draft, job, network = setup()
        with self.assertRaises(InterruptedError):
            apply(page, base, draft, job, network, stop=lambda: True)
        with self.assertRaises(ValueError):
            model.geometry(network[:, :, 0], (300, 400))

    def test_inference_boundaries(self):
        for h, w in ((377, 952), (493, 321), (1024, 768)):
            x, where = model._frame(np.zeros((h, w), 'u1'))
            self.assertEqual(x.shape, (1, 1024, 768, 1))
            self.assertTrue((x[0, :, :, 0][where] < 0).all())
            self.assertEqual(x.dtype, np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(model._model(root))
            f = root / 'models/lettering/balloon.onnx'
            f.parent.mkdir(parents=True)
            f.write_bytes(bytes(model.SIZE))
            with self.assertRaises(ValueError):
                model._model(root)

    def test_a_matched_balloon_does_not_authorize_an_unmatched_tail(self):
        p, b, d, j, n = setup()
        # The white island fits the legacy rule for a second block, but
        # only the first, disconnected balloon has geometric support.
        rect = [104, 243, 145, 283]
        p.g[243:325, 104:145] = 255
        p.g[255:261, 120:130] = 16
        j['boxes'][1].append(rect)
        p = replace(
            p, captions=tuple(j['boxes'][1]), lock=ce.protected(p.g, j) | ce.lettering(p.g, j)
        )
        target = np.s_[295:317, 110:140]
        self.assertTrue(p.lock[target].all())
        paper, surface, _ = model.geometry(n, p.g.shape[::-1])
        _, spill, matched = caption.suspects(
            p, paper, surface, pf.text_mask(p), caption.permanent(p.g, j)
        )
        self.assertGreater(matched, 0)
        self.assertFalse(spill[target].any())

    def test_spill_needs_both_material_evidence_and_consistent_owners(self):
        p, b, d, j, n = setup()
        yy, xx = np.indices(p.g.shape)
        paper = n[:, :, 0] > 0
        body = (yy >= 255) & (yy < 289) & (xx >= 104) & (xx < 135)
        p.g[body] = 255
        b[body] = 255
        p.lock[body] = True
        p.mat[:] = p.prior[:] = 1
        p.owners[:, :120] = 1
        p.owners[:, 120:] = 2
        zero = np.zeros_like(body)

        def trial():
            return caption._plan(p, b, d, zero, body, paper, p.lock, None)[0]

        self.assertGreater(np.any(trial() != b, axis=2).sum(), 220)
        p.prior[:] = 0
        np.testing.assert_array_equal(trial(), b)
        p.prior[:] = 1
        b[(xx >= 135) & (yy > 247)] = [187, 152, 120]
        np.testing.assert_array_equal(trial(), b)

    def test_glancing_contact_and_true_white_stay_locked(self):
        p, b, d, j, n = setup()
        p.mat[:] = p.prior[:] = 1
        body = np.zeros_like(p.lock)
        body[255:313, 121:124] = True
        b[body] = 255
        p.lock[body] = True
        p.g[body] = 255
        out, rows = caption._plan(p, b, d, np.zeros_like(body), body, n[:, :, 0] > 0, p.lock, None)
        self.assertFalse(rows)
        np.testing.assert_array_equal(out, b)

    def test_observation_receipt_round_trip_and_tamper(self):
        p, b, d, j, n = setup()
        legacy = registration.protect_text(p.g, j['boxes'])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m = root / 'color-engine/moss'
            folder = m / 'plus/press'
            folder.mkdir(parents=True)

            def put(name, obj):
                path = m / name
                path.write_text(json.dumps(obj), encoding='utf8')
                return digest(path)

            stamp = put('layout.json', p.layout)
            old = put('report.json', dict(layout=dict(sha256=stamp), source=j['source_hash']))
            evidence = (n, dict(sha256=model.MODEL))
            with patch.object(model, 'estimate', return_value=evidence):
                orig = ml.inspect(p.g, p.context, b, p.lock, [])
                out, _, note = edition._optional_paper(
                    root,
                    folder,
                    p,
                    b,
                    b,
                    d,
                    None,
                    np.zeros_like(p.lock),
                    orig,
                    [],
                    j,
                    lambda: False,
                )
            self.assertGreater(note['changed'], 0)
            record = dict(
                source=j['source_hash'],
                version=edition.VERSION,
                parent=old,
                press=dict(review=dict(lettering=note)),
            )
            record['report_sha256'] = put('plus/report.json', record)
            j['color_pass'] = dict(
                version=edition.VERSION, moss_plus=record, moss=dict(report_sha256=old)
            )
            rel = edition.verify_paper(root, j, p.g, out, legacy)
            np.testing.assert_array_equal(rel, np.any(b != out, axis=2) & legacy)
            with patch.dict(j['color_pass']['moss'], report_sha256='f' * 64):
                with self.assertRaises(ValueError):
                    edition.verify_paper(root, j, p.g, out, legacy)
            # Same changed set, different RGB on a legitimately edited pixel.
            altered = out.copy()
            y, x = np.argwhere(np.any(b != out, axis=2))[0]
            altered[y, x, 0] ^= 1
            np.testing.assert_array_equal(np.any(b != out, axis=2), np.any(b != altered, axis=2))
            with self.assertRaises(ValueError):
                edition.verify_paper(root, j, p.g, altered, legacy)
            forged = out.copy()
            forged[150, 163] = 0 if forged[150, 163, 0] else 255
            with self.assertRaises(ValueError):
                edition.verify_paper(root, j, p.g, forged, legacy)
            with (folder / 'lettering.png').open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaises(ValueError):
                edition.verify_paper(root, j, p.g, out, legacy)

    def test_failure_retains_complete_print(self):
        p, b, d, j, n = setup()
        checks = ml.inspect(p.g, p.context, b, p.lock, [])
        args = (Path('.'), Path('.'), p, b, None, d, d, [], checks, [], p.lock, p.lock, checks)
        with patch.object(edition, '_save', side_effect=AssertionError):
            for job, stop in (({}, False), (j, True)):
                result, verified, log = edition.apply(*args, job, lambda: stop)
                self.assertIs(result, b)
                self.assertIs(verified, checks)
                self.assertEqual(log['changed'], 0)
                self.assertEqual(log['status'], 'cancelled' if stop else 'fallback')


if __name__ == '__main__':
    unittest.main()
