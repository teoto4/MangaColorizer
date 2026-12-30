from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

import story_ink as inks
import story_ink_check as review
import story_ink_gallery as view
from mip.ink_restore import LIGHT, restore


def pair(shift=None):
    """Odd native dimensions. The frame anchors a missing or displaced stroke."""
    scan = np.full((199, 225), 218, np.uint8)
    raw = np.full(scan.shape + (3,), [206, 147, 98], np.uint8)
    cv2.rectangle(scan, (8, 8), (196, 186), 7, 3)
    cv2.rectangle(raw, (8, 8), (196, 186), (6, 5, 4), 3)
    scan[35:138, 72:74] = 12
    if shift is not None:
        raw[35:138, 72+shift:74+shift] = [38, 23, 17]
    return scan, raw, np.zeros_like(scan, bool)


class Strokes(unittest.TestCase):
    def test_quiet_area_recovers_only_the_lost_mark(self):
        s, r, mask = pair()
        s.setflags(write=False)
        r.setflags(write=False)
        p = restore(s, r, mask)
        self.assertEqual(p.shape, r.shape)
        self.assertEqual(p.dtype, np.uint8)
        self.assertTrue(np.all(p <= r))
        self.assertTrue(np.all(p[46:120, 72:74, 0] < 170))
        self.assertTrue(np.all(s[np.any(r != p, axis=2)] == 12))
        np.testing.assert_array_equal(p, restore(s, r, mask))
        np.testing.assert_array_equal(p, review.confirm(s, r, p))

    def test_shifted_stroke_is_not_printed_twice(self):
        for dx in range(1, 16):
            with self.subTest(dx=dx):
                s, r, mask = pair(dx)
                np.testing.assert_array_equal(r, restore(s, r, mask))

    def test_existing_dark_ink_never_lifted(self):
        s, r, mask = pair(0)
        r[35:138, 72:74] = [0, 0, 0]
        np.testing.assert_array_equal(r, restore(s, r, mask))

    def test_protect_highlights_and_box_boundary(self):
        s, r, _ = pair()
        r[46:60, 72:74] = [LIGHT, LIGHT, LIGHT]
        mask = inks.mask(s.shape, [dict(box=[71, 72, 81, 80])],
                         [dict(p=[[56, 88], [79, 88], [82, 98], [46, 98]])])
        p = restore(s, r, mask)
        np.testing.assert_array_equal(p[mask], r[mask])
        np.testing.assert_array_equal(p[46:60], r[46:60])
        self.assertTrue(mask[68, 67] and mask[93, 73])
        self.assertFalse(mask[68, 66])
        self.assertTrue(np.any(p[104:124] != r[104:124]))

    def test_whole_protected_or_exact_copy(self):
        s, r, mask = pair()
        self.assertIsNot(restore(s, r, ~mask), r)
        np.testing.assert_array_equal(r, restore(s, r, ~mask))
        mono = np.repeat(s[:, :, None], 3, 2)
        np.testing.assert_array_equal(mono, restore(s, mono, mask))

    def test_flat_ink_fills_and_isolated_specks_are_not_strokes(self):
        s, r, mask = pair()
        s[32:145, 44:130] = 0
        s[152, 165] = 3
        z = restore(s, r, mask)
        np.testing.assert_array_equal(z[42:135, 54:120], r[42:135, 54:120])
        np.testing.assert_array_equal(z[152, 165], r[152, 165])

    def test_unrelated_or_incompatible_inputs_refused(self):
        s, r, m = pair()
        for bad in ((s[1:], r, m), (s, r[:, ::2], m), (s, r, m.astype('uint8')),
                    (s, r, m[:, :-1]), (s.astype('f'), r, m), (s, r[:, :, 0], m),
                    (s, np.full_like(r, 160), m)):
            with self.assertRaises(ValueError):
                restore(*bad)

    def test_invalid_guards(self):
        for box in ([-1, 3, 20, 20], [1, 0, 2, 41], [0, 0, True, 12], [4, 8, 9, 8]):
            with self.assertRaises(ValueError):
                inks.mask((40, 40), [dict(box=box)], [])
        with self.assertRaises(ValueError):
            inks.mask((40, 40), [], [dict(p=[[4, 4], [6, 7], [4, 6], [7, 3]])])

    def test_short_mark_requires_directional_evidence(self):
        s, r, _ = pair()
        preview = r.copy()
        preview[68:75, 72:74] = 55
        preview[95:128, 72:74] = 55
        kept = review.confirm(s, r, preview)
        np.testing.assert_array_equal(kept[68:75], r[68:75])
        np.testing.assert_array_equal(kept[95:128], preview[95:128])
        r[35:138, 72:74] = [126, 111, 95]
        preview = r.copy()
        preview[68:75, 72:74] = 65
        np.testing.assert_array_equal(review.confirm(s, r, preview), preview)

    def test_no_change_is_a_valid_review(self):
        s, r, _ = pair()
        np.testing.assert_array_equal(review.confirm(s, r, r), r)
        with self.assertRaises(ValueError):
            review.confirm(s, r, r[2:])


class Preview(unittest.TestCase):
    def setUp(self):
        tree = tempfile.TemporaryDirectory()
        self.addCleanup(tree.cleanup)
        home = Path(tree.name)
        job = self.job = home/'job'
        self.guard, self.output = home/'qa.json', home/'preview'
        s, r, _ = pair()
        self.scan, self.raw = job/'scans/001.png', job/'Raw/001.png'
        for file, pixels in [(self.scan, s), (self.raw, r)]:
            file.parent.mkdir(parents=True)
            Image.fromarray(pixels).save(file)
        row = dict(index=1, action='color', size=[225, 199])
        source = dict(row, sha256='0'*64, scan=inks.digest(self.scan))
        proof = dict(row, file='001.png', source=source['sha256'], sha256=inks.digest(self.raw))
        inks.release.write(job/'plan.json', dict(version='reading-release/1', pages=[source]))
        inks.release.write(job/'proof/001.json', proof)
        inks.release.write(job/'edition.json', dict(plan=inks.digest(job/'plan.json'), pages=[proof]))
        self.qa = dict(source=proof['source'], raw=proof['sha256'], n=1, lines=[], bars=[])
        inks.release.write(self.guard, self.qa)

    def run_preview(self):
        return inks.experiment(self.job, 1, self.guard, self.output)

    def test_receipt_and_fresh_folders(self):
        receipt = self.run_preview()
        self.assertEqual(receipt['raw'], inks.digest(self.raw))
        self.assertEqual(receipt['scan'], inks.digest(self.scan))
        self.assertEqual(receipt['page'], inks.digest(self.output/'page.png'))
        self.assertEqual(receipt['change'], inks.digest(self.output/'change.png'))
        self.assertGreater(receipt['changed'], 100)
        with self.assertRaises(FileExistsError):
            self.run_preview()
        result = review.check(self.job, self.output, self.output/'checked')
        self.assertEqual(result['preview'], receipt['page'])
        self.assertEqual(result['changed'] + result['reverted'], receipt['changed'])
        self.assertEqual(receipt['raw'], inks.digest(self.raw))

    def test_tampered_scan_or_wrong_guard_rejected_before_publication(self):
        for key, value in [('source', '1'*64), ('raw', '2'*64), ('n', 2)]:
            guard = self.guard.with_name(key+'.json')
            inks.release.write(guard, self.qa | {key: value})
            with self.assertRaises(ValueError):
                inks.experiment(self.job, 1, guard, self.output)
        self.scan.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.run_preview()
        self.assertFalse(self.output.exists())

    def test_tampered_raw_or_wrong_position(self):
        with self.assertRaises(ValueError):
            inks.experiment(self.job, 0, self.guard, self.output)
        self.raw.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.run_preview()
        self.assertFalse(self.output.exists())

    def test_review_rejects_altered_preview(self):
        self.run_preview()
        (self.output/'page.png').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            review.check(self.job, self.output, self.output/'checked')
        self.assertFalse((self.output/'checked').exists())

    def test_gallery_and_protected_text_are_reproducible(self):
        shelf = self.output
        self.output = shelf/'001'
        self.guard = self.guard.with_name('001.json')
        inks.release.write(self.guard, self.qa | dict(lines=[dict(box=[44, 49, 88, 62])]))
        self.run_preview()
        review.check(self.job, self.output, self.output/'checked')
        data = [dict(number=1, title='Example', note='</script><script>unexpected()',
                     focus=0, areas=[['fold', [50, 30, 94, 145]]])]
        inks.release.write(shelf/'review.json', data)
        first = view.gallery(self.job, self.guard.parent, shelf)
        self.assertIn('Размах RGB', (shelf/'Review.txt').read_text('utf-8-sig'))
        second = view.gallery(self.job, self.guard.parent, shelf)
        self.assertEqual(first, second)
        self.assertEqual(first[0]['values']['final']['touched'], 0)
        self.assertEqual(first[0]['values']['raw']['pixels'], 0)
        self.assertGreater(first[0]['values']['final']['pixels'], 0)
        self.assertNotIn('</script><script>unexpected()', (shelf/'Index.html').read_text('utf-8'))
        for fname in ('scan', 'raw', 'trial', 'page', 'checked/page', 'map'):
            with Image.open(self.output/(fname+'.png')) as im:
                self.assertEqual(im.size, (225, 199))

    def test_reject_invalid_measurement_or_missing_template(self):
        s, r, mask = pair()
        for areas in ([], [('too wide', [0, 0, 240, 15])], [('blank', [100, 100, 120, 115])]):
            with self.assertRaises(ValueError):
                view.metrics(s, r, r, mask, areas)
        with self.assertRaises(ValueError):
            view.render([], '<p>Missing data</p>')
