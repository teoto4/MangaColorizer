"""Deterministic CPU checks for paired full-page studies. No user data or GPU."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from mip import press_light
from mip.moss_light import luma
from moss_author_set import entry, read, write
import moss_print_compare as trial
import moss_print_gallery as gallery
import moss_print_audit as audit
import moss_print_proof as proof
import moss_print_retry as retry


class PrintTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(128)
        self.src = self.rng.integers(0, 256, (99, 123), dtype='u1')
        self.im = self.rng.integers(0, 256, (99, 123, 3), dtype='u1')

    def test_exact_tone_extremes_odd_sizes_and_no_in_place_edits(self):
        self.src[:, :2] = [0,255]
        before = self.im.copy()
        gray = self.src.copy()
        after = proof.hold_tone(self.src, self.im)
        np.testing.assert_array_equal(luma(after), gray)
        np.testing.assert_array_equal(self.src, gray)
        np.testing.assert_array_equal(self.im, before)
        self.assertTrue((after[:, 0] == 0).all() and (after[:, 1] == 255).all())
        self.assertGreater(np.mean(after[:,:,0] != after[:,:,2]), .9)

    def test_monochrome_stays_monochrome(self):
        mono = np.repeat(self.src[:,:,None], 3, 2)
        np.testing.assert_array_equal(proof.hold_tone(self.src, mono), mono)
        stats = trial.compare_colours(self.src, mono, mono)
        self.assertEqual(stats['change_pct'], 0)
        self.assertIsNone(stats['hue_over30_pct'])

    def test_cannot_pass_different_geometry_or_dtype(self):
        for img in (self.im[1:], self.im.astype('f'), self.im[:,:,0]):
            with self.assertRaises(ValueError):
                proof.hold_tone(self.src, img)

    def test_protects_neutral_paper_and_ink(self):
        gray = self.src < 64
        trial.same_grid(self.im, self.im.copy(), gray)
        broken = self.im.copy()
        broken[gray] = 0
        with self.assertRaises(ValueError):
            trial.same_grid(self.im, broken, gray)

    def test_partial_or_empty_transfer_never_retried(self):
        trial_image = self.im.copy()
        trial_image[0] = 15
        with patch.object(retry.cloth_tones, 'seams', return_value=(trial_image, 1)):
            got, result = retry.settle(self.im, trial_image)
            self.assertFalse(result['retry'])
            np.testing.assert_array_equal(got, trial_image)
        got, result = retry.settle(self.im, self.im.copy())
        self.assertFalse(result['retry'])
        self.assertEqual(result['proposed'], 0)

    def test_total_veto_recovers_isolated_colour_without_touching_ink(self):
        base = np.full((53,83,3), 150, 'u1')
        base[:,41:44] = 0
        proposed = base.copy()
        proposed[:,:41] = [176,135,159]
        proposed = press_light.exact(proposed,luma(base))
        with patch.object(retry.cloth_tones,'seams',return_value=(base.copy(),9)):
            result, stats = retry.settle(base, proposed)
        self.assertTrue(stats['retry'])
        self.assertGreater(stats['changed'], 0)
        np.testing.assert_array_equal(luma(result), luma(base))
        np.testing.assert_array_equal(result[:,41:],base[:,41:])

    def test_ignore_exact_previous_crops_without_changing_answers(self):
        area = audit.unseen(self.src.shape, [(0,1,11,22), (6,1,10,22)])
        self.assertEqual(int((~area).sum()), 16*22)
        other = self.im.copy()
        other[~area] = 0
        masked = audit.colour_scores(self.im, other, area)
        self.assertEqual(masked['de76'], 0)
        self.assertEqual(masked['missed_pct'], 0)
        full = audit.colour_scores(self.im, other, np.ones_like(area))
        self.assertGreater(full['ab_error'], 0)
        self.assertGreater(full['missed_pct'], 0)

    def test_ignore_no_invalid_crops(self):
        for boxes in ([], [(-1,1,7,3)], [(0,0,124,3)], [(0,0,123,99)], [(0,0,10,0)]):
            with self.assertRaises(ValueError):
                audit.unseen(self.src.shape, boxes)

    def test_sharp_hues_are_not_equivalent_to_saturation(self):
        p = np.zeros_like(self.im)
        p[:] = [240,0,0]
        q = p[:,:,::-1]
        stats = trial.compare_colours(self.src,p,q)
        self.assertEqual(stats['hue_over30_pct'],100)
        self.assertGreater(stats['mean_ab'], 100)

    def test_diagnostics_separate_false_tint_from_missing_colour(self):
        target = np.full_like(self.im, 240)
        target[:, :35] = 13
        blue = np.full_like(target, [40,35,230])
        stat = proof.diagnostics(luma(target).astype('u1'), blue, target)
        self.assertGreater(stat['neutral_n'], 0)
        self.assertEqual(stat['neutral_edge_tint'], 100)
        self.assertLess(stat['flat_noise'], .001)

    def test_mean_is_by_page_no_missing_value_imputation(self):
        self.assertEqual(gallery.average([dict(x=2,y=None),dict(x=8,y=2)]), dict(x=5.))

    def test_provenance_and_reuse(self):
        (ROOT/'Logs').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/'Logs') as td:
            f = Path(td)/'recipe.json'
            trial.fix(f,dict(x=1))
            trial.fix(f,dict(x=1))
            with self.assertRaises(ValueError):
                trial.fix(f,dict(x=2))
            self.assertEqual(read(f),dict(x=1))
            with self.assertRaises(FileExistsError):
                write(f,dict(x=3))

    def test_local_album_verified_unicode_and_spaces(self):
        (ROOT/'Logs').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/'Logs') as td:
            d = Path(td)
            output = d/'Книга 1'
            probe = gallery.Album(output)
            files = {}
            pic = d/'Лист 02.png'
            Image.fromarray(self.im).save(pic)
            probe.add(files,'scan','Скан',pic,'Тест')
            probe.add(files,'final','Итог',pic,'Тест','Вариант 2','002.png')
            probe.sheets.append(dict(name='Проверка',left='scan',pages=[
                dict(name='002',book='a</script>b',variants=files,kind='reference',note='')]))
            probe.publish()
            self.assertEqual(entry(pic)['sha256'],entry(output/'Вариант 2/002.png')['sha256'])
            self.assertNotIn('a</script>b',(output/'Сравнить.html').read_text('utf8'))
            self.assertEqual(len(read(output/'summary.json')['links']),2)
            with self.assertRaises(ValueError):
                gallery.Album(output)

    def test_jpeg_control_and_reject_wrong_size(self):
        (ROOT/'Logs').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/'Logs') as td:
            path = Path(td)
            album = gallery.Album(path/'Test')
            pics = {}
            for name in ('scan.png','source.jpg'):
                Image.fromarray(self.im).save(path/name)
                album.add(pics, name.split('.')[0], name, path/name, 'control')
            self.assertEqual(pics['scan']['size'],pics['source']['size'])
            Image.fromarray(self.im[:-1]).save(path/'wrong.jpg')
            with self.assertRaises(ValueError):
                album.add(pics,'bad','bad',path/'wrong.jpg','')


if __name__ == '__main__':
    unittest.main()
