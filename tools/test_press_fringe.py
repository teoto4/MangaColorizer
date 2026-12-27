"""Exercise hair-edge proposals on a small, synthetic page without model data."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ENGINE = Path(__file__).resolve().parents[1] / 'engine'
if ENGINE.is_dir():
    sys.path.insert(0, str(ENGINE))

from mip import press_fringe as fringe


def scene(profile=(16, 16, 24, 24, 0), dye=(1, 0, -1)):
    """A neutral wall and ten flat disputed pixels before a printed hair outline."""
    g = np.full((224, 224), 176, np.uint8)
    body = np.s_[48:172, 100:180]
    g[body] = 72
    g[48:172, 100] = 20
    image = np.repeat(g[..., None], 3, axis=2)
    distance = 98 - np.arange(100)
    tint = np.interp(distance, [0, 2, 4, 6, 14], profile)
    image[48:172, :100] = np.rint(176 + tint[:, None] * dye)
    prior = np.zeros_like(g)
    prior[body] = 3
    mat = prior.copy()
    mat[48:172, 89:100] = 3
    actor = dict(id='portrait', frame='panel', head_score=0.93, head=[100, 48, 180, 172])
    panel = dict(id='panel', rect=[0, 0, 224, 224])
    page = SimpleNamespace(
        g=g, prior=prior, mat=mat, owners=np.uint16(mat == 3),
        claims=np.zeros_like(g), strength=np.zeros_like(g), lock=g <= 32,
        portraits=[actor], layout=dict(panels=[panel]),
    )
    return page, image, np.zeros_like(g, bool)


def swap_axes(array):
    return array.swapaxes(0, 1)


def changed(before, after):
    return np.any(before != after, axis=2)


class HairFringe(unittest.TestCase):
    def assert_abstains(self, page, image, text):
        before = image.copy()
        result, stats = fringe.inspect(page, image, text, strict=False)
        np.testing.assert_array_equal(result, before)
        np.testing.assert_array_equal(image, before)
        self.assertEqual(stats['changed'], 0)
        return stats

    def test_repairs_a_verified_halo_in_both_modes(self):
        for strict in (True, False):
            with self.subTest(strict=strict):
                page, image, text = scene()
                before = image.copy()
                result, stats = fringe.inspect(page, image, text, strict=strict, trace=True)
                touched = changed(before, result)
                self.assertGreater(int(touched.sum()), 100)
                self.assertEqual(stats['changed'], int(touched.sum()))
                (report,) = stats['portraits']
                self.assertEqual(report['id'], 'portrait')
                self.assertGreater(report['trace'][0]['strong'], 0)
                self.assertEqual(report['owned'], int(np.sum(touched & (page.owners != 0))))
                self.assertEqual(report['uncertain'], int(np.sum(touched & (page.mat == 3))))
                self.assertEqual(report['owned'] > 0, not strict)
                self.assertFalse(np.any(touched & (page.lock | (page.prior != 0))))
                self.assertFalse(np.any(touched[:, :65]))
                if strict:
                    self.assertFalse(np.any(touched & (page.mat != 0)))
                # The whole synthetic page was neutral before the halo was added.
                reference = page.g[..., None].astype(np.int16)
                initial = np.abs(before - reference).sum()
                final = np.abs(result - reference).sum()
                self.assertLess(final, initial * (0.99 if strict else 0.80))
                np.testing.assert_array_equal(image, before)
                self.assertFalse(np.shares_memory(result, image))

    def test_reaches_the_other_side_and_top_of_a_head(self):
        for side in ('right', 'top'):
            with self.subTest(side=side):
                page, image, text = scene()
                if side == 'right':
                    page.portraits[0]['head'] = [44, 48, 124, 172]
                    transform = np.fliplr
                else:
                    page.portraits[0]['head'] = [48, 100, 172, 180]
                    transform = swap_axes
                for key, value in vars(page).items():
                    if isinstance(value, np.ndarray):
                        setattr(page, key, transform(value))
                image = transform(image)
                result, _ = fringe.inspect(page, image, transform(text), strict=False)
                touched = changed(image, result)
                self.assertTrue(transform(touched)[75:120, 90:96].any())
                self.assertFalse(touched[page.prior == 3].any())

    def test_preserves_gray_and_monotone_colour_ramps(self):
        for profile, dye in (
            ((0, 0, 0, 0, 0), (1, 0, -1)),
            ((28, 24, 20, 16, 0), (1, 0, -1)),
            ((24, 24, 24, 2, 0), (1, 0, -1)),
            ((16, 16, 24, 24, 0), (1, 1, 1)),
        ):
            with self.subTest(profile=profile, dye=dye):
                self.assert_abstains(*scene(profile, dye))

    def test_excludes_manual_and_verified_pixels_even_inside_the_halo(self):
        for field, value in (
            ('lock', True), ('claims', 12), ('strength', 1), ('owners', 2),
            ('prior', 1), ('mat', 2), ('owners', 1),
        ):
            with self.subTest(field=field, value=value):
                page, image, text = scene()
                # A portrait's own background is still off limits outside disputed hair.
                x = 86 if field == 'owners' and value == 1 else 90
                region = np.s_[77:90, x:x + 3]
                if field == 'owners' and value == 2:
                    page.portraits.append(dict(id='other', frame='panel', head_score=0.5))
                getattr(page, field)[region] = value
                result, stats = fringe.inspect(page, image, text, strict=False)
                self.assertGreater(stats['changed'], 0)
                np.testing.assert_array_equal(result[region], image[region])

    def test_unlocked_printed_line_and_its_neighbours_are_preserved(self):
        page, image, text = scene()
        page.g[60:125, 91] -= 11
        image[60:125, 91] -= 11
        result, stats = fringe.inspect(page, image, text, strict=False)
        self.assertGreater(stats['changed'], 0)
        np.testing.assert_array_equal(result[59:126, 90:93], image[59:126, 90:93])

    def test_reserves_caption_and_six_pixel_padding_on_this_page(self):
        page, image, text = scene()
        text[65:110, 86:94] = True
        result, stats = fringe.inspect(page, image, text, strict=False)
        self.assertGreater(stats['changed'], 0)
        np.testing.assert_array_equal(result[59:116, 80:100], image[59:116, 80:100])

    def test_nested_panel_and_boundary_are_excluded_regardless_of_order(self):
        for first in (False, True):
            with self.subTest(first=first):
                page, image, text = scene()
                inset = dict(id='inset', rect=[80, 65, 98, 120])
                page.layout['panels'].insert(0 if first else 1, inset)
                result, stats = fringe.inspect(page, image, text, strict=False)
                self.assertGreater(stats['changed'], 0)
                np.testing.assert_array_equal(result[64:121, 79:99], image[64:121, 79:99])

    def test_other_owners_or_insets_cannot_supply_the_hair_core(self):
        for source in ('portrait', 'inset'):
            with self.subTest(source=source):
                page, image, text = scene()
                if source == 'portrait':
                    page.owners[page.prior == 3] = 2
                    page.portraits.append(dict(id='other', frame='panel', head_score=0.5))
                else:
                    page.layout['panels'].append(dict(id='inset', rect=[100, 40, 180, 175]))
                self.assert_abstains(page, image, text)

    def test_ink_outside_the_authorized_region_cannot_support_a_ray(self):
        for obstruction in ('other', 'inset', 'claimed', 'manual', 'gap'):
            with self.subTest(obstruction=obstruction):
                page, image, text = scene()
                # Only column 100 has a strong dark line. Other hair is too light.
                page.g[48:172, 101:180] = 150
                image[48:172, 101:180] = 150
                if obstruction == 'other':
                    page.owners[48:172, 100:104] = 2
                    page.portraits.append(dict(id='other', frame='panel', head_score=0.5))
                elif obstruction == 'inset':
                    page.layout['panels'].append(dict(id='inset', rect=[100, 40, 102, 175]))
                elif obstruction == 'claimed':
                    page.claims[48:172, 100:104] = 2
                    page.portraits.append(dict(id='other', frame='panel', head_score=0.5))
                elif obstruction == 'manual':
                    strip = np.s_[48:172, 97:100]
                    page.owners[strip] = 0
                    page.prior[strip] = page.mat[strip] = 2
                    page.strength[strip] = 200
                else:
                    # An intervening owner separates a valid line from the open wall.
                    page.owners[48:172, 97:100] = 2
                    page.portraits.append(dict(id='other', frame='panel', head_score=0.5))
                self.assert_abstains(page, image, text)

    def test_own_consensus_hair_can_anchor_a_repair_but_cannot_be_edited(self):
        page, image, text = scene()
        core = (page.prior == 3) & (page.mat == 3)
        page.claims[core] = 1
        before = image.copy()
        result, stats = fringe.inspect(page, image, text, strict=False)
        self.assertGreater(stats['changed'], 0)
        np.testing.assert_array_equal(result[core], before[core])
        page.owners[core] = 0
        self.assert_abstains(page, image, text)

    def test_ownership_uses_original_portrait_number_even_after_a_skip(self):
        page, image, text = scene()
        page.portraits.insert(0, dict(id='skipped', overlay=True))
        self.assert_abstains(page, image, text)
        page.owners[page.owners == 1] = 2
        result, stats = fringe.inspect(page, image, text, strict=False)
        self.assertGreater(stats['portraits'][0]['owned'], 0)
        self.assertTrue(changed(image, result)[page.owners == 2].any())

    def test_donor_must_be_contiguous_unclaimed_and_consistent(self):
        for defect in ('claims', 'owners', 'lock', 'strength', 'noise'):
            with self.subTest(defect=defect):
                page, image, text = scene()
                donor = np.s_[48:172, 79:81]
                if defect == 'noise':
                    image[donor] = [226, 136, 188]
                else:
                    getattr(page, defect)[donor] = 1
                self.assert_abstains(page, image, text)

    def test_requires_confident_geometry_hair_agreement_and_a_printed_contour(self):
        for actor in (
            dict(overlay=True), dict(head_score=0.65), dict(frame='missing'),
            dict(head=[100, 48, 110, 172]), dict(head_score=np.nan), dict(head_score=1.1),
        ):
            with self.subTest(actor=actor):
                page, image, text = scene()
                page.portraits[0].update(actor)
                self.assert_abstains(page, image, text)
        for field in ('prior', 'mat', 'g'):
            with self.subTest(field=field):
                page, image, text = scene()
                getattr(page, field).fill(176 if field == 'g' else 0)
                self.assert_abstains(page, image, text)

    def test_new_colour_step_on_flat_paper_is_vetoed(self):
        g = np.full((19, 27), 166, np.uint8)
        before = np.repeat(g[..., None], 3, axis=2)
        proposal = before.copy()
        proposal[4:15, 9:19] = [210, 135, 120]
        touched = changed(before, proposal)
        self.assertTrue(fringe._new_steps(g, before, proposal, touched))
        self.assertFalse(fringe._new_steps(g, before, before, touched))

    def test_no_strength_and_cancellation(self):
        page, image, text = scene()
        before = image.copy()
        with self.assertRaises(InterruptedError):
            fringe.inspect(page, image, text, lambda: True)
        np.testing.assert_array_equal(image, before)
        page.strength = None
        stats = self.assert_abstains(page, image, text)
        self.assertEqual(stats['status'], 'no-strength')

    def test_rejects_invalid_images_masks_and_duplicate_panel_ids(self):
        page, image, text = scene()
        text[65:110, 86:94] = True
        for bad, mask in (
            (image[:, :-1], text), (image[..., 0], text), (image.astype(np.float32), text),
            (image, text[:-1]), (image, text.astype(np.float32) * 0.5),
        ):
            with self.subTest(shape=bad.shape, mask=mask.shape, dtype=mask.dtype):
                with self.assertRaises(ValueError):
                    fringe.inspect(page, bad, mask)
        for field in ('prior', 'mat', 'owners', 'claims', 'lock', 'strength'):
            with self.subTest(field=field):
                bad_page = SimpleNamespace(**vars(page))
                setattr(bad_page, field, getattr(page, field)[:-1])
                with self.assertRaises(ValueError):
                    fringe.inspect(bad_page, image, text)
        page.layout['panels'].append(dict(id='panel', rect=[80, 65, 98, 120]))
        with self.assertRaises(ValueError):
            fringe.inspect(page, image, text)


if __name__ == '__main__':
    unittest.main()
