"""Paired eye rescue uses only synthetic ink and low-confidence measurements."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))
from mip import moss_light as ml, press_sclera, press_sclera_pair as pair


def _maps():
    y, x = np.indices((24, 24), dtype='f') - 11.5
    def iris(side):
        return np.exp(-0.5 * (x * x + y * y) * (side / 24 / 2.7) ** 2)
    lid = np.exp(-(x * 56 / 24 / 14) ** 4 - (y * 56 / 24 / 8.5) ** 4)
    return np.stack((iris(34), iris(56), lid))


def _eyes():
    g = np.full((160, 300), 245, np.uint8)
    rgb = np.full((*g.shape, 3), [251, 215, 187], np.uint8)
    lock = np.zeros_like(g, bool)
    pairs = []
    for x in (82, 222):
        c = (x, 80)
        for img, white, ink in ((g, 254, 12), (rgb, (241, 241, 241), (29, 22, 23))):
            cv2.ellipse(img, c, (28, 17), 0, 0, 360, white, -1)
            cv2.ellipse(img, c, (28, 17), 0, 0, 360, ink, 2)
            cv2.circle(img, c, 7, ink, 1)
            cv2.circle(img, c, 2, ink, -1)
        rgb[75:85, x + 10:x + 19] = [207, 248, 216]
        rgb[75:85, x - 19:x - 10] = [250, 220, 199]
        rgb[75:78, x + 1:x + 4] = [159, 228, 151]
        lock[78, x + 14] = True
        site = dict(id='sample', peak=0.235, x=(x + 40) / 2, y=80, rect=[-40, -80, 360, 320])
        pairs.append((site, _maps()))
    return SimpleNamespace(g=g, lock=lock | (g < 32), candidate=rgb), pairs


class PairedSclera(unittest.TestCase):
    def test_two_matching_halos_keep_luma_pupils_highlights_lashes_and_locks(self):
        page, pairs = _eyes()
        self.assertEqual(press_sclera.clean(page, pairs)[2], [])
        before = page.candidate.copy()
        changed, log = pair.clean(page, page.candidate, pairs)
        self.assertEqual(len(log), 2)
        json.dumps(log, allow_nan=False)
        pixels = np.any(changed != before, axis=2)
        self.assertEqual(int(pixels.sum()), sum(r['pixels'] for r in log))
        self.assertFalse(pixels[page.lock].any())
        self.assertFalse(pixels[page.g != 254].any())
        for x in (82, 222):
            self.assertTrue(pixels[80, x + 14])
            self.assertFalse(pixels[72:89, x - 8:x + 9].any())
            self.assertLess(int(np.ptp(changed[80, x + 14])), 15)
        np.testing.assert_array_equal(ml.luma(before), ml.luma(changed))
        np.testing.assert_array_equal(before, page.candidate)
        reversed_result, _ = pair.clean(page, page.candidate, pairs[::-1])
        np.testing.assert_array_equal(changed, reversed_result)

    def test_skin_tint_needs_a_pair_and_verified_upper_and_lower_lids(self):
        p, pairs = _eyes()
        p.candidate[78, 68] = [255, 249, 242]
        out, log = pair.clean(p, p.candidate, pairs)
        self.assertEqual(len(log), 2)
        self.assertTrue(all(row['skin_cast'] > 0 for row in log))
        self.assertFalse(np.array_equal(out[80, 68], p.candidate[80, 68]))
        np.testing.assert_array_equal(out[78, 68], p.candidate[78, 68])
        np.testing.assert_array_equal(out[p.g != 254], p.candidate[p.g != 254])
        # Suppressing the lower lid removes permission to neutralize warmth.
        p.g[91:, :] = 245
        out, log = pair.clean(p, p.candidate, pairs)
        self.assertEqual(len(log), 2)
        self.assertTrue(all(row['skin_cast'] == 0 for row in log))
        np.testing.assert_array_equal(out[80, 68], p.candidate[80, 68])

    def test_single_eye_identity_conflict_missing_pupil_or_weak_maps_abstain(self):
        p, pairs = _eyes()
        a, maps = pairs[0]
        weak = maps.copy()
        weak[1] *= 0.2
        for items in ([], pairs[:1], pairs + [(dict(a, id='someone-else'), maps)],
                      [(a, weak), pairs[1]], [pairs[1], (dict(a, id='different'), maps)]):
            out, log = pair.clean(p, p.candidate, items)
            self.assertIs(out, p.candidate)
            self.assertEqual(log, [])
        p.g[77:84, 79:86] = 254
        self.assertEqual(pair.clean(p, p.candidate, pairs)[1], [])

    def test_clean_peer_or_global_lighting_is_not_a_local_halo(self):
        p, pairs = _eyes()
        # The small green iris highlight alone is not evidence of spill.
        p.candidate[75:85, 92:101] = 241
        self.assertEqual(pair.clean(p, p.candidate, pairs)[1], [])
        p.candidate[~p.lock] = [250, 220, 199]
        self.assertEqual(pair.clean(p, p.candidate, pairs)[1], [])
        p.candidate[~p.lock] = [207, 248, 216]
        self.assertEqual(pair.clean(p, p.candidate, pairs)[1], [])
        with self.assertRaises(InterruptedError):
            pair.clean(p, p.candidate, pairs, stop=lambda: True)


if __name__ == '__main__':
    unittest.main()
