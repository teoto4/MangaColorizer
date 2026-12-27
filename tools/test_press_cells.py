"""Synthetic source-grid checks for both branches of press_cells.apply."""

from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
from mip import moss_light as ml, press_cells as cells, press_finish as pf

# A separate warm reference, a cold patch and two adjoining enclosed surfaces.
REFERENCE = np.s_[50:82, 98:130]
PATCH = np.s_[110:170, 45:107]
OPENING = np.s_[110:160, 150:182]
FABRIC = np.s_[110:160, 183:218]
WARM, COLD = [235, 206, 185], [193, 212, 225]
FAINT = [222, 209, 201]


def sheet(kind):
    g = np.full((300, 360), 250, np.uint8)
    base = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
    portraits = [dict(id='A', frame='a', face=[35, 10, 65, 43]),
                 dict(id='B', frame='a', face=[280, 10, 310, 43])]
    rows = [dict(index=i+1, portrait=f['id'], figure=i, quality=.86, frame='a')
            for i, f in enumerate(portraits)]
    figures = [dict(rect=r, score=.91) for r in ([8, 4, 272, 285], [25, 4, 348, 285])]
    reports = dict(owners=dict(rows=rows, figures=figures),
                   light=dict(rows=[dict(panel='a', light='daylight')]))
    p = pf.Page(g, base.copy(), base.copy(), base.copy(), g < 32,
                *(np.zeros_like(g) for _ in range(4)), portraits,
                dict(panels=[dict(id='a', rect=[0, 0, 360, 300])]), reports,
                strength=np.zeros_like(g))
    field = np.zeros(g.shape, np.float32)

    def tile(at, prior, material, image, precise, context, margin):
        y, x = at
        cv2.rectangle(g, (x.start-1, y.start-1), (x.stop, y.stop), 9, 1)
        g[at] = 212
        p.owners[at], p.strength[at] = 1, 202
        p.prior[at], p.mat[at], field[at] = prior, material, margin
        p.candidate[at], p.precise[at], p.context[at] = image, precise, context

    tile(REFERENCE, 1, 1, WARM, WARM, WARM, .4)
    if kind in ('cool', 'both'):
        tile(PATCH, 1, 1, COLD, WARM, WARM, .3)
    if kind in ('cloth', 'both'):
        tile(OPENING, 1, 10, FAINT, COLD, WARM, -.35)
        tile(FABRIC, 0, 10, FAINT, COLD, COLD, -.45)
    p.lock[:] = g < 32
    for image in (p.candidate, p.context, p.precise):
        image[p.lock] = 9
    return p, field, np.zeros_like(g, bool)


def bias(rgb):
    return rgb[..., 0].astype(np.int16) - rgb[..., 2]


def stroke(p, at, ink):
    p.g[at] = ink
    for image in (p.candidate, p.context, p.precise):
        image[at] = ink


def ring_and_pin(p, x, ink):
    # Leave all owner, colour votes and material labels identical across the outlines.
    edge, metal = np.zeros_like(p.g), np.zeros_like(p.g)
    for mask, thickness in ((edge, 1), (metal, -1)):
        cv2.circle(mask, (x, 125), 8, 1, thickness)
        cv2.rectangle(mask, (x-8, 143), (x+8, 148), 1, thickness)
    cv2.circle(edge, (x, 125), 4, 1, 1)
    stroke(p, edge != 0, ink)
    return metal != 0


def dots(p, at, step, ink):
    mask = np.zeros_like(p.g, bool)
    mask[at][3::step, 3::step] = True
    stroke(p, mask, ink)
    return mask


class Cells(unittest.TestCase):
    def checked(self, p, field, locked):
        old = p.candidate.copy()
        after, log = cells.apply(p, p.candidate, field, locked)
        diff = np.any(after != old, axis=2)
        np.testing.assert_array_equal(p.candidate, old)
        np.testing.assert_array_equal(ml.luma(after), ml.luma(old))
        self.assertFalse(diff[locked | p.lock | (p.claims != 0) | (p.g <= 32)].any())
        self.assertEqual(log['changed'], int(diff.sum()))
        self.assertEqual(log['changed'], sum(g['updated'] + g['garment'] for g in log['groups']))
        json.dumps(log, allow_nan=False)
        return after, diff, log

    def test_both_paths_change_only_intended_materials(self):
        p, field, locked = sheet('both')
        for a in (*vars(p).values(), field, locked):
            if isinstance(a, np.ndarray):
                a.setflags(write=False)
        after, diff, log = self.checked(p, field, locked)
        again, _, repeat = self.checked(p, field, locked)
        np.testing.assert_array_equal(again, after)
        self.assertEqual(repeat, log)
        self.assertEqual(log['status'], 'hypothesis')
        self.assertEqual({g['kind'] for g in log['groups']}, {'cool', 'cloth'})
        target = np.zeros_like(locked)
        for area, minimum in [(PATCH, 2500), (OPENING, 900), (FABRIC, 900)]:
            target[area] = True
            self.assertGreater(int(diff[area].sum()), minimum)
        self.assertFalse(diff[~target].any())
        self.assertGreater(np.median(bias(after[PATCH])), 24)
        self.assertGreater(np.median(bias(after[OPENING])), np.median(bias(p.candidate[OPENING])))
        self.assertLess(np.median(bias(after[FABRIC])), -4)

    def test_closed_metal_ring_and_pin_in_skin_are_not_colour_seeds(self):
        for kind, x, area in [('cool', 75, PATCH), ('cloth', 166, OPENING)]:
            for ink in (9, 68, 140):
                with self.subTest(kind=kind, ink=ink):
                    p, field, locked = sheet(kind)
                    metal = ring_and_pin(p, x, ink)
                    _, diff, _ = self.checked(p, field, locked)
                    self.assertGreater(int(diff[area].sum()), 700)
                    self.assertFalse(diff[metal].any())

    def test_halftone_dots_do_not_connect_to_a_separate_strip(self):
        for kind, area, x in [('cool', PATCH, 95), ('cloth', OPENING, 175),
                              ('cloth', FABRIC, 209)]:
            with self.subTest(kind=kind, x=x):
                p, field, locked = sheet(kind)
                raster = dots(p, area, 9, 48)
                y, span = area
                stroke(p, (y, x), 9)
                _, diff, _ = self.checked(p, field, locked)
                self.assertGreater(int(diff[y, span.start:x].sum()), 700)
                self.assertFalse(diff[y, x:span.stop].any())
                self.assertFalse(diff[raster].any())

    def test_faces_prior_edits_locks_claims_and_foreign_materials_are_reserved(self):
        p, field, locked = sheet('both')
        p.portraits[1]['face'] = [66, 122, 76, 134]
        for x in (50, 154, 188):
            locked[115:120, x:x+6] = True
            p.lock[126:130, x:x+6] = True
            p.claims[134:139, x:x+6] = 2
            p.mat[141:146, x:x+6] = 12
            p.prior[148:153, x:x+6] = 3
            p.g[155, x] = 32
        _, diff, _ = self.checked(p, field, locked)
        self.assertFalse(diff[122:134, 66:76].any())
        self.assertFalse(diff[(p.mat == 12) | (p.prior == 3)].any())
        for at in (PATCH, OPENING, FABRIC):
            self.assertGreater(int(diff[at].sum()), 700)

    def test_mixed_ownership_or_foreign_palette_even_with_same_history(self):
        for kind, area in [('cool', PATCH), ('cloth', OPENING), ('cloth', FABRIC)]:
            for control in ('mixed', 'foreign', 'unknown', 'old', 'weak', 'red', 'cool'):
                with self.subTest(kind=kind, area=area, control=control):
                    p, field, locked = sheet(kind)
                    p.reports['trace'] = dict(memory=dict(groups=[['A', 'B', 'previous']]))
                    if control == 'mixed':
                        p.owners[area][8:13, 9:17] = 2
                    elif control == 'foreign':
                        p.owners[REFERENCE] = 2
                    elif control == 'unknown':
                        p.owners[REFERENCE] = 0
                    elif control == 'old':
                        locked[REFERENCE] = True
                    elif control == 'weak':
                        p.strength[REFERENCE] = 0
                    else:
                        p.candidate[REFERENCE] = [255, 40, 35] if control == 'red' else COLD
                    self.assertFalse(self.checked(p, field, locked)[1].any())

    def test_stronger_second_owner_reference_cannot_bias_the_first(self):
        p, field, locked = sheet('both')
        baseline, valid, _ = self.checked(p, field, locked)
        at = np.s_[50:90, 150:190]
        p.g[at], p.mat[at], p.prior[at], field[at] = 212, 1, 1, .6
        p.owners[at], p.strength[at] = 2, 215
        p.reports['trace'] = dict(memory=dict(groups=[['A', 'B']]))
        for image in (p.candidate, p.context, p.precise):
            image[at] = [244, 190, 166]
        after, diff, _ = self.checked(p, field, locked)
        self.assertTrue(valid.any())
        np.testing.assert_array_equal(diff, valid)
        np.testing.assert_array_equal(after[valid], baseline[valid])

    def test_brightness_and_existing_colour_limits(self):
        p, field, locked = sheet('cool')
        for x, rgb in [(53, [53]*3), (64, [250]*3), (75, [177, 193, 241]), (86, WARM)]:
            p.candidate[117:122, x:x+4] = rgb
        _, diff, _ = self.checked(p, field, locked)
        self.assertGreater(int(diff[PATCH].sum()), 2500)
        for x in (53, 64, 75, 86):
            self.assertFalse(diff[117:122, x:x+4].any())

    def test_light_and_scene_are_local_to_the_enclosing_panel(self):
        for light in ('night', 'missing', 'inset', 'unknown', 'interior', 'daylight'):
            with self.subTest(light=light):
                p, field, locked = sheet('both')
                report = p.reports['light']
                if light == 'missing':
                    report['rows'].clear()
                elif light == 'inset':
                    # Matching colours and daylight, but the palette is in another panel.
                    p.layout['panels'].insert(0, dict(id='b', rect=[90, 45, 138, 88]))
                    report['rows'].append(dict(panel='b', light='daylight'))
                else:
                    report['rows'][0].update(light=light, parent='unknown')
                _, _, log = self.checked(p, field, locked)
                supported = light in ('unknown', 'interior', 'daylight')
                self.assertEqual(len(log['groups']), 2 if supported else 0)

    def test_contradictory_votes_or_an_absent_partner_abstain(self):
        for kind, at in [('cool', PATCH), ('cloth', OPENING), ('cloth', FABRIC)]:
            for vote in ('precise', 'context', 'material', 'field', 'colour'):
                with self.subTest(at=at, vote=vote):
                    p, field, locked = sheet(kind)
                    if vote == 'precise':
                        p.precise[at] = COLD if kind == 'cool' else WARM
                    elif vote == 'context':
                        p.context[at] = WARM if at == FABRIC else COLD
                    elif vote == 'material':
                        p.mat[at] = 3
                    elif vote == 'field':
                        field[at] = -.9 if kind == 'cool' else .5
                    else:
                        p.candidate[at] = [135, 205, 225] if kind == 'cool' else COLD
                    self.assertFalse(self.checked(p, field, locked)[1].any())

    def test_figure_requires_valid_identity_and_corroboration_if_partial(self):
        for issue in ('quality', 'outside', 'portrait', 'index', 'partial', 'matched'):
            with self.subTest(issue=issue):
                p, field, locked = sheet('cool')
                row = p.reports['owners']['rows'][0]
                box = p.reports['owners']['figures'][0]
                if issue == 'quality':
                    row['quality'] = .39
                elif issue == 'outside':
                    box['rect'] = [20, 10, 130, 86]
                elif issue in ('portrait', 'index'):
                    row[issue] = 'B' if issue == 'portrait' else 2
                else:
                    box['score'], row['quality'] = .56, .48
                    p.strength[p.owners == 1] = 120
                    if issue == 'matched':
                        p.layout['bodies'] = [dict(rect=box['rect'], score=.92)]
                _, _, log = self.checked(p, field, locked)
                self.assertEqual(len(log['groups']), 1 if issue == 'matched' else 0)

    def test_missing_invalid_or_cancelled_evidence(self):
        p, field, locked = sheet('both')
        for q, score in [(p, None), (replace(p, portraits=[]), field),
                         (replace(p, strength=None), field), (replace(p, layout={}), field)]:
            after, diff, log = self.checked(q, score, locked)
            self.assertFalse(np.shares_memory(after, p.candidate))
            self.assertFalse(diff.any())
            self.assertEqual(log['status'], 'unavailable')
        image = p.candidate
        damaged = field.copy()
        damaged[0, 0] = np.nan
        for rgb, score, mask in [(image, field[:-1], locked), (image, damaged, locked),
                                 (image, field, locked[:-1]), (image, field, np.uint8(locked)),
                                 (image[:-1], field, locked), (image.astype('f'), field, locked)]:
            with self.assertRaises(ValueError):
                cells.apply(p, rgb, score, mask)
        before = image.copy()
        for when in (1, 4):
            polls = iter(range(1, when + 1))
            with self.assertRaises(InterruptedError):
                cells.apply(p, image, field, locked, stop=lambda: next(polls) >= when)
            np.testing.assert_array_equal(image, before)


if __name__ == '__main__':
    cv2.setNumThreads(1)
    unittest.main()
