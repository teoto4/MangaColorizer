"""Synthetic tests for the garment proposal API. No source artwork is needed."""

# ruff: noqa: E402
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'engine'))

import json
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from mip import press_garment as garment


def _sheet(count=2, *, flat=False, linked=True):
    """Two or more independent panels, with a matching costume in each."""
    panel_width, panel_height = 394, 510
    g = np.full((panel_height, panel_width * count), 255, np.uint8)
    context = np.repeat(g[..., None], 3, axis=2)
    owners, mat = np.zeros_like(g), np.zeros_like(g)
    faces, rows, figures, panels, bodies = [], [], [], [], []
    for i in range(count):
        x = i * panel_width
        pid, frame, body = f'a{i}', f'p{i}', f'b{i}'
        rect = [x + 25, 16, x + 365, 475]
        head = [x + 78, 20, x + 216, 160]
        faces.append(
            dict(
                id=pid,
                frame=frame,
                page='source',
                body=body,
                head=head,
                face=[x + 92, 40, x + 202, 150],
                face_score=0.86,
                head_score=0.90,
            )
        )
        panels.append(dict(id=frame, rect=[x, 0, x + panel_width, panel_height]))
        figures.append(dict(rect=rect, score=0.91))
        bodies.append(dict(id=body, rect=rect, score=0.94, faces=[pid]))
        rows.append(dict(index=i + 1, portrait=pid, frame=frame, figure=i, quality=0.89))
        owners[16:475, x + 25 : x + 365] = i + 1
        mat[125:180, x + 105 : x + 181] = 1

        def box(a, b, u, v, tone, rgb):
            area = np.s_[b : v + 1, x + a : x + u + 1]
            mat[area], g[area], context[area] = 10, tone, rgb
            cv2.rectangle(g, (x + a, b), (x + u, v), 10, 2)

        blue = (156, 171, 205)
        if flat:
            # There is no tone difference in the ink-free areas. A long
            # sleeve crosses a double transverse line. Folds start below.
            box(40, 180, 305, 470, 255, blue)
            box(107, 180, 174, 245, 255, (235, 161, 190))
            box(107, 245, 174, 330, 255, (210, 178, 205))
            box(174, 180, 190, 330, 255, (178, 180, 233))
            for u in (174, 190, 260):
                cv2.line(g, (x + u, 180), (x + u, 470), 8, 2)
            for v in (330, 344):
                cv2.line(g, (x + 107, v), (x + 305, v), 8, 2)
            context[345:470, x + 260 : x + 305] = (141, 180, 118)
            for u in (107, 129, 151, 275, 290):
                cv2.line(g, (x + u, 344), (x + u, 470), 8, 2)
        else:
            box(40, 180, 345, 323, 249, blue)
            box(40, 323, 345, 470, 152, (147, 177, 154))
            box(98, 180, 196, 224, 161, (174, 155, 218))
            box(133, 224, 161, 313, 245, (71, 171, 191))
    ids = [row['id'] for row in faces]
    memory = dict(identity='portrait-groups-1', groups=[ids] if linked else [])
    result = SimpleNamespace(
        g=g,
        mat=mat,
        prior=mat.copy(),
        owners=owners,
        context=context,
        claims=np.zeros_like(g),
        strength=np.full_like(g, 240),
        lock=g < 32,
        portraits=faces,
        layout=dict(panels=panels, bodies=bodies),
        reports=dict(
            source='source',
            trace=dict(memory=memory),
            owners=dict(rows=rows, figures=figures),
        ),
    )
    return result, context.copy(), np.zeros_like(g, bool)


def _costs(page):
    n = len(page.portraits)
    cost = np.full((n, n), 0.07, dtype='f')
    np.fill_diagonal(cost, 0.0)
    return dict(source='source', ids=[r['id'] for r in page.portraits], cost=cost)


def _roles(report):
    return [None] + [r['role'] for r in report['groups']]


class GarmentMaps(unittest.TestCase):
    def checked(self, p, d, guard):
        arrays = [x for x in (*vars(p).values(), d, guard) if isinstance(x, np.ndarray)]
        for a in arrays:
            a.flags.writeable = False
        mask, instances, strict, report = garment.maps(p, d, guard)
        for layer in (mask, instances, strict):
            self.assertEqual(layer.dtype, np.uint16)
            self.assertEqual(layer.shape, p.g.shape)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report['source'], p.reports['source'])
        self.assertEqual(report['shape'], list(mask.shape))
        self.assertEqual(report['version'], garment.VERSION)
        table = np.array([0] + [r['group'] for r in report['instances']])
        np.testing.assert_array_equal(mask, table[instances])
        self.assertFalse(np.any((strict != 0) & (strict != mask)))
        valid = (~p.lock) & (p.g > 65) & (p.claims == 0) & (p.owners != 0)
        if guard is not None:
            valid &= ~guard
        valid &= (
            ((p.mat == 10) | (p.prior == 10)) & np.isin(p.mat, [0, 10]) & np.isin(p.prior, [0, 10])
        )
        valid &= (p.strength >= 153) if p.strength is not None else False
        self.assertFalse(np.any(strict[~valid]))
        for i, group in enumerate(report['groups'], 1):
            self.assertEqual(group['id'], i)
            self.assertIn(group['role'], garment.ROLES)
            self.assertEqual(group['pixels'], np.count_nonzero(mask == i))
            self.assertEqual(group['safe_pixels'], np.count_nonzero(strict == i))
            self.assertEqual(len(set(group['owners'])), len(group['owners']))
        for i, part in enumerate(report['instances'], 1):
            at = instances == i
            self.assertEqual(part['id'], i)
            self.assertEqual(part['pixels'], np.count_nonzero(at))
            self.assertEqual(part['safe_pixels'], np.count_nonzero(at & (strict != 0)))
            self.assertFalse(np.any(at & (p.owners != 0) & (p.owners != part['owner'])))
            self.assertEqual(part['role'], report['groups'][part['group'] - 1]['role'])
        return mask, instances, strict, report

    def test_toned_layers_and_repetition(self):
        p, d, guard = _sheet()
        mask, instances, _, report = self.checked(p, d, guard)
        second = self.checked(p, d, guard)
        np.testing.assert_array_equal(mask, second[0])
        self.assertEqual(report, second[3])
        self.assertEqual(report['status'], 'hypothesis')
        expected = [
            (67, 270, 'outer'),
            (145, 207, 'contrast'),
            (145, 264, 'accent'),
            (145, 382, 'lower'),
        ]
        for x, y, role in expected:
            self.assertEqual(_roles(report)[mask[y, x]], role)
            self.assertEqual(mask[y, x], mask[y, x + 394])
            self.assertNotEqual(instances[y, x], instances[y, x + 394])
        self.assertEqual(mask[323, 148], 0)
        self.assertEqual(mask[114, 94], 0)
        self.assertEqual(mask[220, 389], 0)

    def test_double_arc_and_long_sleeve(self):
        mask, parts, _, report = self.checked(*_sheet(flat=True))
        expected = [
            (67, 255, 'outer'),
            (145, 207, 'inner'),
            (145, 274, 'facing'),
            (182, 274, 'placket'),
            (225, 337, 'band'),
            (145, 367, 'gap'),
            (225, 390, 'sleeve'),
            (281, 390, 'lower'),
        ]
        for x, y, role in expected:
            self.assertEqual(_roles(report)[mask[y, x]], role)
            self.assertEqual(mask[y, x], mask[y, x + 394])
            self.assertNotEqual(parts[y, x], parts[y, x + 394])
        for pose in report['poses']:
            self.assertTrue(pose['cut']['votes'])
            self.assertTrue(pose['neck']['votes'])
            self.assertTrue(pose['sleeve']['votes'])
            self.assertGreater(len(pose['sleeve']['inside']), 3)
            self.assertGreater(len(pose['sleeve']['outside']), 3)
        self.assertTrue(all(c.get('rim') for c in report['cells'] if c.get('role') == 'facing'))

    def test_no_sleeve_if_second_view_has_no_material_step(self):
        p, d, guard = _sheet(flat=True)
        p.context[345:470, 394 + 260 : 394 + 305] = (156, 171, 205)
        _, _, _, report = self.checked(p, d, guard)
        self.assertIn('inner', _roles(report))
        self.assertIn('facing', _roles(report))
        self.assertNotIn('sleeve', _roles(report))

    def test_belt_and_inner_need_another_pose_of_the_same_actor(self):
        for count in (1, 2):
            _, _, _, report = self.checked(*_sheet(count=count, flat=True, linked=False))
            self.assertFalse(
                set(_roles(report)) & {'inner', 'sleeve', 'band', 'facing', 'placket', 'gap'}
            )

    def test_shading_inside_same_surface(self):
        p, d, guard = _sheet(count=1)
        cv2.rectangle(p.g, (220, 207), (302, 290), 11, 2)
        p.g[209:289, 222:301] = np.linspace(181, 232, 79, dtype='u1')
        mask, _, _, report = self.checked(p, d, guard)
        self.assertEqual(_roles(report)[mask[245, 239]], 'outer')
        self.assertEqual(mask[245, 239], mask[245, 64])
        self.assertNotEqual(mask[245, 239], mask[203, 140])

    def test_shifted_draft_does_not_move_ink_boundaries(self):
        p, d, guard = _sheet(flat=True)
        shifted = cv2.warpAffine(
            d, np.float32([[1, 0, 5], [0, 1, -3]]), p.g.shape[::-1], borderMode=cv2.BORDER_REPLICATE
        )
        mask = self.checked(p, d, guard)[0]
        moved = self.checked(p, shifted, guard)[0]
        np.testing.assert_array_equal(mask, moved)
        self.assertFalse(np.any(moved[p.g == 8]))

    def test_short_break_closes_but_wide_opening_stays_open(self):
        ink = np.zeros((90, 160), 'u1')
        cv2.rectangle(ink, (6, 6), (153, 83), 1, 2)
        cv2.line(ink, (80, 6), (80, 83), 1, 2)
        for gap, connected in ((0, False), (3, False), (30, True)):
            copy = ink.copy()
            copy[32 : 32 + gap, 78:83] = 0
            geo, *_ = garment._cores(copy, 1.0)
            self.assertEqual(geo.labels[40, 35] == geo.labels[40, 116], connected)
            self.assertFalse(np.any(geo.full[copy != 0]))

    def test_filter_vetoes_and_absent_strength(self):
        p, d, guard = _sheet()
        p.lock[257, 65] = True
        guard[257, 66] = True
        p.claims[257, 67] = 12
        p.mat[257, 68] = 1
        p.prior[257, 69] = 3
        p.owners[257, 70] = 0
        p.strength[257, 71] = 152
        p.strength[257, 72] = 153
        p.owners[257, 73] = 2
        mask, _, strict, _ = self.checked(p, d, guard)
        self.assertTrue(np.all(mask[257, 65:73]))
        self.assertFalse(np.any(strict[257, 65:72]))
        self.assertTrue(strict[257, 72])
        self.assertEqual(mask[257, 73], 0)
        p.strength = None
        self.assertFalse(np.any(self.checked(p, d, None)[2]))

    def test_blank_or_missing_evidence(self):
        for kind in ('no_ownership', 'blank', 'black', 'tiny_face', 'no_material'):
            p, d, guard = _sheet(count=1)
            if kind == 'no_ownership':
                p.owners[:] = 0
                p.portraits = []
            elif kind in ('blank', 'black'):
                p.g[:] = 255 if kind == 'blank' else 0
                p.mat[:] = p.prior[:] = 10
                p.owners[:] = 1
            elif kind == 'tiny_face':
                p.portraits[0]['face'] = [135, 125, 149, 139]
            else:
                p.mat[:] = p.prior[:] = 0
            mask, _, _, report = self.checked(p, d, guard)
            self.assertFalse(np.any(mask), kind)
            self.assertEqual(report['status'], 'no_evidence')

    def test_bad_shape_dtype_or_stale_owner(self):
        p, d, guard = _sheet()
        for bad, bad_guard in (
            (d[..., 0], guard),
            (d.astype('f'), guard),
            (d, guard.astype('u1')),
            (d, guard[1:]),
        ):
            with self.assertRaises(ValueError):
                garment.maps(p, bad, bad_guard)
        p.owners[0, 0] = 255
        with self.assertRaises(ValueError):
            garment.maps(p, d, guard)
        p.owners[0, 0] = 0
        p.lock = None
        with self.assertRaises(ValueError):
            garment.maps(p, d, guard)

    def test_cancellation(self):
        for when in (1, 3, 10):
            times = iter(range(1, when + 1))
            p, d, guard = _sheet(flat=True)
            with self.assertRaises(InterruptedError):
                garment.maps(p, d, guard, stop=lambda: next(times) >= when)


class IdentityEvidence(unittest.TestCase):
    def test_similar_costumes_do_not_create_identity(self):
        for kind in (
            'none',
            'same_frame',
            'same_body',
            'overlap',
            'ambiguous',
            'duplicate',
            'legacy',
        ):
            with self.subTest(kind=kind):
                p, d, guard = _sheet(linked=kind != 'none')
                a, b = p.portraits
                memory = p.reports['trace']['memory']
                if kind == 'same_frame':
                    b['frame'] = a['frame']
                elif kind == 'same_body':
                    b['body'] = a['body']
                    p.layout['bodies'][0]['rect'][2] = p.g.shape[1] - 25
                elif kind == 'overlap':
                    b['head'] = a['head']
                elif kind == 'ambiguous':
                    memory['groups'].append([b['id'], 'other'])
                elif kind == 'duplicate':
                    memory['groups'][0].append(b['id'])
                elif kind == 'legacy':
                    memory['identity'] = 'unknown'
                mask, _, _, report = garment.maps(p, d, guard)
                self.assertTrue(mask[253, 251] and mask[253, 251 + 394])
                self.assertNotEqual(mask[253, 251], mask[253, 251 + 394])
                self.assertTrue(all(len(g['owners']) == 1 for g in report['groups']))

    def test_conflict_cannot_be_bridged_by_a_third_view(self):
        p, d, guard = _sheet(count=3)
        p.portraits[2]['frame'] = p.portraits[0]['frame']
        _, _, _, report = garment.maps(p, d, guard)
        self.assertTrue(report['groups'])
        self.assertTrue(all(len(g['owners']) == 1 for g in report['groups']))

    def test_tonal_outlier_does_not_merge_through_intermediate(self):
        p, d, guard = _sheet(count=3)
        for i, tone in enumerate((242, 217, 192)):
            roi = p.g[181:323, 394 * i + 41 : 394 * i + 345]
            roi[roi == 249] = tone
        mask, _, _, _ = garment.maps(p, d, guard)
        first, middle, last = mask[253, 251::394]
        self.assertTrue(first and middle and last)
        self.assertEqual(first, middle)
        self.assertNotEqual(first, last)

    def test_missing_direct_evidence_always_blocks(self):
        p, d, guard = _sheet()
        mask, _, _, report = garment.maps(p, d, guard)
        group = int(mask[260, 64])
        self.assertIn('missing_portrait_cost', garment.pair_vetoes(p, report, group, 1, 2))
        costs = _costs(p)
        self.assertEqual([], garment.pair_vetoes(p, report, group, 1, 2, portraits=costs))
        for reasons in (
            garment.pair_vetoes(p, report, group, 1, 1, portraits=costs),
            garment.pair_vetoes(p, report, group, 1, 3, portraits=costs),
            garment.pair_vetoes(p, report, 0, 1, 2, portraits=costs),
            garment.pair_vetoes(p, dict(report, source='other'), group, 1, 2, portraits=costs),
        ):
            self.assertTrue(reasons)

    def test_misordered_stale_missing_or_corrupt_costs(self):
        p, d, guard = _sheet()
        mask, _, _, report = garment.maps(p, d, guard)
        costs = _costs(p)
        group = int(mask[260, 64])
        for bad in (
            dict(costs, source='other'),
            dict(costs, ids=costs['ids'][::-1]),
            dict(costs, cost=[[0.0]]),
            dict(costs, cost=[[0.0, 0.08], [0.12, 0.0]]),
            dict(costs, cost=[[0.0, np.nan], [np.nan, 0.0]]),
            dict(costs, cost=None),
            dict(costs, cost=[[0.0, 0.15], [0.15, 0.0]]),
        ):
            self.assertTrue(garment.pair_vetoes(p, report, group, 1, 2, portraits=bad))

    def test_face_cost_competitor_vetoes_match(self):
        p, d, guard = _sheet(count=3)
        p.reports['trace']['memory']['groups'] = [['a0', 'a1'], ['a2']]
        mask, _, _, report = garment.maps(p, d, guard)
        costs = _costs(p)
        group = int(mask[260, 64])
        vetoes = garment.pair_vetoes(p, report, group, 1, 2, portraits=costs)
        self.assertIn('competing_portrait', vetoes)
        costs['cost'][:2, 2] = costs['cost'][2, :2] = 0.17
        self.assertEqual([], garment.pair_vetoes(p, report, group, 1, 2, portraits=costs))

    def test_mismatched_metadata_or_weak_profile(self):
        for cause in (
            'stale',
            'overlay',
            'low_score',
            'different_frame',
            'figure',
            'unknown',
            'body',
            'insufficient',
            'duplicate_chain',
            'small_face',
        ):
            with self.subTest(cause=cause):
                p, d, guard = _sheet()
                if cause == 'insufficient':
                    guard[:, :394] = True
                mask, _, _, report = garment.maps(p, d, guard)
                group = int(mask[260, 64])
                profile = p.reports['owners']['rows'][0]
                if cause == 'stale':
                    profile['portrait'] = 'stale'
                elif cause == 'overlay':
                    p.portraits[0]['overlay'] = True
                elif cause == 'low_score':
                    p.portraits[0]['head_score'] = 0.49
                elif cause == 'different_frame':
                    profile['frame'] = 'other'
                elif cause == 'figure':
                    profile['figure'] = 1
                elif cause == 'unknown':
                    p.layout['panels'] = []
                elif cause == 'body':
                    p.layout['bodies'][0]['faces'].append('a1')
                elif cause == 'duplicate_chain':
                    p.reports['trace']['memory']['groups'].append(['a1', 'other'])
                elif cause == 'small_face':
                    p.portraits[0]['head'] = [85, 11, 124, 87]
                self.assertTrue(garment.pair_vetoes(p, report, group, 1, 2, portraits=_costs(p)))

    def test_uncertain_parts_are_not_donors(self):
        p, d, guard = _sheet(flat=True)
        _, _, _, report = garment.maps(p, d, guard)
        blocked = set()
        for row in report['groups']:
            reasons = garment.pair_vetoes(p, report, row['id'], 1, 2, portraits=_costs(p))
            if 'unresolved_detail' in reasons:
                blocked.add(row['role'])
        self.assertEqual(blocked, {'facing', 'gap', 'band', 'placket'})


if __name__ == '__main__':
    unittest.main()
