"""Geometry, scope, colour and cancellation of the opt-in textile checks."""

# ruff: noqa: E402
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'engine'), str(ROOT / 'tools')]

from mip import moss_light as ml, palette_memory as memory, press_costume, press_material
from mip import press_thread as thread, press_trim as trim
from mip.press_chroma import lab
from test_press_garment import _sheet, _costs


def make_ref(source, name, **options):
    row = dict(
        id=name,
        source=source,
        role='contrast',
        frame=name + '-frame',
        top=250,
        paper=160,
        depth=0.34,
        light='daylight',
        ab=[2.0, -21.0],
        white=[3.0, -2.0],
    )
    row.update(options)
    return row


def observations():
    rows = [
        make_ref('a', 'a1'),
        make_ref('a', 'a2'),
        make_ref('b', 'b1'),
        make_ref('c', 'c1', ab=[9.0, -16.0]),
        make_ref('c', 'c2', ab=[7.0, -18.0]),
    ]
    ticks = [1, 1, 2, 3, 3]
    records = [
        dict(id=r['id'], page=r['source'], offset=t, frame=r['frame']) for r, t in zip(rows, ticks)
    ]
    ix = {q['id']: i for i, q in enumerate(rows)}
    cost = np.full((len(ix), len(ix)), 0.06)
    np.fill_diagonal(cost, 0)
    return rows[3:], (rows[:3], ix, records, cost)


def ask(group, proof):
    return thread.aim(group[0], group, set(proof[1]), proof)


class History(unittest.TestCase):
    def test_only_direct_earlier_colours_vote(self):
        group, proof = observations()
        answer = ask(group, proof)
        self.assertEqual(answer['donors'], ['a1', 'a2', 'b1'])
        self.assertTrue(np.allclose(answer['goal'], [2, -21]))
        # Keep a geometric witness on the second sheet, but withhold its hue.
        proof[-1][3, 2] = proof[-1][2, 3] = 0.16
        proof[0][2]['ab'] = [6.0, -19.0]
        answer = ask(group, proof)
        self.assertEqual(answer['donors'], ['a1', 'a2'])
        self.assertEqual(answer['checked'], ['a', 'b'])
        self.assertEqual(answer['sources'], ['a'])
        self.assertTrue(np.allclose(answer['goal'], [2, -21]))

    def test_at_least_two_distinct_sheets_and_two_votes(self):
        group, proof = observations()
        self.assertIsNone(ask(group, (proof[0][:2], *proof[1:])))
        proof[-1][3, :2] = proof[-1][:2, 3] = 0.17
        self.assertIsNone(ask(group, proof))

    def test_rival_on_either_page_blocks_a_direct_match(self):
        _, proof = observations()
        ids = {'a1', 'c1', 'b1'}
        self.assertFalse(thread.direct('c1', 'a1', ids | {'c2'}, proof))
        self.assertFalse(thread.direct('c1', 'a1', ids | {'a2'}, proof))
        self.assertTrue(thread.direct('c1', 'a1', set(proof[1]), proof))

    def test_shared_frame_does_not_count_twice(self):
        group, proof = observations()
        proof[0][1].update(frame=proof[0][0]['frame'])
        proof[-1][3, 2] = proof[-1][2, 3] = 0.13
        self.assertIsNone(ask(group, proof))

    def test_publication_isolated_from_log_mutation(self):
        initial = memory.Memory(1, ((dict(id='x', frame='p', page='a', offset=1), (), {}),))
        raw = make_ref('a', 'x', frame='p')
        state = thread.publish(initial, 'a', [raw], 'rev')
        raw['ab'][0] = 90
        self.assertEqual(state.samples[0][0]['thread'][2]['ab'], (2.0, -21.0))

    def test_wrong_role_cast_or_ink(self):
        for changed in (
            dict(role='lower'),
            dict(white=[1.0, 1.0], light='night'),
            dict(paper=212),
            dict(depth=1.56),
            dict(top=213),
            dict(ab=[18.0, 11.0]),
        ):
            group, proof = observations()
            proof[0][-1].update(changed)
            self.assertIsNone(ask(group, proof), changed)

    def test_refused_page_cannot_supply_colour(self):
        row = dict(status='no-evidence', observed=[object()], thread=thread.VERSION)
        result = dict(status='unchanged', costume=dict(status='no-evidence', trim=row))
        self.assertEqual(len(thread.accepted(result)), 1)
        for status in ('ambiguous', 'seam', 'disagreement', 'declined', 'cancelled'):
            row['status'] = status
            self.assertFalse(thread.accepted(result))
        row['status'] = 'hypothesis'
        result['costume']['status'] = 'abstained'
        self.assertFalse(thread.accepted(result))
        result['costume']['status'] = 'hypothesis'
        result['status'] = 'fallback'
        self.assertFalse(thread.accepted(result))

    def test_neutral_shift_is_limited(self):
        group, proof = observations()
        group[0]['white'] = [15.0, 0.0]
        group[1]['white'] = [14.0, 2.0]
        result = ask(group, proof)
        self.assertLessEqual(np.linalg.norm(result['cast']), 8.001)
        self.assertGreater(result['goal'][0], 2.0)

    def test_retention_and_history_identity_are_bound_to_source(self):
        group, proof = observations()
        rows, _, index, matrix = proof
        vec = np.ones(3, 'f')
        initial = memory.Memory(3, tuple((p, vec, {}) for p in index))
        retained = initial
        for source, tick in (('a', 1), ('b', 2)):
            retained = thread.publish(replace(retained, offset=tick), source, rows, 'R')
        self.assertFalse(any('thread' in q[0] for q in initial.samples))
        retained = memory._publish(retained, retained.samples)
        self.assertEqual(retained.offset, 3)
        self.assertEqual(sum('thread' in r for r, _, _ in retained.samples), 3)
        page = SimpleNamespace(
            portraits=index[3:], reports=dict(source='c', model=dict(revision='R'))
        )
        direct = dict(source='c', ids=['c1', 'c2'], cost=matrix[3:, 3:])
        with (
            patch.object(thread.actor_memory, 'cost', return_value=matrix),
            patch.object(thread.portrait_context, 'affinity', return_value=None),
        ):
            self.assertIsNotNone(thread.history(page, retained, direct))
            self.assertIsNone(thread.history(page, None, direct))
            self.assertIsNone(thread.history(page, retained, dict(direct, source='b')))
            self.assertIsNone(thread.history(page, retained, dict(direct, ids=['c2', 'c1'])))
            self.assertIsNone(thread.history(page, retained, dict(direct, cost=np.ones((2, 2)))))
            self.assertIsNone(thread.history(page, replace(retained, offset=10), direct))
            page.reports['model']['revision'] = 'another'
            self.assertIsNone(thread.history(page, retained, direct))

    def test_incomplete_or_repeated_frame_is_not_imported(self):
        state = memory.Memory(1, ((dict(id='x', frame='panel', page='a', offset=1), (), {}),))
        for r in (make_ref('b', 'x', frame='panel'), make_ref('a', 'x'), make_ref('a', 'y')):
            new = thread.publish(state, 'a', [r], 'rev')
            self.assertNotIn('thread', new.samples[0][0])
        self.assertIs(thread.publish(state, 'a', [], 'rev'), state)
        self.assertIsNone(thread.publish(None, 'a', [], 'rev'))


class Cloth(unittest.TestCase):
    def make(self):
        p, _, held = _sheet(2)
        p.g.fill(255)
        p.mat.fill(10)
        p.prior.fill(10)
        p.lock.fill(False)
        p.context[:] = (116, 121, 186)
        p.precise = p.context.copy()
        p.unaltered = np.full_like(p.context, (118, 128, 166))
        p.reports['trace']['portrait_cost'] = _costs(p)
        p.reports['light'] = dict(
            rows=[dict(panel=q['frame'], light='daylight') for q in p.portraits]
        )
        blocks = np.zeros_like(p.g, dtype='u2')
        for k in (0, 1):
            x = k * 394
            p.g[189:267, x + 116 : x + 128] = 160
            p.g[189:267, x + 136 : x + 148] = 160
            p.g[189:267, x + 128 : x + 130] = 8
            p.g[189:267, x + 134 : x + 136] = 8
            blocks[189:267, x + 116 : x + 128] = k + 1
        g = np.uint16(blocks > 0)
        items = [
            dict(
                id=i,
                group=1,
                owner=i,
                role='contrast',
                depth=0.2,
                pixels=936,
                safe_pixels=936,
                tone=160.0,
            )
            for i in (1, 2)
        ]
        summary = dict(
            poses=[dict(owner=i, scale=108, reference=dict(tone=255)) for i in (1, 2)],
            instances=items,
            groups=[dict(id=1, instances=[1, 2])],
        )
        p.unaltered[p.g == 255] = (220, 217, 225)
        p.lock = p.g < 32
        held |= p.lock
        data = (g, blocks, g.copy(), summary)
        pigment = np.median(lab(p.unaltered[blocks == 1])[:, 1:], axis=0)
        samples = {i: dict(centers=np.stack([pigment] * 4), tone=160.0) for i in (1, 2)}
        return p, held, data, samples

    def test_ink_stripe_required(self):
        p, held, parts, samples = self.make()
        for turn in (0, 1, 2, 3):

            def spin(im):
                return np.ascontiguousarray(np.rot90(im[156:285, 88:169], turn))

            for ink in (True, False):
                gray = spin(p.g)
                if not ink:
                    gray[gray == 8] = 255
                _, pairs, n = trim.fragments(
                    gray == 160,
                    spin(parts[1] == 1),
                    gray,
                    spin(p.context),
                    spin(p.unaltered),
                    samples[1]['centers'][2],
                    140,
                    108,
                    lambda: False,
                )
                self.assertEqual(n, int(ink))
                self.assertEqual(int(pairs.sum()), 2 * 936 if ink else 0)

    def test_an_unrelated_object_is_not_paired(self):
        p, held, parts, samples = self.make()
        p.context[:, 136:148] = (220, 130, 102)
        good = (p.g == 160) & (p.owners == 1)
        _, pair, n = trim.fragments(
            good,
            parts[1] == 1,
            p.g,
            p.context,
            p.unaltered,
            samples[1]['centers'][2],
            140,
            108,
            lambda: False,
        )
        self.assertFalse(pair.any())
        self.assertEqual(n, 0)

    def test_earlier_proof_and_reservations_cannot_be_modified(self):
        p, held, parts, samples = self.make()
        # The previous region search leaked to a pure-white strip.
        parts[1][189:267, 131:134] = 1
        parts[2][189:267, 131:134] = 1
        held[200:206] = True
        p.owners[220:226, 116:145] = 2
        im = p.unaltered.copy()
        im[:, 136:148] = (157, 145, 162)
        ref = im.copy()
        out = im.copy()
        row = thread.observe(p, held, parts, samples, lambda: False)[0]
        note = trim._trim(p, held, parts, im, out, row, dict(goal=[-5, -20]), 108, lambda: False)
        self.assertIsNotNone(note)
        self.assertTrue(np.array_equal(ref, im))
        self.assertTrue(np.array_equal(ml.luma(ref), ml.luma(out)))
        self.assertTrue(np.any(out != ref))
        changed = np.any(out != ref, axis=2)
        self.assertFalse(np.any(changed & (held | (p.owners != 1) | (p.g != 160))))

    def test_strong_badge_survives_the_complete_costume_pass(self):
        p, draft, held = _sheet()
        for x in (0, 394):
            p.g[180:316, x + 90 : x + 205] = 249
            p.context[180:316, x + 90 : x + 205] = draft[180:316, x + 90 : x + 205] = (
                156,
                171,
                205,
            )
            for offset in (110, 131):
                strip = np.s_[185:255, x + offset : x + offset + 15]
                p.g[strip] = 161
                p.context[strip] = draft[strip] = (174, 155, 218)
                cv2.rectangle(p.g, (x + offset, 185), (x + offset + 14, 254), 10, 1)
        p.precise = p.context.copy()
        p.unaltered = np.full_like(p.precise, 153)
        p.unaltered[p.g == 161] = (152, 149, 185)
        p.reports['trace']['portrait_cost'] = _costs(p)
        p.reports['light'] = dict(
            rows=[dict(panel=q['frame'], light='daylight') for q in p.portraits]
        )
        badge = np.s_[214:231, 132:145]
        for layer in (p.precise, p.unaltered, draft, p.context):
            layer[badge] = (239, 136, 35)
        original = p.unaltered.copy()
        result, record = press_costume.apply(p, original, held, original, draft)
        self.assertGreater(record['trim']['changed'], 0)
        self.assertTrue(np.array_equal(original[badge], result[badge]))
        self.assertTrue(np.array_equal(ml.luma(original), ml.luma(result)))

        # A local material correction in the previous proof is also a veto.
        p.unaltered[badge] = (152, 149, 185)
        result, record = press_costume.apply(p, original, held, original, draft)
        self.assertGreater(record['trim']['changed'], 0)
        self.assertTrue(np.array_equal(original[badge], result[badge]))

    def test_unreliable_skin_cannot_vote_for_white(self):
        p, held, parts, samples = self.make()
        p.mat[p.g == 255] = 1
        self.assertFalse(thread.observe(p, held, parts, samples, lambda: False))
        p.mat[p.g == 255] = 10
        p.strength[p.g == 255] = 21
        self.assertFalse(thread.observe(p, held, parts, samples, lambda: False))

    def test_conflicting_light_is_not_implicit_permission(self):
        p, held, parts, samples = self.make()
        p.reports['light']['rows'][0].update(light='unknown', parent='night', reason='conflict')
        p.reports['light']['rows'][1].update(light='unknown', parent='interior', reason='conflict')
        self.assertEqual(thread.observe(p, held, parts, samples, lambda: False), [])

    def test_print_tone_and_pigment_cannot_come_from_different_regions(self):
        p, held, parts, samples = self.make()
        samples[1]['tone'] = 95.0
        samples[2]['centers'][2] = [14.59, 15.41]
        self.assertEqual(thread.observe(p, held, parts, samples, lambda: False), [])

    def test_only_the_matched_plate_supplies_the_pigment(self):
        p, held, parts, samples = self.make()
        original = thread.observe(p, held, parts, samples, lambda: False)[0]
        p.g[189:220, 116:128] = 92
        p.unaltered[189:220, 116:128] = (123, 80, 60)
        current = thread.observe(p, held, parts, samples, lambda: False)[0]
        self.assertEqual(current['ab'], original['ab'])
        self.assertEqual(current['pixels'], original['pixels'] - 31 * 12)

    def test_omit_unqualified_or_night_observations(self):
        p, held, parts, samples = self.make()
        p.reports['light']['rows'][0]['light'] = 'night'
        p.portraits[1]['face_score'] = 0.47
        self.assertEqual(thread.observe(p, held, parts, samples, lambda: False), [])

    def test_coverage_needs_preliminary_support_and_protected_colour(self):
        p, held, parts, samples = self.make()
        result, record = trim.apply(
            p, p.unaltered, held, parts, samples, None, None, [], p.unaltered, lambda: False
        )
        self.assertIs(result, p.unaltered)
        self.assertEqual(record['changed'], 0)
        self.assertEqual(len(record['observed']), 2)

    def test_local_spread_and_faded_chroma_reject_the_proposal(self):
        p, held, parts, samples = self.make()

        def check(v):
            return trim._agreement(p, p.unaltered, v, held, parts, [dict(item=1)], lambda: False)

        self.assertTrue(check(p.unaltered))
        bad = p.unaltered.copy()
        bad[parts[1] == 1] = (168, 111, 90)
        self.assertFalse(check(bad))
        self.assertFalse(check(np.full_like(bad, 143)))

    def test_constant_luma_and_zero_weight(self):
        random = np.random.default_rng(20261227)
        x = random.integers(0, 256, (4096, 3), dtype='u1')
        for kind in ('rotate', 'extend', 'pair'):
            result = trim._paint(x, np.array([4.0, -13.0]), np.array([-1.0, -19.0]), kind)
            self.assertTrue(np.array_equal(ml.luma(x[None]), ml.luma(result[None])))
        gray = np.repeat(np.arange(256, dtype='u1')[:, None], 3, axis=1)
        result = trim._paint(gray, np.array([4.0, -12.0]), np.array([4.0, -12.0]), 'rotate')
        self.assertTrue(np.array_equal(gray, result))

    def test_cancel_during_search(self):
        p, held, parts, samples = self.make()
        with self.assertRaises(InterruptedError):
            trim.apply(
                p, p.unaltered, held, parts, samples, None, None, [], p.unaltered, lambda: True
            )

    def test_fingerprints_are_part_of_the_material_proof(self):
        self.assertIn(thread, press_material.Material.modules)
        self.assertIn(trim, press_material.Material.modules)
        self.assertEqual(press_costume.VERSION, 'costume-2')


if __name__ == '__main__':
    unittest.main()
