"""Synthetic, CPU-only checks for the optional skin-shadow pass."""

from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))

from mip import press_finish as pf, press_shadow as shadow


BODY = np.s_[16:112, 16:176]
PATCH = np.s_[52:76, 84:108]
CONTROL = np.s_[28:44, 32:64]
COOL, PRECISE, CONTEXT = (183, 196, 222), (232, 202, 182), (225, 202, 183)


def scene(body=BODY, night=False, gray=206, margin=.42, colors=(COOL, PRECISE, CONTEXT)):
    g = np.full((128, 192), 246, np.uint8)
    labels, strength = np.zeros_like(g), np.zeros_like(g)
    field = np.full(g.shape, -.5, np.float32)
    g[body], labels[body], strength[body], field[body] = gray, 1, 203, margin
    rgb, precise, context = (np.full((*g.shape, 3), 246, np.uint8) for _ in range(3))
    rgb[body], precise[body], context[body] = colors
    light = dict(panel='A', light='night' if night else 'daylight')
    p = pf.Page(
        g=g, context=context, candidate=rgb.copy(), precise=precise, lock=np.zeros(g.shape, bool),
        prior=labels.copy(), mat=labels.copy(), owners=labels, claims=np.zeros_like(g),
        portraits=[dict(id='P1', frame='A', head=[22, 16, 54, 46], face=[26, 19, 50, 42])],
        layout=dict(panels=[dict(id='A', rect=[0, 0, 192, 128])], texts=[], bodies=[]),
        reports=dict(light=dict(status='hypothesis', rows=[light])),
        strength=strength, unaltered=rgb.copy(),
    )
    return SimpleNamespace(p=p, image=rgb, margin=field, locked=np.zeros(g.shape, bool))


def actor(p, zone, frame='A', x=84, y=52):
    p.portraits.append(dict(id='P2', frame=frame, head=[x, y, x + 24, y + 24],
                            face=[x + 3, y + 3, x + 21, y + 21]))
    p.owners[zone] = 2


def panel(p, rect, adjacent=False):
    if adjacent:
        p.layout['panels'][0]['rect'][2] = rect[0]
    p.layout['panels'].append(dict(id='B', rect=rect))
    p.reports['light']['rows'].append(dict(panel='B', light='daylight'))


def ink(c, zone):
    c.p.g[zone] = c.image[zone] = c.p.context[zone] = c.p.precise[zone] = 22
    c.p.lock[zone] = True


def luma(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def bias(rgb):
    return rgb[..., 0].astype(np.int16) - rgb[..., 2]


class Shadow(unittest.TestCase):
    def apply(self, c):
        p = c.p
        arrays = (c.image, c.margin, c.locked, p.g, p.context, p.precise, p.candidate,
                  p.unaltered, p.prior, p.mat, p.owners, p.strength, p.claims, p.lock)
        for array in arrays:
            if array is not None:
                array.flags.writeable = False
        metadata = json.dumps([p.portraits, p.layout, p.reports, p.captions], sort_keys=True)
        out, report = shadow.tone(p, c.image, c.margin, c.locked)
        self.assertEqual(metadata, json.dumps([p.portraits, p.layout, p.reports, p.captions], sort_keys=True))
        self.assertEqual((out.shape, out.dtype), (c.image.shape, c.image.dtype))
        self.assertFalse(np.shares_memory(c.image, out))
        self.assertTrue(np.array_equal(luma(out), luma(c.image)))
        changed = np.any(out != c.image, axis=2)
        self.assertEqual(report['changed'], int(changed.sum()))
        json.dumps(report, allow_nan=False)
        return out, changed

    def protected(self, c, zone):
        out, changed = self.apply(c)
        self.assertTrue(changed[CONTROL].any(), 'unrelated skin lost its positive control')
        self.assertFalse(changed[zone].any(), f'{int(changed[zone].sum())} protected RGB changes')
        return out

    def test_broad_shadows_are_warmer_and_repeatable(self):
        for kind in ('daylight', 'night', 'unassigned', 'supported_gap'):
            with self.subTest(kind=kind):
                c = scene(night=kind == 'night')
                if kind == 'unassigned':
                    c.p.owners.fill(0)
                    c.p.strength.fill(0)
                    c.p.portraits.clear()
                if kind == 'supported_gap':
                    c.p.prior[PATCH] = 0
                out, changed = self.apply(c)
                self.assertGreater(np.median(bias(out[CONTROL]) - bias(c.image[CONTROL])), 0)
                self.assertTrue(changed[PATCH].any())
                self.assertEqual(int(changed.sum()), int(changed[BODY].sum()))
                self.assertTrue(np.array_equal(self.apply(c)[0], out))

    def test_independent_supported_people_and_panels_both_work(self):
        for split in (False, True):
            with self.subTest(panel=split):
                c = scene()
                actor(c.p, np.s_[16:112, 96:176], 'B' if split else 'A', x=120, y=16)
                if split:
                    panel(c.p, [96, 0, 192, 128], adjacent=True)
                    zone = np.s_[16:112, 95:97]
                else:
                    zone = np.s_[16:112, 92:100]
                    ink(c, zone)
                out = self.protected(c, zone)
                self.assertTrue(np.any(out[28:44, 128:160] != c.image[28:44, 128:160]))

    def test_no_evidence_leaves_current_layer_intact(self):
        for case in ('no_label', 'small', 'dim', 'weak', 'one_source', 'warm', 'slightly_warm',
                     'neutral', 'weak_sources', 'no_field', 'no_light', 'duplicate_light'):
            with self.subTest(case=case):
                c = scene(body=np.s_[16:64, 32:80] if case == 'small' else BODY)
                p = c.p
                if case == 'no_label':
                    p.mat.fill(0)
                elif case == 'dim':
                    p.g[BODY] = 183
                elif case == 'weak':
                    c.margin[BODY] = .10
                elif case == 'one_source':
                    p.context[BODY] = 204
                elif case == 'warm':
                    c.image[BODY] = (207, 195, 191)
                elif case == 'slightly_warm':
                    c.image[BODY] = (200, 197, 195)
                elif case == 'neutral':
                    c.image[BODY] = 195
                elif case == 'weak_sources':
                    p.precise[BODY], p.context[BODY] = (218, 204, 192), (213, 204, 196)
                elif case == 'no_field':
                    c.margin = None
                elif case == 'no_light':
                    p.reports['light'] = dict(status='unavailable')
                elif case == 'duplicate_light':
                    p.reports['light']['rows'].append(dict(panel='A', light='night'))
                self.assertFalse(self.apply(c)[1].any())

    def test_sealed_edits_keep_current_rgb_even_when_earlier_layer_differs(self):
        for layer in ('open', 'locked', 'page_lock', 'abstain'):
            with self.subTest(layer=layer):
                c = scene()
                c.image[PATCH] = (168, 202, 229)
                self.assertTrue(np.array_equal(luma(c.image), luma(c.p.candidate)))
                if layer == 'open':
                    self.assertTrue(self.apply(c)[1][PATCH].any())
                elif layer == 'abstain':
                    c.margin.fill(-.24)
                    self.assertFalse(self.apply(c)[1].any())
                else:
                    (c.locked if layer == 'locked' else c.p.lock)[PATCH] = True
                    self.protected(c, PATCH)

    def test_claims_hair_fabric_text_ink_and_highlights(self):
        for case in ('claim', 'ink', 'hair', 'prior_hair', 'fabric', 'caption', 'text', 'paper',
                     'white', 'highlight', 'other', 'owner', 'fabric_mat', 'fabric_prior',
                     'thin_fabric', 'thin_unknown', 'negative', 'missing_context'):
            with self.subTest(case=case):
                c, zone = scene(), PATCH
                p = c.p
                if case == 'claim':
                    p.claims[zone] = 1
                elif case == 'ink':
                    ink(c, zone)
                elif case == 'hair':
                    p.mat[zone] = 3
                elif case == 'prior_hair':
                    p.prior[zone] = 3
                elif case == 'fabric':
                    p.mat[zone] = p.prior[zone] = 10
                elif case == 'caption':
                    c.p = replace(p, captions=((84, 52, 108, 76),))
                elif case == 'text':
                    p.layout['texts'].append(dict(rect=[84, 52, 108, 76]))
                elif case == 'paper':
                    zone = np.s_[:, 152:]
                    p.layout['panels'][0]['rect'][2] = 152
                elif case in ('white', 'highlight'):
                    c.image[zone] = p.g[zone] = 255 if case == 'white' else 246
                elif case == 'other':
                    p.mat[zone] = p.prior[zone] = 11
                elif case == 'owner':
                    actor(p, zone)
                elif case == 'fabric_mat':
                    p.mat[zone], c.margin[zone] = 10, -.8
                elif case == 'fabric_prior':
                    p.prior[zone], c.margin[zone] = 10, .75
                elif case in ('thin_fabric', 'thin_unknown'):
                    zone = np.s_[32:96, 84:90]
                    p.mat[zone] = 10 if case == 'thin_fabric' else 0
                    p.prior[zone] = p.owners[zone] = p.strength[zone] = 0
                    c.margin[zone] = -.8
                elif case == 'negative':
                    zone = np.s_[16:112, 58:176]
                    c.margin[zone] = -.42
                elif case == 'missing_context':
                    p.context[zone] = 204
                self.protected(c, zone)

    def test_ink_separates_an_unqualified_region_even_inside_a_ring(self):
        c = scene()
        ink(c, np.s_[16:112, 150:152])
        self.protected(c, np.s_[16:112, 152:176])
        c = scene()
        inside = np.s_[40:88, 72:120]
        wall = np.zeros_like(c.locked)
        wall[34:94, 66:126], wall[inside] = True, False
        ink(c, wall)
        self.protected(c, inside)

    def test_borrowing_cold_evidence_from_another_owner_is_forbidden(self):
        for mode in ('left', 'right', 'together'):
            with self.subTest(mode=mode):
                c = scene()
                zone = np.s_[16:112, 152:176]
                c.image[BODY], c.image[zone] = (207, 195, 191), COOL
                actor(c.p, zone, x=152)
                if mode == 'left':
                    c.locked[zone] = True
                if mode == 'right':
                    c.locked[:, :152] = True
                self.assertFalse(self.apply(c)[1].any())

    def test_foreign_donors_and_confidence_cannot_influence_a_neighbour(self):
        for kind in ('panel', 'inset', 'locked', 'claimed', 'text', 'hair', 'fabric',
                     'margin_panel', 'margin_locked'):
            with self.subTest(kind=kind):
                outputs = []
                for i, color in enumerate(((204, 204, 204), (250, 190, 154))):
                    c = scene()
                    p, zone = c.p, np.s_[:, 152:]
                    if kind in ('panel', 'margin_panel'):
                        panel(p, [152, 0, 192, 128], adjacent=True)
                        actor(p, np.s_[16:112, 152:176], frame='B', x=152)
                    elif kind == 'inset':
                        zone = np.s_[44:84, 76:116]
                        panel(p, [76, 44, 116, 84])
                        actor(p, zone, frame='B')
                    elif kind in ('locked', 'margin_locked'):
                        c.locked[zone] = True
                    elif kind == 'claimed':
                        p.claims[zone] = 1
                    elif kind == 'text':
                        p.layout['texts'].append(dict(rect=[152, 0, 192, 128]))
                    elif kind in ('hair', 'fabric'):
                        p.mat[zone] = p.prior[zone] = 3 if kind == 'hair' else 10
                    if kind.startswith('margin_'):
                        c.margin[:, 120:152] = -.02
                        c.margin[zone] = .18 if i else -.18
                    else:
                        p.precise[zone] = p.context[zone] = color
                    outputs.append(self.protected(c, zone))
                self.assertTrue(np.array_equal(*outputs))

    def test_daylight_inset_is_independent_of_outer_night(self):
        results = []
        target = np.s_[30:98, 52:140]
        for night in (False, True):
            c = scene(body=target, night=night)
            panel(c.p, [36, 20, 156, 108])
            c.p.portraits[0].update(frame='B', head=[60, 34, 92, 64], face=[64, 37, 88, 60])
            out, changed = self.apply(c)
            self.assertTrue(changed[target].any())
            results.append(out)
        self.assertTrue(np.array_equal(*results))

    def test_no_double_dose_or_abrupt_flat_cut(self):
        c = scene()
        stripe = np.s_[16:112, 96:100]
        c.p.g[stripe], c.image[stripe] = 115, (104, 117, 143)
        c.p.precise[stripe], c.p.context[stripe] = (141, 111, 91), (134, 111, 92)
        out, changed = self.apply(c)
        self.assertTrue(changed[CONTROL].any())
        self.assertLessEqual(int(bias(out[64, 90:106]).max()), 42)
        c = scene()
        zone = np.s_[16:112, 120:176]
        c.p.mat[zone] = c.p.prior[zone] = c.p.owners[zone] = c.p.strength[zone] = 0
        c.margin[zone] = -.8
        out = self.protected(c, zone)
        self.assertLessEqual(int(np.abs(np.diff(bias(out[64, 114:130]))).max()), 16)

    def test_optional_strength_validation_and_cancellation(self):
        c = scene()
        c.p = replace(c.p, strength=None)
        self.assertTrue(self.apply(c)[1][CONTROL].any())
        for kind in ('nan', 'shape', 'lock'):
            with self.subTest(kind=kind):
                c = scene()
                if kind == 'nan':
                    c.margin[PATCH] = np.nan
                elif kind == 'shape':
                    c.margin = c.margin[:-1]
                else:
                    c.locked = c.locked.astype(np.uint8)
                with self.assertRaises(ValueError):
                    shadow.tone(c.p, c.image, c.margin, c.locked)
        for delay in (0, 2):
            c = scene()
            before = c.image.copy()
            calls = iter([False] * delay + [True])
            with self.assertRaises(InterruptedError):
                shadow.tone(c.p, c.image, c.margin, c.locked, stop=lambda: next(calls, True))
            self.assertTrue(np.array_equal(before, c.image))

    def test_varied_patches_barriers_and_chroma(self):
        rng = np.random.default_rng(261228)
        for index in range(12):
            with self.subTest(index=index):
                x, y = int(rng.integers(66, 104)), int(rng.integers(40, 62))
                w, h = int(rng.integers(17, 30)), int(rng.integers(17, 30))
                right, width = int(rng.integers(152, 162)), 1 + index % 3
                gray = int(rng.integers(199, 215))
                field = round(float(rng.uniform(.36, .6)), 3)
                colors = [np.array(a) + rng.integers(-5, 6, 3) for a in (COOL, PRECISE, CONTEXT)]
                zone = np.s_[y:y+h, x:x+w]
                side = np.s_[16:112, right:176]

                def make():
                    return scene(gray=gray, margin=field, colors=colors)

                self.assertTrue(self.apply(make())[1][zone].any())
                c = make()
                actor(c.p, zone, x=x, y=y)
                self.protected(c, zone)
                c = make()
                c.p.mat[zone], c.margin[zone] = 10, -.75
                self.protected(c, zone)
                c = make()
                ink(c, np.s_[16:112, right-width:right])
                self.protected(c, side)
                outputs = []
                for color in ((204, 204, 204), (250, 190, 154)):
                    c = make()
                    panel(c.p, [right, 0, 192, 128], adjacent=True)
                    actor(c.p, side, frame='B', x=right)
                    c.p.precise[:, right:] = c.p.context[:, right:] = color
                    outputs.append(self.protected(c, side))
                self.assertTrue(np.array_equal(*outputs))


if __name__ == '__main__':
    unittest.main()
