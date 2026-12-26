"""Broad skin checks may abstain. A strong proposal still has strict boundaries."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import moss_light, skin_conflict_pass, skin_conflicts as sc


class Conflicts(unittest.TestCase):
    def setUp(self):
        shape = (232,300)
        self.gray = np.full(shape,172,'uint8')
        self.image = np.full(shape+(3,),[173,177,200],'uint8')
        self.base = np.full_like(self.image,[208,172,140])
        self.alt = np.full((116,150,3),[206,174,157],'uint8')
        self.lock = np.zeros(shape,bool)
        self.mat = np.full(shape,10,'uint8')
        self.old = self.mat.copy()
        self.owner = np.zeros(shape,'uint8')
        self.field = np.full((56,42,4),[.14,.67,.08,.11],'f')
        self.panels = [dict(id='first',rect=[0,0,300,232])]
        self.lights = [dict(panel='first',light='room')]

    def read(self):
        return sc.Consensus(self.gray,self.base,self.image,self.lock,self.panels,self.lights,
                            self.old,self.mat,self.owner,self.field,self.alt)

    def test_incomplete_classification_has_strong_two_source_support(self):
        y = moss_light.luma(self.image)
        v = self.read()
        self.assertTrue(v.preflight()['needed'])
        out,report = v.apply(self.field.copy())
        self.assertGreater(report['changed'],.75*self.gray.size)
        self.assertGreater(int(out[42,70,0]),int(out[42,70,2]))
        np.testing.assert_array_equal(moss_light.luma(out),y)
        np.testing.assert_array_equal(self.image[42,70],[173,177,200])
        self.assertTrue(all(c['accepted'] for c in report['areas']))

    def test_opposing_second_and_empty_first_votes_are_rejected(self):
        cloth = np.full_like(self.field,[.10,0.,.04,.86])
        self.assertIs(self.read().apply(cloth)[0],self.image)
        self.field[:] = cloth
        self.assertFalse(self.read().preflight()['needed'])
        self.assertIs(self.read().apply(self.field)[0],self.image)

    def test_ownership_beats_wrong_material_even_at_soft_edge(self):
        self.owner[:,:17] = 2
        self.mat[:,:17] = 1
        self.mat[:,19:27] = 3
        self.old[:,30:42] = 3
        self.owner[:,43:52] = 1
        self.old[:,43:52] = 1
        self.lock[:,140:158] = True
        out,report = self.read().apply(self.field)
        self.assertGreater(report['changed'],7000)
        for mask in (self.lock,self.owner>0,self.mat==3,self.old==3):
            np.testing.assert_array_equal(out[mask],self.image[mask])

    def test_night_is_protected_on_original_grid(self):
        self.panels.append(dict(id='inset',rect=[123,75,246,203]))
        self.lights.append(dict(panel='inset',light='night'))
        out,report = self.read().apply(self.field)
        self.assertGreater(report['changed'],7000)
        np.testing.assert_array_equal(out[75:203,123:246],self.image[75:203,123:246])
        self.lights[0]['light'] = 'night'
        v = self.read()
        self.assertFalse(v.preflight()['needed'])
        self.assertIs(v.apply(self.field)[0],self.image)

    def test_no_spill_through_panel_or_into_an_inset(self):
        self.panels[0]['rect'] = [1,2,271,229]
        self.panels.append(dict(id='inset',rect=[115,81,165,157]))
        self.lights.append(dict(panel='inset',light='room'))
        # A large inset can itself justify an independent correction.
        active,proof = self.read().apply(self.field)
        self.assertEqual(sum(r['accepted'] for r in proof['areas']),2)
        self.assertGreater(int(active[96,125,0]),int(active[96,125,2]))
        # Withdraw only the inset's evidence. Its border must now stay exact.
        self.base[81:157,115:165] = self.image[81:157,115:165]
        out,report = self.read().apply(self.field)
        self.assertEqual(sum(r['accepted'] for r in report['areas']),1)
        self.assertGreater(report['changed'],7000)
        for area in [np.s_[0:2,:],np.s_[:,271:],np.s_[81:157,115:165]]:
            np.testing.assert_array_equal(out[area],self.image[area])

    def test_overlap_stops_at_ink_inside_shared_strip(self):
        panels = [dict(rect=[0,0,180,232]),dict(rect=[170,0,300,232])]
        selected = np.array([False,True,False])
        self.gray[:,174] = 0
        area = sc._scope(self.gray,panels,selected,self.lock,8)
        self.assertTrue(area[:,:174].all())
        self.assertFalse(area[:,174:].any())
        self.gray[:] = 173
        self.lock[:,172] = True
        area = sc._scope(self.gray,panels,selected,self.lock,8)
        self.assertTrue(area[:,:172].all())
        self.assertFalse(area[:,172:].any())

    def test_cropped_art_but_no_white_gutter_on_outer_edge(self):
        self.panels[0]['rect'][0] = 2
        self.gray[:92,:2] = 255
        area = sc._scope(self.gray,self.panels,np.array([False,True]),self.lock,5)
        self.assertFalse(area[:92,:2].any())
        self.assertTrue(area[92:,:2].all())

    def test_keep_existing_warm_tone_and_require_both_colour_sources(self):
        old = self.base.copy()
        self.base[:] = self.image
        self.assertFalse(self.read().preflight()['needed'])
        self.base[:] = old
        cold = self.image.copy()
        self.image[:] = old
        self.assertIs(self.read().apply(self.field)[0],self.image)
        self.image[:] = cold
        self.alt[:] = [157,182,203]
        self.assertIs(self.read().apply(self.field)[0],self.image)

    def test_guard_invalid_material_map_and_bad_shape(self):
        v = self.read()
        self.field[0,0] = np.nan
        with self.assertRaises(ValueError):
            v.apply(self.field)
        with self.assertRaises(ValueError):
            self.read()
        self.field[:] = .25
        self.lock = self.lock.astype('uint8')
        with self.assertRaises(ValueError):
            self.read()

    def test_no_second_model_when_not_needed(self):
        before = (ROOT,None,self.gray,self.base,self.image,self.lock,self.old,self.mat,
                  self.owner,dict(panels=self.panels),dict(rows=self.lights),{})
        with patch.object(skin_conflict_pass.surface_maps,'execute') as fn:
            for status in ('applied','no-conflict','inactive','alignment','unavailable'):
                out,report = skin_conflict_pass.refine(*before,dict(status=status),{},lambda:False)
                self.assertIs(out,self.image)
                self.assertEqual(report['status'],'not-needed')
            with self.assertRaises(InterruptedError):
                skin_conflict_pass.refine(*before,dict(status='abstained'),{},lambda:True)
            with self.assertRaises(ValueError):
                skin_conflict_pass.refine(*before,dict(status='abstained'),{},lambda:False)
            fn.assert_not_called()


if __name__=='__main__':
    unittest.main()
