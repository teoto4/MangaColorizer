"""Synthetic tests for a prompted review of material continuity."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import material_review as mr


class Continuity(unittest.TestCase):
    def setUp(self):
        self.scan = np.full((300,300),180,'uint8')
        self.image = np.full((*self.scan.shape,3),(105,123,150),'uint8')
        self.obj = np.zeros_like(self.scan,bool)
        self.obj[66:172,105:188] = True
        self.image[self.obj] = (172,146,115)
        self.image[120:172,105:188] = (202,91,137)
        self.image[128:137,105:188] = (147,60,78)
        self.guard = np.zeros_like(self.obj)
        self.guard[121:124,:] = True
        self.lock = np.zeros_like(self.obj)
        self.lock[:,182:184] = True
        self.note = dict(issue='material',kind='object',color='#AE9376',point_2d=[500,500],
                         bbox_2d=[300,400,700,600],sample_2d=[480,295],certainty='high',
                         evidence='Continuous folds',target='Match the upper cloth',view='both')
        self.area = dict(point_2d=[500,500],bbox_2d=[275,190,725,620])
        self.extra = dict(point_2d=[420,490],bbox_2d=[285,195,730,615])

    def segment(self,image,point,box):
        # Recover fixture coordinates from the prompt within a padded crop.
        ref = self.area if point[0]-box[0] == 150-round(.275*300) else self.extra
        x,y = (round(n*300/1000)-offset for n,offset in zip(ref['point_2d'],point))
        m = self.obj[y:y+image.shape[0],x:x+image.shape[1]].copy()
        if ref is self.area and image.ndim==2:
            m[140-y:154-y,115-x:131-x] = False
        return m,dict(score=.96,agreement=.88)

    def draft(self,view='Original',**options):
        return mr.propose(view,self.image,self.scan,self.guard,self.lock,self.note,self.area,
                          segment=options.pop('segment',self.segment),**options)

    def test_edit_region_and_tonal_range(self):
        for v in ('Original','Remake'):
            with self.subTest(view=v):
                before = self.image.copy()
                one = self.draft(v)[1]
                updated,diff,proof = self.draft(v,extra=self.extra)
                self.assertFalse(one[148,123])
                self.assertTrue(diff[148,123] and diff[150,150])
                self.assertFalse((diff & (~self.obj|self.guard|self.lock)).any())
                self.assertFalse(diff[:120].any())
                self.assertTrue(np.array_equal(before,self.image))
                self.assertTrue(np.array_equal(diff,(updated!=before).any(2)))
                luma = lambda pic: cv2.cvtColor(pic.astype('f'),cv2.COLOR_RGB2GRAY)
                self.assertLess(float(np.max(abs(luma(updated)-luma(before)))),1)
                self.assertGreater(proof['before_chroma'],proof['after_chroma']+12)

    def test_wrong_owner_and_weak_masks(self):
        with self.assertRaises(ValueError):
            self.draft(extra=dict(self.extra,point_2d=[672,490]))
        weak = lambda *a: (self.segment(*a)[0],dict(score=.82,agreement=.7))
        with self.assertRaises(ValueError):
            self.draft(segment=weak)
        self.note['kind']='skin'
        with self.assertRaises(ValueError):
            self.draft()

    def test_same_colour_sample_outside_material(self):
        self.note['sample_2d']=[315,292]
        self.image[78:102,84:103]=(172,146,115)
        with self.assertRaisesRegex(ValueError,'образец'):
            self.draft()

    def test_detached_reference_is_not_a_witness(self):
        self.obj[101:105] = False
        with self.assertRaisesRegex(ValueError,'образец'):
            self.draft()

    def test_second_click_on_a_disconnected_piece(self):
        self.obj[:,134:137] = False
        with self.assertRaisesRegex(ValueError,'Второй ориентир'):
            self.draft(extra=self.extra)

    def test_repeat_cannot_change_pinned_colour(self):
        with patch.object(mr.qa,'consistent',side_effect=ValueError('pin')), \
             patch.object(mr.qa,'verify_patch') as verify:
            with self.assertRaisesRegex(ValueError,'pin'):
                mr.check('Original',self.image,self.scan,self.guard,self.lock,
                         self.note,self.area,{}, {},provider='codex',cache=None)
            verify.assert_not_called()

    def test_original_respects_ink(self):
        self.scan[146:149,:] = 12
        self.assertFalse(self.draft(extra=self.extra)[1][146:149].any())
        self.lock[150,150] = True
        with self.assertRaises(ValueError):
            self.draft()

    def test_no_draft_leaves_a_veto(self):
        with patch.object(mr.qa,'consistent',return_value=False), \
             patch.object(mr,'propose',return_value=self.draft()), \
             patch.object(mr.qa,'verify_patch',return_value=dict(status='ok',decision='accept',
                          bounds='spill',material='same',reason='edges')):
            out,diff,review = mr.check('Original',self.image,self.scan,self.guard,self.lock,
                                       self.note,self.area,{}, {},provider='codex',cache=None)
        self.assertIs(out,self.image)
        self.assertFalse(diff.any())
        self.assertEqual('review',review['state'])


if __name__=='__main__':
    unittest.main()
