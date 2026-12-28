"""Invariants for chroma-only calibration with synthetic drawings and lighting."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from mip import cloth_balance as b,cloth_memory as cm,cloth_cast as cc
from mip.cloth_colour import linear_lab


class Chapter(unittest.TestCase):
    def setUp(self):
        self.target=[-8.,-14.]
        self.track=b.unique_key('work',2,self.target)
        self.image=np.zeros((137,195,3),np.uint8)
        self.image[:]=[112,162,210]
        self.image[5:47,10:93]=[42,94,152]
        self.image[:,:40]=[247,173,141]
        self.image[0:4]=255
        self.image[90:93]=0
        self.mask=np.ones(self.image.shape[:2],bool)
        self.mask[:,170:]=False
        self.points=b.observe(self.image,self.mask,self.target)

    def test_require_multiple_distinct_pages_and_matching_costume(self):
        observations=[(self.track,i,self.points)for i in ('a','b','b')]
        for k in (b.unique_key('other',2,self.target),b.unique_key('work',3,self.target),
                  b.unique_key('work',2,[0,-11])):
            self.assertFalse(b.consensus(observations+[(k,'c',self.points)]))
        self.assertIn(self.track,b.consensus(observations+[(self.track,'c',self.points)]))

    def test_shadow_ink_skin_and_foreign_pixels(self):
        original=self.image.copy()
        goal=b.consensus([(self.track,i,self.points)for i in range(3)])[self.track]
        new,proof=b.correct(self.image,self.mask,self.points,goal)
        self.assertGreater(proof['pixels'],5000)
        self.assertTrue(np.array_equal(original,self.image))
        outside=(~self.mask)|(self.image[:,:,0]==247)|np.isin(self.image[:,:,0],[0,255])
        self.assertTrue(np.array_equal(original[outside],new[outside]))
        self.assertLess(float(np.max(np.abs(linear_lab(new)[:,:,0]-linear_lab(original)[:,:,0]))),.59)
        self.assertLess(new[32,70,0],new[65,70,0])
        self.assertLess(abs(b.observe(new,self.mask,self.target)['angle']),abs(self.points['angle']))

    def test_refuse_opposite_unknown_or_tiny(self):
        for rgb in (np.full_like(self.image,127),np.tile(np.uint8([242,175,134]),self.mask.shape+(1,))):
            self.assertIsNone(b.observe(rgb,self.mask,self.target))
        self.assertIsNone(b.observe(self.image,self.mask,[2,2]))
        self.assertIsNone(b.observe(self.image[:25,:26],self.mask[:25,:26],self.target))
        self.assertRaises(ValueError,b.observe,self.image,self.mask.astype('f'),self.target)

    def test_screen_is_only_for_structure(self):
        gray=np.full((248,216),157,np.uint8)
        gray[::2,::2]=79
        gray[:,100:104]=0
        original=gray.copy()
        raw=cm.zones(gray)[0]
        adapted=cm.zones(cm.screen_structure(gray))[0]
        self.assertLess(np.count_nonzero(raw),.01*gray.size)
        self.assertGreater(np.count_nonzero(adapted),.8*gray.size)
        self.assertNotEqual(int(adapted[52,21]),int(adapted[52,158]))
        self.assertTrue(np.array_equal(original,gray))
        plain=gray.copy()
        plain[plain==79]=157
        self.assertTrue(np.array_equal(plain,cm.screen_structure(plain)))

    def test_equal_shapes_do_not_imply_equal_contours(self):
        g=np.full((242,348),219,np.uint8)
        g[30:230:32,30:290]=0
        rgb=np.repeat(g[...,None],3,axis=-1)
        area=g>0
        self.assertGreater(b.aligned(g,rgb,area),.98)
        self.assertLess(b.aligned(g,np.roll(rgb,9,axis=0),area),.15)
        self.assertEqual(b.aligned(g,rgb,~np.ones_like(area)),0.)

    def test_do_not_collapse_layers(self):
        rows={i:{1:dict(mode='cloth',vector=np.float32([1.,0.]),visible=63,ink=.64 if i else .04,
                        tone=153)}for i in range(3)}
        links={(i,1):dict(track=11) for i in rows}
        before=cc.continuity(list(rows),rows,links)
        self.assertNotIn('garment_proposal',before[0][1])
        self.assertEqual('layered',before[0][1]['defer'])
        for group in rows.values():
            group[1]['ink']=.01
        after=cc.continuity(list(rows),rows,links)
        self.assertEqual(after[0][1]['garment_proposal'],153)


if __name__=='__main__':
    unittest.main()
