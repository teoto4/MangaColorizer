"""Hand-local correction boundaries. No weights or user images required."""
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import hand_repair as hr,hand_shapes as hs,moss_light
from mip.runtime import digest


class HandBoundaries(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.box = [54,50,78,78]
        self.where = hr.where(self.box)
        self.gray = np.full((224,180),200,np.uint8)
        self.lock = np.zeros_like(self.gray,bool)
        self.gray[59] = 15
        self.lock[59] = True
        self.lock[70,56:61] = True
        self.skin = np.zeros_like(self.gray)
        self.skin[self.where] = 1
        self.hand = self.skin==1
        self.hand[:,71:] = False
        self.base = np.full((*self.gray.shape,3),(230,181,157),np.uint8)
        self.prior = np.full_like(self.base,(150,163,189))
        self.night = np.zeros_like(self.gray,bool)
        self.hit = dict(rect=self.box,score=.71,views=['panel','page640','tile'])
        self.quality = dict(confidence=.8,inside=.87,area=.71,support=.67)
        self.panels = dict(panels=[dict(rect=[0,0,180,224],id='a')])
        self.light = dict(rows=[dict(panel='a',light='day')])

    def suspect(self,**changes):
        return hr.suspect(self.gray,self.lock,self.base,self.prior,self.skin,self.night,
                          dict(self.hit,**changes))

    def test_vote_is_independent_of_tile_count(self):
        rows = [dict(rect=self.box,score=.91,view='tile') for _ in range(8)]
        self.assertEqual(hs.fuse(rows),[])
        rows.append(dict(rect=[53,50,78,78],score=.62,view='panel'))
        got = hs.fuse(rows)
        self.assertEqual(len(got),1)
        self.assertEqual(got[0]['rect'],self.box)
        self.assertEqual(got[0]['views'],['panel','tile'])

    def test_windows_inside_wide_narrow_and_portrait(self):
        for h,w in ((200,900),(600,300),(11,12),(3000,54)):
            rects = list(hs.windows((h,w),[dict(rect=[1,1,w,h])]))
            self.assertLessEqual(len(rects),85)
            for _,(x,y,r,b),_ in rects:
                self.assertTrue(0<=x<r<=w and 0<=y<b<=h)
        with self.assertRaises(ValueError):
            list(hs.windows((120,100),[dict(rect=[-1,0,100,100])]))

    def test_no_demand_without_agreement(self):
        self.assertEqual(self.suspect(),'candidate')
        self.assertEqual(self.suspect(score=.59),'weak')
        self.assertEqual(self.suspect(views=['tile']),'weak')
        self.assertEqual(self.suspect(rect=[1,1,50,60]),'scale')
        self.skin[:,:76] = 0
        self.assertEqual(self.suspect(),'little-skin')

    def test_never_neutralize_a_night_panel(self):
        self.night = hr.night_map(self.gray,self.panels['panels'],[dict(panel='a',light='night')])
        self.assertEqual(self.suspect(),'night')
        self.night[:,:] = False
        self.base[:] = self.prior
        self.assertEqual(self.suspect(),'tone')

    def test_shape_uses_overlap_as_well_as_sam_confidence(self):
        large = np.ones_like(self.hand)
        chosen,meta = hs.select_mask(self.skin==1,self.hand,[(large,.98),(self.hand,.67)])
        self.assertEqual(meta['index'],1)
        self.assertTrue(np.array_equal(chosen,self.hand))
        self.assertTrue(hr.confirmed(meta))
        self.assertFalse(hr.confirmed(dict(meta,confidence=.36)))
        self.assertFalse(hr.confirmed(dict(meta,support=.44)))
        with self.assertRaises(ValueError):
            hs.select_mask(self.hand,self.hand,[(self.hand,float('nan'))])

    def test_no_contour_without_foreground(self):
        blank = np.zeros_like(self.skin)
        _,mask = hs.surface(self.gray,self.box,blank,blank,self.lock,blank>0)
        self.assertFalse(mask.any())

    def test_tint_protects_luma_ink_and_background(self):
        q,mask = hs.surface(self.gray,self.box,self.skin,self.skin,self.lock,self.hand)
        result = hr.tint(self.gray[q],self.base[q],self.prior[q],mask)
        self.assertTrue(np.array_equal(moss_light.luma(self.prior[q]),moss_light.luma(result)))
        self.assertTrue(np.array_equal(result[~mask],self.prior[q][~mask]))
        self.assertFalse((mask&self.lock[q]).any())
        self.assertTrue((result[mask,0]>result[mask,2]).all())
        self.assertTrue((self.prior[q][mask,0]<self.prior[q][mask,2]).all())

    def run_pass(self,stop=lambda:False):
        return hr.refine(self.root,self.root,self.gray,self.base,self.prior,self.skin,
                         self.lock,self.panels,self.light,stop)

    def install(self):
        live = self.root/'models/hands'/hs.FILE
        live.parent.mkdir(parents=True)
        live.write_bytes(b'wrong hand weights')
        self.assertRaises(OSError,hs.weights,self.root)
        env = patch.dict(hr.os.environ,{'MANGA_MOSS_HANDS':'1'})
        env.start()
        self.addCleanup(env.stop)

    def test_inactive_and_stop(self):
        self.assertEqual(self.run_pass()[1]['status'],'inactive')
        self.install()
        with self.assertRaises(InterruptedError):
            self.run_pass(lambda:True)
        with patch.dict(hr.os.environ,{'MANGA_MOSS_HANDS':'0'}):
            self.assertEqual(self.run_pass()[1]['status'],'inactive')

    def test_ambiguous_crop_does_not_run_contour(self):
        self.install()
        with patch.object(hs,'survey',return_value=[self.hit]), \
             patch.object(hs,'auxiliaries',return_value=((0,1,2),{})), \
             patch.object(hr.pc,'detector',return_value=None), \
             patch.object(hs,'detail',return_value=np.zeros_like(self.skin)), \
             patch.object(hs,'outline') as outline:
            out,record = self.run_pass()
        outline.assert_not_called()
        self.assertEqual(record['status'],'abstained')
        self.assertIs(out,self.prior)

    def test_checked_colour_and_receipts(self):
        self.install()
        duplicate = dict(self.hit)
        with patch.object(hs,'survey',return_value=[self.hit,duplicate]), \
             patch.object(hs,'auxiliaries',return_value=((0,1,2),{})), \
             patch.object(hr.pc,'detector',return_value=None), \
             patch.object(hs,'detail',return_value=self.skin), \
             patch.object(hs,'outline',return_value=(self.hand,self.quality)):
            out,record = self.run_pass()
        self.assertEqual(record['status'],'applied')
        self.assertEqual(duplicate['status'],'overlap')
        before,mask = self.root/'hands/prior.png',self.root/'hands/changes.png'
        self.assertEqual(digest(before),record['prior'])
        self.assertEqual(digest(mask),record['mask'])
        self.assertTrue(np.array_equal(np.array(Image.open(before)),self.prior))
        changed = np.any(out!=self.prior,2)
        self.assertEqual(record['changed'],int(changed.sum()))
        self.assertTrue(np.array_equal(np.array(Image.open(mask))>0,changed))
        self.assertFalse(changed[self.lock].any())
        self.assertFalse(changed[:,73:].any())


if __name__=='__main__':
    unittest.main()
