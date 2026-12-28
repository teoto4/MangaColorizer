"""The halftone screen and the unwanted colour beat must both be present."""
from pathlib import Path
import unittest
import sys
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip import cloth_raster as ra,moss_light
from moss_complexion_review import edges


def printed(f=.231,beat=None,slopes=2,side='both'):
    beat=abs(f-.25) if beat is None else beat
    y,x=np.indices((441,539))
    def wave(rate,n):
        return np.cos(rate*2*np.pi*(x+y))+np.cos(rate*2*np.pi*(x-y))*(n==2)
    g=np.rint(146+53*wave(f,slopes)).astype('u1')
    rgb=np.broadcast_to(np.float32([141,156,135]),(*g.shape,3)).copy()
    rgb+=(g.astype('f')-146)[:,:,None]*.45
    rgb+=np.float32([16,-10,9])*wave(beat,1 if side=='single'else 2)[:,:,None]
    return g,np.rint(rgb).clip(0,255).astype('u1')


class Screen(unittest.TestCase):
    def test_correct_band_with_protected_text_and_ink(self):
        for f in (.231,.217,.279):
            g,rgb=printed(f)
            g[300:304]=4
            hold=np.zeros_like(g,bool)
            hold[25:100,18:310]=True
            printed_mask,changed,stats=ra.apply(g,rgb,hold)
            self.assertTrue(stats['pixels']>20000)
            self.assertTrue(np.allclose(stats['carrier'],f,atol=.002))
            self.assertTrue(np.array_equal(printed_mask[hold],rgb[hold]))
            self.assertFalse(changed[300:304].any())
            self.assertTrue(np.array_equal(moss_light.luma(rgb),moss_light.luma(printed_mask)))
            self.assertEqual(edges(rgb,printed_mask),0)
            center=np.s_[144:294,128:374]
            diff=lambda x:np.std((x[center][:,:,0].astype('f')-x[center][:,:,1]))
            self.assertLess(diff(printed_mask),diff(rgb)*.21)

    def test_drawing_and_colour_must_support_same_frequencies(self):
        for opts in (dict(beat=.045),dict(slopes=1),dict(side='single')):
            g,rgb=printed(**opts)
            self.assertIsNone(ra.detect(g,rgb))
        g,rgb=printed()
        self.assertIsNone(ra.detect(np.full_like(g,180),rgb))
        self.assertIsNone(ra.detect(g,np.full_like(rgb,182)))
        self.assertIsNone(ra.detect(g,cv2.cvtColor(g,cv2.COLOR_GRAY2RGB)))

    def test_ordinary_checked_cloth(self):
        g,rgb=printed()
        y,x=np.indices(g.shape)
        for width in (31,26):
            pattern=(((x//width+y//width)%2)*66-33).astype('f')
            cloth=np.uint8(np.clip(rgb.astype('f')*.02+120+pattern[:,:,None]*np.float32([1,-.6,1]),0,255))
            self.assertIsNone(ra.detect(g,cloth))
        self.assertIsNone(ra.detect(g,(rgb.astype('f')*.1+100).astype('u1')))

    def test_tiny_support_is_insufficient(self):
        g,rgb=printed()
        g[135:]=155
        g[:,155:]=155
        self.assertIsNone(ra.detect(g,rgb))
        self.assertFalse(ra.apply(g[:145],rgb[:145],np.zeros_like(g[:145],bool))[1].any())

    def test_separate_panel_has_no_permission(self):
        g,rgb=printed()
        g[:,320:]=175
        final,mask,_=ra.apply(g,rgb,np.zeros_like(g,bool))
        self.assertTrue(mask[:,:280].any())
        self.assertTrue(np.array_equal(final[:,328:],rgb[:,328:]))

    def test_masks_and_geometry_mandatory(self):
        g,rgb=printed()
        with self.assertRaises(ValueError):
            ra.apply(g,rgb,g)
        with self.assertRaises(ValueError):
            ra.apply(g,rgb[:,:-1],g>255)
        out,mask,stats=ra.apply(g,rgb,np.ones_like(g,bool))
        self.assertEqual(stats['pixels'],0)
        self.assertTrue(np.array_equal(out,rgb))
        self.assertFalse(mask.any())


if __name__=='__main__':
    unittest.main()
