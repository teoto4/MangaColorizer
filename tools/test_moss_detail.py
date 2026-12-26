"""Directional and weaker edge constraints, independent of any graphic novel."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from mip import moss_detail as md


def rgb(g):
    return cv2.cvtColor(g,cv2.COLOR_GRAY2RGB)


class Details(unittest.TestCase):
    def setUp(self):
        self.g = np.full((220,224),195,dtype='uint8')
        self.g[:,28:80] = 149
        self.g[:,104:160] = 97
        self.g[30:170,180:190] = 15
        self.lock = (self.g<32)
        self.lock[:40] = True
        self.base = rgb(self.g)
        self.weak = self.base.copy()
        self.weak[~self.lock & (self.g==149)] = 174

    def test_strong_and_weak(self):
        q = md._reference(self.g,self.base)
        core,lost = md._missing(q,self.weak)
        self.assertFalse(core.any())
        self.assertTrue(lost.any())
        a = md.projection(self.g,self.base,self.weak,self.lock,lambda:False)
        b,bad = md._missing(q,a)
        self.assertFalse(b.any())
        self.assertLess(bad.sum(),lost.sum())
        np.testing.assert_array_equal(a[self.lock],self.base[self.lock])

    def test_unsafe_input_is_not_admitted(self):
        with self.assertRaises(ValueError):
            md.preserve(self.g,self.base,self.weak,self.lock,[],lambda:False)

    def test_preserve(self):
        # A localized loss that still passes the independent pre-existing check.
        seed = self.weak.copy()
        seed[100:] = self.base[100:]
        im,checks,stats = md.preserve(self.g,self.base,seed,self.lock,[],lambda:False)
        self.assertTrue(stats['accepted'])
        self.assertLess(stats['after'],stats['before'])
        self.assertTrue(checks[-1]['passed'])
        self.assertTrue(np.array_equal(im[self.lock],self.base[self.lock]))

    def test_no_loss_no_rewrite(self):
        im,checks,stats = md.preserve(self.g,self.base,self.base,self.lock,[],lambda:False)
        self.assertFalse(stats['accepted'])
        np.testing.assert_array_equal(im,self.base)

    def test_no_new_damage(self):
        q = md._reference(self.g,self.base)
        prior = md._missing(q,self.base)
        result,loss,restored = md.retain(q,self.base,prior,self.weak)
        self.assertEqual(loss,0)
        self.assertGreater(restored,0)
        for missing in md._missing(q,result):
            self.assertFalse(missing.any())

    def test_cancel(self):
        with self.assertRaises(InterruptedError):
            md.projection(self.g,self.base,self.weak,self.lock,lambda:True)

    def test_bad_text_is_rejected(self):
        x = self.base.copy()
        x[self.lock] = 45
        with self.assertRaises(ValueError):
            md.preserve(self.g,self.base,x,self.lock,[],lambda:False)

    def test_retry_only_after_rejection(self):
        with patch.object(md.registration,'register') as f:
            for loss,method in [(.5,'local'),(.58,'wide')]:
                self.assertIsNone(md.retry(self.g,self.weak,dict(selected=loss,method=method)))
        self.assertFalse(f.called)

    def test_reject_weak_tiles_and_reject_local_regression(self):
        first = dict(selected=.51,method='wide')
        with patch.object(md.registration,'register',return_value=self.base), \
             patch.object(md.registration,'match_score',side_effect=[.5,.51]):
            self.assertIsNone(md.retry(self.g,self.weak,first))
        with patch.object(md.registration,'register',return_value=self.base), \
             patch.object(md.registration,'match_score',side_effect=[.51,.64]+[.83,.34]*12):
            self.assertIsNone(md.retry(self.g,self.weak,first))
        with patch.object(md.registration,'register',return_value=self.base), \
             patch.object(md.registration,'match_score',side_effect=[.51,.64]+[.55,.61]*12):
            _,info = md.retry(self.g,self.weak,first)
            self.assertEqual(info['method'],'local-retry')
            self.assertLess(info['worst_loss'],0.)

    def test_blank_warp_is_not_evidence(self):
        flat = np.full_like(self.g,162)
        img = rgb(flat)
        b = rgb(np.full_like(self.g,182))
        m = np.full_like(self.g,1)
        out,info = md.restrict(flat,b,self.lock,img,m,np.full_like(img,255))
        self.assertEqual(info['veto'],self.g.size)
        np.testing.assert_array_equal(out,b)


if __name__ == '__main__':
    unittest.main()
