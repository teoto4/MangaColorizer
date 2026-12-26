"""Synthetic pages for the abstention rules. No scan or learned profile needed."""
from pathlib import Path
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import iris_review as review, iris_tint as tint, moss_light as ml, palette_memory


def fields(x,owner='a',y=88):
    v,u = (np.arange(120)+.5-60)/4,(np.arange(120)+.5-60)/4
    iris = np.float32((u**2+v[:,None]**2)<8**2)
    opening = np.float32((u/13)**2+(v[:,None]/10)**2<1.)
    site = dict(id=owner,x=x,y=y,peak=.76,rect=[0,0,200,200])
    return site,(iris,opening,iris,opening)


def person(key='a'):
    return dict(id=key,page='f'*64,frame='left',face=[14,14,186,186])


class Iris(unittest.TestCase):
    def setUp(self):
        yy,xx = np.mgrid[:200,:200]
        self.gray = np.full((200,200),208,'uint8')
        self.image = np.full((200,200,3),209,'uint8')
        self.pair = [fields(60),fields(140)]
        self.left = (yy+.5-88)**2+(xx+.5-60)**2<8**2
        self.right = (yy+.5-88)**2+(xx+.5-140)**2<8**2
        self.gray[self.left|self.right] = 128
        self.image[self.left|self.right] = [164,103,54]
        self.donor = self.image.copy()
        self.image[self.left] = [53,113,211]
        self.lock = np.zeros_like(self.left)
        self.lock[86:88] = True
        self.original = self.image.copy()
        self.rows = [person()]

    def apply(self,sites=None,groups=None,prior=None,stop=lambda:False):
        return review.apply(self.gray,self.donor,self.image,self.lock,self.rows,
                            {'left':'day'},groups or [],prior or {},
                            self.pair if sites is None else sites,stop)

    def test_change_only_the_supported_iris(self):
        out,report,fresh = self.apply()
        active = np.any(self.image!=out,axis=2)
        self.assertGreater(int(active.sum()),75)
        self.assertEqual(int(active.sum()),report['pixels'])
        self.assertFalse(active[self.right].any())
        self.assertFalse(active[self.lock].any())
        self.assertFalse(active[:76].any())
        self.assertFalse(active[:,74:].any())
        self.assertTrue(np.array_equal(ml.luma(self.image),ml.luma(out)))
        self.assertTrue(np.array_equal(self.original,self.image))
        self.assertIn('a',fresh)
        self.assertGreater(out[self.left,0].mean(),self.image[self.left,0].mean())

    def test_unilateral_unknown(self):
        known = tint.Pigment('donor',np.float32([20,13]),.8)
        out,report,fresh = self.apply(self.pair[:1],[['a','b']],{'b':known})
        self.assertIs(out,self.image)
        self.assertFalse(fresh)
        self.assertEqual(report['events'][0]['reason'],'incomplete')

    def test_healthy_saturated_pair_not_dimmed_for_blurry_donor(self):
        self.image[self.left|self.right] = [255,170,26]
        self.donor[self.left|self.right] = [180,155,116]
        out,report,fresh = self.apply()
        self.assertIs(out,self.image)
        self.assertEqual(report['pixels'],0)

    def test_no_donor_disagreement_override(self):
        self.donor[self.right] = [61,165,94]
        out,_,_ = self.apply()
        self.assertIs(out,self.image)

    def test_consistent_heterochromia_is_not_corrected(self):
        self.donor = self.image.copy()
        out,_,_ = self.apply()
        self.assertIs(out,self.image)

    def test_protect_ink_and_highlights(self):
        self.gray[84:86] = 0
        self.gray[89:92] = 255
        out,_,_ = self.apply()
        active = np.any(self.image!=out,axis=2)
        self.assertTrue(active.any())
        self.assertFalse(active[(self.gray==0)|(self.gray==255)].any())

    def test_missing_lid_weak_peak_and_insufficient_spacing(self):
        for kind in ('lid','peak','spacing','third'):
            left,layers = fields(60)
            right = fields(140)
            entries = []
            if kind=='lid':
                layers[1][:] = 0
            elif kind=='peak':
                left['peak'] = .34
            elif kind=='spacing':
                right = fields(77)
            else:
                entries.append(fields(98))
            out,_,_ = self.apply([(left,layers),right]+entries)
            self.assertIs(out,self.image)

    def test_overlap_has_no_arbitrary_owner(self):
        self.rows.append(person('b'))
        entries = self.pair+[fields(61,'b'),fields(142,'b')]
        for records in (entries,entries[::-1]):
            out,report,fresh = self.apply(records)
            self.assertIs(out,self.image)
            self.assertFalse(fresh)
            self.assertEqual(['overlap']*2,[e['reason'] for e in report['events']])

    def test_history_is_limited_to_group(self):
        p = tint.Pigment('donor',np.float32([6,-19]),.9)
        out,t,_ = self.apply(prior={'b':p})
        self.assertEqual([],t['events'][0]['references'])
        self.assertTrue(np.array_equal(out,self.apply()[0]))
        self.assertEqual(['b'],self.apply(groups=[['a','b']],prior={'b':p})[1]['events'][0]['references'])

    def test_repeated_scan_does_not_vote_for_itself(self):
        p = tint.Pigment('donor',np.float32([6,-19]),.9)
        out,_,fresh = self.apply(groups=[['a']],prior={'a':p})
        self.assertTrue(np.array_equal(out,self.apply()[0]))
        self.assertIsNot(fresh['a'],p)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self.apply([fields(70,'missing')])
        with self.assertRaises(ValueError):
            self.apply(groups=[['a','b'],['b','c']])
        with self.assertRaises(ValueError):
            self.apply(groups=[['a','a']])
        self.lock = self.lock.astype('uint8')
        with self.assertRaises(ValueError):
            self.apply()

    def test_history_is_versioned_and_pre_edit(self):
        row = person()
        state = palette_memory.Memory(1,((row,None,{}),))
        _,_,fresh = self.apply()
        entry = review._publish(state,row['page'],fresh,'rev')
        self.assertNotIn('iris',row)
        self.assertEqual({},review._evidence(state,'rev'))
        self.assertEqual({},review._evidence(entry,'different'))
        self.assertIs(review._evidence(entry,'rev')['a'],fresh['a'])
        self.assertIsNone(review._publish(None,row['page'],fresh,'rev'))
        self.assertIsNot(entry,state)

    def test_stop(self):
        with self.assertRaises(InterruptedError):
            self.apply(stop=lambda:True)

    def test_corrupt_prediction_count(self):
        with self.assertRaises(ValueError):
            list(review.read_maps(dict(sites=[{}]),[]))

    def test_inactive_without_selection(self):
        for flag,rows,status in [('0',self.rows,'off'),('1',[],'no-portraits'),('1',self.rows,'no-profile')]:
            with patch.dict(os.environ,MANGA_MOSS_IRIS=flag),patch.object(review.ip,'active',return_value=None):
                out,trace,state = review.refine(ROOT,None,self.gray,self.donor,self.image,self.lock,
                    'f'*64,rows,{},[],None,'current',lambda:False)
                self.assertIs(out,self.image)
                self.assertEqual(status,trace['status'])
                self.assertEqual(state,'current')


if __name__=='__main__':
    unittest.main()
