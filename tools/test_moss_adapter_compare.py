"""Audit checks use small fake receipts and LAB arrays, never a private scan."""
import copy
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import moss_adapter_compare as audit


class Matched(unittest.TestCase):
    def setUp(self):
        self.one=dict(group='validation',indices=[3,5],proof=dict(sha256='first'),data='d',
                      strength=1.,guide='g',script='s',code='c',injection='i',appearance='a',
                      controller=dict(version='1',head='h',axes='x',rate=.74,driver='m'))
        self.two=copy.deepcopy(self.one)
        self.two['proof']['sha256']='second'

    def test_driver_difference_disclosed(self):
        self.assertEqual(audit.settings(self.one,self.two),[])
        self.two['controller']['driver']='other'
        self.two['appearance']='new'
        self.assertEqual(audit.settings(self.one,self.two),['appearance','driver'])

    def test_mismatch_refused(self):
        for key in ('data','group','strength','guide','indices','code','script'):
            change=dict(self.two)
            change[key]=None
            with self.assertRaises(ValueError):
                audit.settings(self.one,change)
        with self.assertRaises(ValueError):
            audit.settings(self.one,self.one)
        for key in ('version','head','axes','rate'):
            self.two['controller'][key]=None
            with self.assertRaises(ValueError):
                audit.settings(self.one,self.two)
            self.two['controller'][key]=self.one['controller'][key]

    def test_local_scores_exclude_paper_ink_and_unrelated_areas(self):
        target=np.array([[[4,28,30],[99,34,32],[50,15,0],[56,20,0],[60,26,0]]],np.float32)
        result=target.copy()
        result[0,[0,1,3,4],1:]=0
        area=np.array([[True,True,True,True,False]])
        out=audit.local_colour(target,result,area)
        self.assertEqual(out['pixels'],2)
        self.assertEqual(out['ab'],10.)
        self.assertEqual(out['large_pct'],50.)
        self.assertEqual(out['drop_pct'],50.)
        self.assertIsNone(audit.local_colour(target,result,np.zeros_like(area))['drop_pct'])


if __name__=='__main__':
    unittest.main()
