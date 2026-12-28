from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip import material_veto as mv
from unittest.mock import patch
import moss_book_flow as app
import moss_book_second as book


class LocalVeto(unittest.TestCase):
    def setUp(self):
        self.gray=np.full((160,160),181,'u1')
        ids=np.zeros_like(self.gray,dtype='i4')
        ids[18:60,25:95]=1
        self.ids=ids
        self.stats=np.zeros((2,5),'i4')
        self.stats[:,4]=np.bincount(ids.ravel())
        self.before=np.zeros(ids.shape+(4,),'f')
        self.before[...,3]=.36
        self.after=self.before.copy()
        self.after[ids==1]=[0.,.61,0.,.01]
        self.hints=np.zeros_like(self.gray)
        self.hints[ids==1]=3
        self.expected=ids==1

    def choose(self):
        return mv.decide(self.gray,self.hints,self.before,self.after,self.ids,self.stats)

    def test_only_disputed_cell(self):
        self.hints[100:120,25:95]=3
        self.after[100:120,25:95]=[0.,1.,0.,0.]
        result,details=self.choose()
        self.assertTrue(np.array_equal(result,self.expected))
        self.assertEqual(len(details),1)
        self.assertEqual(details[0]['material'],'skin')

    def test_protect_gap_between_fingers(self):
        self.after[:]=self.before
        self.after[42:60,29:64]=[0.,.6,0.,0.]
        result,items=self.choose()
        self.assertFalse(result.any())
        self.assertFalse(items)

    def test_never_creates_a_hint(self):
        self.hints[self.expected]=0
        self.assertFalse(self.choose()[0].any())
        self.hints[self.expected]=2
        self.assertFalse(self.choose()[0].any())

    def test_part_of_cell_in_conflict(self):
        self.after[18:30]=self.before[18:30]
        self.assertFalse(self.choose()[0].any())

    def test_remove_both_sides_of_control(self):
        guide=np.repeat(self.gray[...,None],3,2)
        guide[self.expected]=[70,100,170]
        areas=self.expected.astype('u1')
        areas[115:125,10:25]=2
        before=guide.copy()
        support=[dict(key=1,pixels=int(self.expected.sum())),dict(key=2,pixels=150)]
        with patch.object(mv.review,'preview',return_value=(self.before,self.after,self.ids,self.stats)):
            out,tags,mat,new,mask,proof=mv.withdraw(self.gray,guide,self.hints,areas,support,None,None)
        self.assertTrue(np.array_equal(before,guide))
        self.assertEqual(new,[dict(key=2,pixels=150)])
        self.assertTrue(np.array_equal(mask,self.expected))
        self.assertTrue((out[self.expected]==181).all())
        self.assertTrue((tags[mask]==0).all() and (mat[mask]==0).all())
        self.assertTrue(np.array_equal(mat[~mask],areas[~mask]))
        self.assertEqual(proof['controls'],int(mask.sum()))
        self.assertEqual(proof['skin'],0)

    def test_drawing_and_hair_are_protected(self):
        self.gray[18:23,25:95]=0
        self.hints[23:28,25:95]=2
        mask,_=self.choose()
        self.assertFalse(mask[self.gray<24].any())
        self.assertFalse(mask[self.hints==2].any())
        self.assertGreater(mask.sum(),0)

    def test_bad_geometry(self):
        self.stats[1,4]+=33
        with self.assertRaises(ValueError):
            self.choose()

    def test_off_without_opt_in(self):
        args=[('body','bounded',[1])]
        self.assertIs(book.guard(object(),args),args)

    def test_book_routes_are_paired(self):
        for pre in ('','inspect-35fab5d393-','clean-b666667777-','inspect-01c891c242-clean-b666667777-'):
            self.assertTrue(app.routes_match(pre+'jacket',pre+'lined'))
            self.assertTrue(app.routes_match(pre+'body',pre+'bounded'))
            self.assertFalse(app.routes_match(pre+'body',pre+'lined'))
        self.assertFalse(app.routes_match('inspect-35fab5d393-body','bounded'))
        self.assertFalse(app.routes_match('inspect-35fab5d393-body','inspect-35fab5d394-bounded'))
        self.assertFalse(app.routes_match('inspect-35fab5d39-body','inspect-35fab5d39-bounded'))


if __name__=='__main__':
    unittest.main()
