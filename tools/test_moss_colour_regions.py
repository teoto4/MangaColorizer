"""Cross-environment tests for palette geometry and evidence, no GPU or artwork needed."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from mip.moss_colour_regions import constraints


class AppearanceMaskTest(unittest.TestCase):
    def setUp(self):
        self.gray=np.full((203,199),248,np.uint8)
        self.gray[:80]=92
        self.gray[:,0]=0
        self.mask=np.ones_like(self.gray)
        self.mask[:,0:18]=0
        self.entry=dict(key=1,material='cloth',pixels=int(self.mask.sum()),light=96,shade_light=61,
                        ab=[0.,0.],shade=[6.,1.],score=.76,supporting=['a','b','c'])

    def test_white_clothing_does_not_inherit_colour_from_its_own_shadows(self):
        a,b=constraints(self.gray,self.mask,[self.entry])
        self.assertEqual(a[1]['part'],'light')
        self.assertEqual(a[1]['ab'],[0.,0.])
        self.assertEqual(b[1]['part'],'shadow')
        self.assertEqual(b[1]['ab'],[6.,1.])
        self.assertTrue(np.all(self.gray[b[0]]==92))
        self.assertTrue(np.array_equal(a[0]|b[0],self.mask>0))
        self.assertFalse((a[0]&b[0]).any())

    def test_no_invented_boundary(self):
        self.gray.fill(206)
        rows=constraints(self.gray,self.mask,[self.entry])
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0][1]['part'],'all')
        self.assertTrue(np.array_equal(rows[0][0],self.mask>0))

    def test_reject_ambiguous_evidence(self):
        for changes in (dict(material='hair'),dict(material='hair',light=61,supporting=['a','b']),
                        dict(material='skin',ab=[-8,6]),dict(supporting=['a','a']),dict(score=.25)):
            self.assertEqual(constraints(self.gray,self.mask,[dict(self.entry,**changes)]),[])
        for changes in (dict(pixels=55),dict(ab=[-40.,4.]),dict(shade=[1.,np.nan]),dict(material='other')):
            self.assertRaises(ValueError,constraints,self.gray,self.mask,[dict(self.entry,**changes)])
        self.assertRaises(ValueError,constraints,self.gray,self.mask,[self.entry,self.entry])
        self.assertRaises(ValueError,constraints,self.gray[:-1],self.mask,[self.entry])

    def test_small_marks_are_not_colour_anchors(self):
        self.mask.fill(0)
        self.mask[::5,:]=1
        self.entry['pixels']=int(self.mask.sum())
        self.assertEqual(constraints(self.gray,self.mask,[self.entry]),[])


if __name__=='__main__':
    unittest.main()
