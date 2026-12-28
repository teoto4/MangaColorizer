"""Material fitting, source-only decisions and held-out verification."""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip import wardrobe as w


class MaterialTests(unittest.TestCase):
    def test_exact_and_swapped(self):
        y=np.arange(4)
        scores=np.eye(4)
        report=w.quality(y,scores)
        self.assertEqual(report['swaps'],0)
        self.assertAlmostEqual(report['macro'],1.)
        self.assertEqual(w.quality(y,scores[[0,3,2,1]])['swaps'],2)
        self.assertEqual(w.quality(y,scores[[0,3,2,1]])['skin_cloth'],0)
        scores[0,0]=np.inf
        self.assertRaises(ValueError,w.quality,y,scores)

    def test_holdout_has_no_influence(self):
        items=[dict(group=g,marks=[[i,i,k,0] for i,k in enumerate(w.CLASSES)])
               for g in ('train','val','test','transfer')]
        points,groups=w.flatten(items)
        x=np.tile(np.eye(4,dtype='f'),(4,1))
        f={k:x.copy() for k in ('d42_8','d70_8','m10','m22')}
        a,m=w.fit(points,groups,f)
        points[8:,3]=0
        for feat in f.values():
            feat[8:]=-50
        b,n=w.fit(points,groups,f)
        self.assertEqual(m,n)
        for k in a:
            self.assertTrue(np.array_equal(a[k],b[k]))
        self.assertTrue(np.all(w.predict(f,a)[:4].argmax(1)==np.arange(4)))
        self.assertRaises(ValueError,w.fit,points,groups,f,0)

    def test_scores_are_not_measurements(self):
        z=np.array([[0,0,0,0],[.2,-.25,0,.4]])
        votes=w.probabilities(z)
        self.assertTrue(np.allclose(votes.sum(-1),1.))
        self.assertTrue(np.allclose(votes[0],.25))
        self.assertTrue(np.allclose(w.confidence(z),[0,.2]))
        self.assertRaises(ValueError,w.probabilities,z,0)


if __name__=='__main__':
    unittest.main()
