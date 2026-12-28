"""Small independent checks for readout training, held-out scans and decision boundaries."""
import copy
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from mip import material_scales as ms,material_review as review


class MaterialSamples(unittest.TestCase):
    def setUp(self):
        self.items=[dict(id=str(n),group=g,source=dict(sha256=str(99+n)),
            marks=[[j*4,5,label,0] for j,label in enumerate((0,1,3,10))])
            for n,g in enumerate(('train','val','test','transfer'))]

    def test_patch_does_not_change_archive(self):
        originals=copy.deepcopy(self.items)
        points,groups,mask,proof=ms.reviewed(self.items,{'0':{'1':'hair crown','3':'drop unclear'}})
        self.assertEqual(self.items,originals)
        self.assertEqual(int(mask.sum()),3)
        self.assertEqual(int(points[1,3]),2)
        self.assertEqual(proof[0]['old'],'skin')
        self.assertEqual(proof[1]['new'],'drop')
        self.assertFalse(mask[groups!='train'].any())

    def test_immutable_held_out(self):
        for i in ('1','2','3','4'):
            with self.assertRaises(ValueError):
                ms.reviewed(self.items,{i:{'0':'skin hand'}})

    def test_ambiguous_patch(self):
        for key in ('-1','4','00','2.3',''):
            with self.assertRaises(ValueError):
                ms.reviewed(self.items,{'0':{key:'drop bad'}})
        for action in ('other same','skin','invalid class'):
            with self.assertRaises(ValueError):
                ms.reviewed(self.items,{'0':{'0':action}})

    def test_same_scan_twice(self):
        dup=copy.deepcopy(self.items)
        dup[2]['source']=dup[0]['source']
        with self.assertRaises(ValueError):
            ms.reviewed(dup,{})

    def test_holdout_has_no_effect_on_head(self):
        points,groups,mask,_=ms.reviewed(self.items,{})
        x=np.tile(np.eye(4,768,dtype='f'),(4,1))
        obs={a+'_'+k:x for a in ms.ARCHIVE_KEYS for k in ms.LAYER_KEYS}
        first=ms.fit(points,mask,obs)
        points[~mask,3]=3
        x[~mask]=17
        second=ms.fit(points,mask,obs)
        for k in first:
            self.assertTrue(np.array_equal(first[k],second[k]))

    def test_normalization_required(self):
        pts,_,mask,_=ms.reviewed(self.items,{})
        obs={a+'_'+k:np.ones((len(mask),768),'f') for a in ms.ARCHIVE_KEYS for k in ms.LAYER_KEYS}
        with self.assertRaises(ValueError):
            ms.fit(pts,mask,obs)


class MaterialGeometry(unittest.TestCase):
    def test_overlap_includes_corners_and_seams(self):
        for w,h in ((1000,799),(437,499),(381,899),(799,801)):
            a,b=round(w*.63),round(h*.63)
            x,y=np.meshgrid(np.arange(w)+.5,np.arange(h)+.5)
            totals=np.zeros_like(x)
            for u in (0,w-a):
                for v in (0,h-b):
                    s=ms.weight_xy(x,y,(w,h),(u,v,u+a,v+b))
                    self.assertFalse(((s>0)&((x<u)|(x>u+a)|(y<v)|(y>v+b))).any())
                    totals+=s
            np.testing.assert_allclose(totals,1.,atol=1.e-6)

    def test_sampling_matches_grid_centres(self):
        fields=np.arange(3*7*4,dtype='f').reshape(3,7,4)
        xy=np.array([[0,0],[6,2],[5,1]])
        vals=ms.sample(fields,xy,[7,3])
        np.testing.assert_equal(vals,fields[xy[:,1],xy[:,0]])
        expected=fields[1,2:4].mean(0)
        np.testing.assert_allclose(ms.sample(fields,np.array([[5,1]]),[14,3])[0],
                                   fields[1,2]*.75+fields[1,3]*.25)
        np.testing.assert_allclose(ms.sample(fields,np.array([[2.5,1.]]),[7,3])[0],expected)
        with self.assertRaises(ValueError):
            ms.sample(fields,np.array([[-1,0]]),[7,3])

    def test_unrelated_or_weak_changes_are_forbidden(self):
        old=np.eye(4,dtype='f')[[0,1,2,3,1,3]]
        new=np.eye(4,dtype='f')[[1,2,1,1,3,1]]
        new[-1]*=.08
        self.assertEqual(review.evidence(old,new).tolist(),[0,0,0,1,3,0])
        outcome=review.policy(np.array([0,2,1,0,3,3]),old,new)
        self.assertEqual(outcome,dict(changes=2,lost=0,fixed=1,unknown=1))
        limited=review.protected(old,new)
        self.assertTrue(np.array_equal(old[[0,1,2,5]],limited[[0,1,2,5]]))

    def test_primary_scores_and_pixels_unchanged(self):
        g=np.full((204,351),190,dtype='uint8')
        g[30:178,60:200]=146
        g[30:178,200:202]=0
        base=np.zeros((8,11,4),dtype='f')
        base[...,1]=.9
        local=np.zeros((9,12,4),dtype='f')
        local[...,3]=.4
        orig=[a.copy() for a in (g,base,local)]
        s,t,ids,stats=review.preview(g,base,local)
        self.assertEqual(s.shape,g.shape+(4,))
        self.assertEqual(t.shape,s.shape)
        self.assertEqual(int(review.evidence(s,t).sum()),0)
        for x,y in zip(orig,(g,base,local)):
            np.testing.assert_array_equal(x,y)

    def test_invalid_source_rejected(self):
        grid=np.zeros((9,12,4),dtype='f')
        g=np.ones((20,40),dtype='uint8')
        with self.assertRaises(ValueError):
            review.preview(g.astype('f'),grid,grid)
        grid[1,0]=np.inf
        with self.assertRaises(ValueError):
            review.preview(g,grid,grid)


if __name__=='__main__':
    unittest.main()
