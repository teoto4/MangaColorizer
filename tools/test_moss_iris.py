"""An eye colour needs two views of one character and two original ink cells, even with a strong cover."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from mip import cloth_iris as iris


def fixture():
    query=np.full((88,212),240,'u1')
    y,x=np.mgrid[:88,:88]
    disc=((x-44.)/21)**2+((y-44.)/14)**2
    glint=np.exp(-(((x-36.)/10)**2+((y-40.)/8)**2))
    loc=(202.+65*glint).clip(0,255).astype('u1')
    marks=np.zeros_like(query,bool)
    votes=np.zeros_like(query)
    found=[]
    for left in [0,122]:
        tile=np.s_[0:88,left:left+88]
        query[tile][disc<1.38]=0
        query[tile][disc<=1]=loc[disc<=1]
        marks[tile][disc>1]=True
        votes[tile][disc<=1.1]=4
        item=dict(tile=tile,core=disc<.6,score=np.exp(-disc*.75).astype('f'),centre=[left+44.,44.],
                  measured=True,peak=.76)
        found.append((item,dict(item)))
    rgb=np.repeat(query[:,:,None],3,axis=2)
    rgb[~marks]=[239,175,195]
    tone=dict(layers=[[18,18,8],[30,18,10],[65,-4,-1],[33,36,-16],[85,2,-2]])
    return query,rgb,marks,votes,(found,0.),tone


class Study(unittest.TestCase):
    def setUp(self):
        self.items=fixture()

    def test_strictly_inside_closed_regions(self):
        gray,rgb,blocked,_,_,_=self.items
        out,mask,proof=iris.render(*self.items)
        self.assertEqual(len(proof),2)
        self.assertFalse((mask&blocked).any())
        self.assertFalse((mask&(gray==0)).any())
        self.assertTrue(np.all(out[~mask]==rgb[~mask]))
        self.assertEqual(int(mask.sum()),sum(r['area'] for r in proof))
        self.assertGreater(np.ptp(out[mask,0]),60)

    def test_sclera_leak(self):
        self.items[0][42:50,:34]=244
        self.assertIsNone(iris.render(*self.items))

    def test_one_missing_eye_vetoes_both(self):
        self.items[3][:,120:]=0
        self.assertIsNone(iris.render(*self.items))

    def test_conflicting_parser_and_edits(self):
        self.items[2][47,38]=True
        self.assertIsNone(iris.render(*self.items))

    def test_no_glint_evidence(self):
        self.items[0][self.items[0]>0]=234
        self.assertIsNone(iris.render(*self.items))

    def test_no_palette_no_action(self):
        self.assertIsNone(iris.render(*self.items[:-1],None))

    def test_dark_or_detailed_iris_already_present(self):
        self.items[1][:,:122]=[35,32,89]
        self.assertIsNone(iris.render(*self.items))
        self.items[1][::3,:122]=[243,190,120]
        self.assertIsNone(iris.render(*self.items))

    def test_disagreeing_crop(self):
        bounds=self.items[4][0][0][1]
        bounds['tile']=np.s_[0:88,6:94]
        bounds['core']=np.roll(bounds['core'],9,axis=1)
        self.assertIsNone(iris.render(*self.items))

    def test_cover_needs_four_confirmations(self):
        self.items[4][0][0][0]['measured']=False
        self.assertIsNone(iris.palette(self.items[1],self.items[4]))

    def test_eye_count_and_slant(self):
        self.assertIsNone(iris.pair(dict(F=[{}],H=[{},{}]),(2,2)))
        def target(site,_,shape):
            return dict(centre=site,core=np.zeros((80,80),bool))
        views={'F':[([66,44],None),([181,42],None)],'H':[([64,46],None),([183,41],None)]}
        with patch.object(iris,'decode',side_effect=target):
            self.assertIsNotNone(iris.pair(views,(220,260)))
            views['H'][0][0][1]=30
            self.assertIsNone(iris.pair(views,(220,260)))
            views['H'][0][0][1]=145
            views['F'][0][0][1]=145
            self.assertIsNone(iris.pair(views,(220,260)))


if __name__=='__main__':
    unittest.main()
