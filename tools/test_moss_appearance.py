"""Colour retrieval counterexamples on synthetic, disjoint page identities."""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip import cloth_library as lib
from moss_cloth_constraints import freeze


def sample(a,b,sim=.9,l=80):
    return dict(vector=np.float32([sim,(1-sim**2)**.5]),gray=192,
                lab=np.float32([l,a,b]),shadow=np.float32([60,a+1,b+1]),spread=2.)


class Library(unittest.TestCase):
    def test_outlying_best_neighbour_does_not_override_two_refs(self):
        query=sample(0,0,1.)
        donors=[('a',sample(-5,5,.75)),('b',sample(-8,6,.78)),('c',sample(15,-13,.99))]
        result=lib.consensus(query,donors)
        self.assertEqual(result['ab'],[-6.5,5.5])
        self.assertEqual(set(result['supporting']),{'a','b'})
        self.assertEqual(result['shade'],[-5.5,6.5])
        self.assertIsNone(lib.consensus(query,[donors[0],donors[0]]))

    def test_two_incompatible_families_require_abstention(self):
        donors=[(str(j),sample(a,b)) for j,(a,b) in enumerate([(10,13),(11,12),(-7,1),(-7,2)])]
        self.assertIsNone(lib.consensus(sample(0,0,1.),donors))
        self.assertIsNone(lib.consensus(sample(0,0,1.),[]))

    def test_no_identity_in_another_volume(self):
        empty=dict(id='control',book='a',parts={})
        self.assertRaises(ValueError,lib.link,[dict(book='b',id='source')],empty,None,[])
        self.assertRaises(ValueError,lib.link,[empty],empty,None,[])

    def test_white_clothing_can_retain_a_coloured_shadow(self):
        rgb=np.full((256,256,3),255,'uint8')
        rgb[162:]=[181,142,146]
        gray=np.full((256,256),255,'uint8')
        gray[162:]=153
        owner=np.ones((64,64),'uint16')
        claims=np.zeros((30,30,4),'f')
        claims[:,:,3]=1
        context=lib.portrait(gray,owner,np.ones((30,30,5),'f'),claims,[dict(figure=1)],rgb)
        piece=context[(1,3)]
        self.assertGreater(piece['lab'][0],98)
        self.assertLess(float(np.linalg.norm(piece['lab'][1:])),1.)
        self.assertGreater(piece['shadow'][1],4.)

    def test_two_owners_do_not_share_pixels(self):
        k=np.full((160,160),3,'uint8')
        k[:13,:]=1
        owner=np.ones_like(k)
        owner[:,80:]=2
        palette={'skin':[dict(ab=[11,11])],'dark':[dict(ab=[2,-2])],
                 'light':[dict(ab=[-7,-11],n=100)]}
        track=dict(mode='cloth',garment_proposal=193,track=3,strong=15,
                   support=[[1,1],[2,1]])
        masks,regions=freeze(k,owner,{1:track,2:dict(mode='skin')},palette)
        self.assertEqual(len(regions),1)
        self.assertFalse(masks[:13].any())
        self.assertFalse(masks[:,80:].any())
        self.assertTrue(masks[13:,:80].all())
        _,regs=freeze(k,owner,{1:dict(track,support=[[1,1],[1,2]])},palette)
        self.assertEqual(regs,[])


if __name__=='__main__':
    unittest.main()
