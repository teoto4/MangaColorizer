"""Synthetic tests for the unattended cover route. No actual user titles are required."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from mip import cloth_cover as c


class Frontispiece(unittest.TestCase):
    def setUp(self):
        random=np.random.default_rng(124)
        self.a=random.integers(10,249,size=(184,144),dtype=np.uint8)
        self.b=(self.a*.55+76).astype(np.uint8)
        self.t=random.normal(size=(11,9,16)).astype('f')
        self.t/=np.linalg.norm(self.t,axis=2,keepdims=True)
        self.white=np.full_like(self.a,247)
        self.own=np.full_like(self.a,1)
        self.state={1:dict(mode='cloth',track=17,strong=8,hair_proposal=31,
                           support=[[1,4],[9,1]])}
        self.proof=dict(track=17,tones={'cloth':{'ab':[-2,-10]},'lining':{'ab':[1,1]},
                                       'hair':{'ab':[2,-16]}})

    def test_require_both_geometry_and_content(self):
        self.assertTrue(c.likeness(self.a,self.b,self.t,self.t))
        for g,v in [(self.white,self.t),(self.a[:-1],self.t),(255-self.b,self.t),(self.b,-self.t)]:
            self.assertIsNone(c.likeness(self.a,g,self.t,v))

    def test_no_implicit_identity(self):
        both=[dict(page=0,score=.9,figure=0),dict(page=1,score=.95,figure=3)]
        dist=np.full((4,2,2),.016)
        link={(1,3):dict(track=14,votes=[[2,1],[4,2]])}
        self.assertEqual(c.resolve((0,1),both,dist,link)['track'],14)
        self.assertIsNone(c.resolve((0,1),both,dist,{}))
        self.assertIsNone(c.resolve((0,1),both,dist*4,link))
        self.assertIsNone(c.resolve((0,1),both+both[:1],dist,link))
        link[1,3]['votes']=[[2,1],[2,3]]
        self.assertIsNone(c.resolve((0,1),both,dist,link))

    def test_tinted_cover_not_title(self):
        rgb=np.empty(self.a.shape+(3,),np.uint8)
        rgb[:]=[34,47,78]
        rgb[50:85,:]=[242,230,14]
        grid=np.zeros((8,8,4),'f')
        grid[:,:,3]=2.
        sample=c.swatches(rgb,grid,grid,self.own,1)
        self.assertLess(sample['cloth']['ab'][1],-6)
        other=np.roll(grid,1,axis=-1)
        self.assertFalse(c.swatches(rgb,grid,other,self.own,1))
        self.assertRaises(ValueError,c.swatches,np.stack([self.a]*3,-1),grid,grid,self.own,1)

    def test_do_not_dress_or_undress(self):
        base=self.white.copy()
        base[:102]=122
        cloth=np.full_like(base,3)
        def run(g=base,s=self.state,mask=cloth,score=.62):
            return c.visible_palette(g,self.own,mask,s,self.proof,{1:score})
        parts=run()
        self.assertEqual({tag for _,_,tag,_ in parts},{'cloth','lining'})
        self.assertFalse((parts[0][0]&parts[1][0]).any())
        for test in (run(g=self.white),run(s={1:dict(self.state[1],mode='skin')}),
                     run(s={1:dict(self.state[1],track=12)}),run(mask=self.own),run(score=.48)):
            self.assertEqual(test,[])

    def test_ink_is_not_a_hair_mass(self):
        g=np.full_like(self.white,250)
        g[6::8]=0
        grid=np.zeros((8,8,4),'f')
        grid[:,:,2]=1.
        self.assertFalse(c.black_interiors(g,grid).any())
        g[30:102,20:110]=0
        result=c.black_interiors(g,grid)
        self.assertTrue(result[75,70])
        self.assertFalse(result[30,22])


if __name__=='__main__':
    unittest.main()
