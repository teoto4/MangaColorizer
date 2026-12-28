from pathlib import Path
import sys
import unittest
import copy
import numpy as np
import cv2

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip import cloth_ornaments as dec
from moss_book_ornaments import Ornaments


def sample(index,colour=None,pattern='round',shiny=False):
    gray=np.full((640,640),6,'u1')
    if pattern=='round':
        cv2.ellipse(gray,(350,249),(32,30),12,0,360,144,6)
    else:
        cv2.rectangle(gray,(303,334),(369,386),155,6)
    rgb=np.repeat(gray[...,None],3,axis=2)
    if colour is not None:
        rgb[gray>=100]=colour
        if shiny:
            y,x=np.where(gray>=100)
            rgb[y[:61],x[:61]]=240
    tokens=np.ones((20,20,16),'f')*.25
    row=dict(position=index,book='set',sha256=str(index))
    items=list(dec.extract(index,row,gray,rgb,tokens,dec.ridges(gray)))
    return gray,rgb,items


def example(shine=False,pattern='round'):
    left=sample(3,(206,151,115),pattern,shine)[2][0]
    gray,rgb,[target]=sample(4,None,pattern)
    right=sample(5,(202,148,106),pattern,shine)[2][0]
    return gray,rgb,left,target,right


class Repeats(unittest.TestCase):
    def test_round_and_rectangular_from_monoscan(self):
        for style in ('round','square'):
            g,c,a,t,b=example(False,style)
            rows=dec.plan([a,b,t])
            self.assertEqual(list(rows),[4])
            empty=np.zeros_like(g)
            out,m,notes=dec.apply(c,empty,empty,rows[4])
            self.assertTrue(np.all(out[m>0,0]>out[m>0,2]))
            self.assertGreater((m>0).sum(),1200)
            self.assertLess(notes[0]['lightness'],.5)
            self.assertTrue(np.array_equal(out[m==0],c[m==0]))
            self.assertFalse((m[g<50]>0).any())
            self.assertTrue(np.array_equal(c[:,:,0],g))
            self.assertFalse(empty.any())

    def test_ink_text_and_paper(self):
        g,c,a,t,b=example()
        p=np.zeros_like(g)
        p[:,345:351]=1
        edited=np.zeros_like(g)
        edited[240:248]=8
        out,m,n=dec.apply(c,edited,p,dec.plan([a,t,b])[4])
        self.assertTrue(n)
        self.assertTrue(np.array_equal(m[edited!=0],edited[edited!=0]))
        self.assertFalse(np.any(out[(edited>0)|(p>0)]!=c[(edited>0)|(p>0)]))
        out,m,n=dec.apply(c,edited,np.ones_like(p),dec.plan([a,t,b])[4])
        self.assertFalse(n)
        self.assertTrue(np.array_equal(out,c))

    def test_disagreeing_colours_and_reused_scan(self):
        g,c,a,t,b=example()
        self.assertEqual(dec.plan([a,t]),{})
        self.assertEqual(dec.plan([a,t,a]),{})
        for change in (dict(book='another'),dict(position=12),dict(position=4),
                       dict(sha256=a.row['sha256']),dict(sha256=t.row['sha256'])):
            other=copy.deepcopy(b)
            other.row.update(change)
            self.assertEqual(dec.plan([a,t,other]),{})
        b.lab[1:]*=-1
        self.assertFalse(dec.plan([a,t,b]))

    def test_no_colour_override(self):
        g,rgb,a,t,b=example()
        self.assertEqual(dec.plan([a,b,sample(4,(200,149,100))[2][0]]),{})
        self.assertFalse(sample(1,(156,146,147))[2])

    def test_no_false_match_by_colour_or_shape(self):
        g,rgb,a,t,b=example()
        square=sample(4,None,'square')[2][0]
        self.assertFalse(dec.plan([a,square,b]))
        b.keys=-a.keys
        self.assertFalse(dec.plan([a,t,b]))

    def test_shiny_only_with_two_sources(self):
        g,c,a,t,b=example(True)
        empty=np.zeros_like(g)
        cases=dec.plan([a,t,b])[4]
        flat,_,note=dec.apply(c,empty,empty,cases)
        self.assertFalse(note[0]['sheen'])
        out,m,note=dec.apply(c,empty,empty,cases,True)
        self.assertTrue(note[0]['sheen'])
        self.assertGreater(note[0]['highlights'],5)
        self.assertLess(note[0]['lightness'],40.)
        self.assertFalse(np.any(m[g<60]))
        self.assertFalse(np.array_equal(flat,out))
        b.reflection['direction']=[-v for v in a.reflection['direction']]
        self.assertTrue(np.array_equal(flat,dec.apply(c,empty,empty,cases,True)[0]))
        b.reflection=None
        self.assertTrue(np.array_equal(flat,dec.apply(c,empty,empty,cases,True)[0]))

    def test_do_not_extend_to_plain_voids(self):
        for val in (0,15,140,252):
            self.assertFalse(list(dec.ridges(np.full((960,640),val,'u1'))))
        g=np.full((640,640),5,'u1')
        cv2.ellipse(g,(350,249),(32,30),12,0,320,144,6)
        self.assertFalse(list(dec.ridges(g)))

    def test_cached_explanation_and_pixels_need_agreement(self):
        g,c,a,t,b=example(True)
        obj=Ornaments.__new__(Ornaments)
        obj.cases=dec.plan([a,t,b])
        obj.shiny=True
        blank=np.zeros_like(g)
        out,m,proof=obj.apply(4,c,blank,blank)
        obj.verify(4,c,out,m,proof,blank)
        damaged=out.copy()
        damaged[m==13]=0
        with self.assertRaises((ValueError,RuntimeError)):
            obj.verify(4,c,damaged,m,proof,blank)
        invalid=copy.deepcopy(proof)
        invalid['items'][0]['donors'][0]['index']=9
        with self.assertRaises((ValueError,RuntimeError)):
            obj.verify(4,c,out,m,invalid,blank)
        with self.assertRaises((ValueError,RuntimeError)):
            obj.verify(4,c,out,m,proof,np.ones_like(g))
        with self.assertRaises((ValueError,RuntimeError)):
            obj.verify(41,c,out,m,proof,blank)

    def test_no_evidence_or_requested_preservation(self):
        from types import SimpleNamespace
        self.assertFalse(Ornaments(SimpleNamespace(),{2:None,3:None}).cases)
        obj=Ornaments(SimpleNamespace(preserve_ornaments=True),{2:None,3:None,4:None})
        self.assertFalse(obj.cases)


if __name__=='__main__':
    unittest.main()
