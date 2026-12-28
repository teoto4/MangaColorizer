"""Independent checks for detached-object diagnosis and reference retrieval, no user files."""
from pathlib import Path
import sys
import unittest
import numpy as np
import cv2

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip import cloth_adjust as paint,cloth_atmosphere as space
from moss_item_palette import provenance


def bank(name,ab=(-6,3),strength=.30):
    return dict(id=name,lab=[70,*ab],score=strength,support=25,spread=3.,fraction=.31,
                chroma=[4,8,11],gap=2)


class Surround(unittest.TestCase):
    def test_two_independent_passes_on_same_pair(self):
        a,b,c=map(bank,'abc')
        self.assertEqual(space.consensus([a,b],[b,a])['sources'],['a','b'])
        for full,crop in [([a],[a,b]),([a,b],[a,c]),([a,b,c],[a,b]),([a,a],[a,b]),
                          ([a,bank('b',(6,-4))],[a,b]),([a,b],[a,dict(b,gap=12)]),
                          ([a,b],[a,dict(b,spread=9)]),([a,b],[a,dict(b,fraction=.06)])]:
            self.assertIsNone(space.consensus(full,crop))

    def test_no_self_retrieval_or_foreign_book(self):
        query=dict(id='a',book='x',active=np.zeros((4,4),bool))
        ref=dict(id='b',book='x',colour=np.zeros((4,4,3)))
        self.assertEqual(space.compare(query,[ref]),[])
        for refs in [[ref,ref],[dict(ref,id='a')],[dict(ref,book='other')],[dict(query,id='c')]]:
            with self.assertRaises(ValueError):
                space.compare(query,refs)
        with self.assertRaises(ValueError):
            space.compare(dict(query,colour=0),[ref])

    def test_no_paint_on_paper_or_people(self):
        g=np.full((212,212),247,np.uint8)
        f=np.zeros((212,212,4),'f')
        f[:,:,0]=1
        danger=np.zeros_like(g,bool)
        danger[40:180,30:180]=True
        fine=np.zeros_like(g,bool)
        fine[25:31,26:73]=True
        self.assertFalse(space.surround(g,f,f,danger,fine).any())
        g=np.random.default_rng(42).integers(135,215,g.shape,dtype='uint8')
        region=space.surround(g,f,f,danger,fine)
        self.assertTrue(region.any())
        self.assertFalse((region&(danger|fine)).any())

    def test_atmosphere_only_changes_supported_interiors(self):
        rgb=np.full((76,76,3),[151,133,173],np.uint8)
        first=bank('a')
        second=bank('b')
        palette=space.consensus([first,second],[second,first])
        mask=np.zeros(rgb.shape[:2],bool)
        mask[:5]=True
        self.assertEqual(space.atmosphere(rgb,mask,palette)[1]['pixels'],0)
        mask[6:68,16:65]=True
        out,report=space.atmosphere(rgb,mask,palette)
        self.assertGreater(report['pixels'],1000)
        self.assertTrue(np.array_equal(out[~mask],rgb[~mask]))
        with self.assertRaises(ValueError):
            space.atmosphere(rgb,mask,dict(palette,sources=['one','one']))


class Material(unittest.TestCase):
    def test_only_one_surrounded_light_gap(self):
        gray=np.full((120,120),242,'uint8')
        ring=np.zeros_like(gray)
        cv2.circle(ring,(56,56),26,1,6)
        ring=ring>0
        yy,xx=np.mgrid[:120,:120]
        surrounded=(yy-56)**2+(xx-56)**2>31**2
        hole=paint.aperture(gray,ring,surrounded)
        self.assertTrue(hole[56,56])
        self.assertFalse((hole&ring).any())
        self.assertFalse(paint.aperture(gray,ring,np.zeros_like(ring)).any())
        self.assertFalse(paint.aperture(gray//2,ring,surrounded).any())
        ring[53:64,:42]=False
        self.assertFalse(paint.aperture(gray,ring,surrounded).any())

    def test_material_acts_only_on_supported_object_and_preserves_ink(self):
        gray=np.full((192,192),190,np.uint8)
        gray[38:50,33:160]=3
        gray[83:92,36:153]=8
        mask=np.zeros_like(gray,bool)
        mask[9:152,20:170]=True
        rgb=np.repeat(gray[:,:,None],3,axis=2)
        obs=dict(loose=True,key=1,material='cloth',pixels=int(mask.sum()),ab=[-7,4],shade=[-3,3],
                 light=71,shade_light=61,supporting=['a','b'],reference='a',track=2,similarity=.79,sam_iou=.92)
        result,labels,report=paint.adjust(gray,rgb,mask,np.zeros_like(mask),obs)
        self.assertGreater(report['pixels'],600)
        self.assertTrue((labels[~mask]==0).all())
        self.assertTrue((result[~mask]==rgb[~mask]).all())
        self.assertTrue((result[gray<28]==rgb[gray<28]).all())
        for conflict in [dict(obs,supporting=['a']),dict(obs,sam_iou=.76),dict(obs,track=0)]:
            out,_,report=paint.adjust(gray,rgb,mask,np.zeros_like(mask),conflict)
            self.assertTrue(np.array_equal(out,rgb))
            self.assertEqual(report['pixels'],0)
        with self.assertRaises(ValueError):
            paint.adjust(gray,rgb,mask,mask,obs)
        with self.assertRaises(ValueError):
            paint.item(gray,rgb,mask,dict(obs,material='hair'))

    def test_do_not_dull_warm_metal(self):
        region=np.ones((54,50),bool)
        warm=np.full((*region.shape,3),[210,148,34],np.uint8)
        self.assertTrue(np.array_equal(warm,paint.neutral_metal(warm,region)[0]))
        pink=np.full_like(warm,[198,89,181])
        self.assertGreater(paint.neutral_metal(pink,region)[1]['pixels'],200)

    def test_never_let_holdout_choose_itself(self):
        def source(k):
            return dict(file=k,sha256=k)
        universe=dict(split=dict(train=[source('a'),source('b')],validation=[source('v')],
                                 test=[source('f')],evaluation=[]))
        row=dict(source=source('f'),group='test',cue=False)
        valid=dict(supporting=['a','b'],reference='a')
        provenance(universe,row,valid)
        for alternate in [dict(row,source=source('v')),dict(row,source=source('a')),
                          dict(row,group='train'),dict(row,cue=True)]:
            with self.assertRaises(ValueError):
                provenance(universe,alternate,valid)
        for invalid in [dict(valid,supporting=['a','a']),dict(valid,reference='v'),
                        dict(valid,supporting=['a','f'])]:
            with self.assertRaises(ValueError):
                provenance(universe,row,invalid)


if __name__=='__main__':
    unittest.main()
