"""Synthetic tests for the local print palette. No user library, model or GPU required."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip import cloth_focus as focus,cloth_pigment as pg,ink_locator as loc,cloth_accents as accents,moss_light
from moss_complexion_review import edges
from moss_book_pigment import Palette
import moss_author_pigment as study


def drawing():
    tokens=np.zeros((4,5,768),'f')
    tokens[:,:,0]=1.
    scores=np.zeros((4,5,4),'f')
    scores[:,:,1]=.9
    img=np.full((160,180,3),(214,148,136),'u1')
    return img,tokens,scores


def library(n=4):
    return pg.assemble([pg.observe(*drawing())for _ in range(n)])


class PigmentTest(unittest.TestCase):
    def test_one_page_one_vote(self):
        im,t,s=drawing()
        bank=library()
        np.testing.assert_array_equal(np.diff(bank['cuts']),20)
        field=pg.neighbours(bank,t)
        self.assertEqual(field.shape,(4,5,len(pg.LEVELS),4))
        self.assertGreater(field[:,:,:,3].max(),.7)
        t[:,:,:2]=[0,1]
        self.assertEqual(pg.neighbours(bank,t)[:,:,:,3].max(),0.)
        t[:]=0
        with self.assertRaises(ValueError):
            pg.neighbours(bank,t)

    def test_reject_broken_profile(self):
        with self.assertRaises(ValueError):
            library(3)
        bank=library()
        bank['vectors'][1,3]=np.nan
        with self.assertRaises(ValueError):
            pg.validate(bank)
        bank=library()
        bank['cuts'][1]=bank['cuts'][2]
        with self.assertRaises(ValueError):
            pg.validate(bank)

    def test_verified_local_store(self):
        data=library()
        card={name:'0'*64 for name in study.study.KEYS}
        card['train']=[str(n)*64 for n in range(4)]
        rows=[dict(source=s)for s in card['train']]
        with TemporaryDirectory()as root:
            dest=Path(root)/'private'
            first=study.install(dest,data,card,rows)
            self.assertEqual(first,study.install(dest,data,card,rows))
            with self.assertRaises(ValueError):
                study.load(dest,dict(card,head='2'*64))
            with (dest/'library.npz').open('ab') as file:
                file.write(b'!')
            with self.assertRaises(ValueError):
                study.load(dest,card)

    def test_solo_mirror_and_protected_box(self):
        gray=np.full((90,120),150,'u1')
        hit=loc.Witness(2,.8,(15,30,40,58))
        flip=loc.Witness(2,.75,(80,30,105,58))
        one=lambda im,side:[hit]if im.strides[1]>0 and side==640 else []
        two=lambda im,side:([hit]if im.strides[1]>0 else [flip]) if side==640 else []
        none=lambda im,side:[]
        self.assertEqual(focus.locate_parts(gray,one,none),[])
        extra=focus.locate_parts(gray,one,none,lambda im,side:[hit])
        self.assertTrue(extra[0]['additional'])
        active=focus.locate_parts(gray,two,none)
        self.assertEqual(active[0]['votes'],2)
        mask=focus.weights(gray.shape,active)
        self.assertGreater(mask[42,29],.9)
        self.assertEqual(mask[30,15],0.)
        self.assertEqual(mask[:,80:].max(),0.)
        blocked=focus.locate_parts(gray,two,lambda im,side:[hit])
        self.assertEqual(focus.weights(gray.shape,blocked).max(),0.)

    def test_shadow_needs_skin_and_focus_and_warm_neighbour(self):
        gray=np.full((240,280),160,'u1')
        lab=np.full(gray.shape+(3,),[62,15,7],'f')
        scores=np.full(gray.shape+(4,),[.05,.8,0,.03],'f')
        active=np.zeros(gray.shape,'f')
        dark=np.s_[101:139,120:160]
        lab[dark]=[27,16,-14]
        cv2.rectangle(gray,(119,100),(160,139),0,3)
        block=gray<18
        self.assertFalse(focus.shadow(gray,lab,scores,active,block).any())
        active[dark]=1
        self.assertGreater(focus.shadow(gray,lab,scores,active,block)[115,136],.9)
        self.assertFalse(focus.shadow(gray,lab,scores[:,:,[0,3,2,1]],active,block).any())
        lab[:,:,2]=-12
        self.assertFalse(focus.shadow(gray,lab,scores,active,block).any())

    def test_requires_matching_class_on_two_different_prints(self):
        image,t,s=drawing()
        hit=dict(box=[50,64,100,103],skip='',category=2,peak=.76,votes=3)
        first=accents.examples(image,t,[hit],'print-1')
        self.assertEqual(len(first),1)
        wrong=dict(first[0],source='print-2',category=1)
        samples=first+first+[wrong]
        rejected=accents.assign(image.shape[:2],t,[hit],samples)
        self.assertEqual(rejected[0]['skip'],'weak-print-match')
        self.assertFalse(accents.fields(image.shape[:2],rejected)[0].any())
        samples.append(dict(first[0],source='print-2'))
        found=accents.assign(image.shape[:2],t,[hit],samples)
        layer,target=accents.fields(image.shape[:2],found)
        self.assertEqual(len(found[0]['matches']),2)
        self.assertTrue(layer[80,75]>.9 and target[80,75]>10)
        alternate=t.copy()
        alternate[:,:,:2]=[0,1]
        self.assertTrue(accents.assign(image.shape[:2],alternate,[hit],samples)[0]['skip'])
        with self.assertRaises(ValueError):
            accents.validate(samples,dict(train=['print-1']))

    def test_ink_text_light_and_neutral(self):
        image,t,s=drawing()
        image[:]=[196,169,160]
        image[:34]=[155]*3
        gray=np.full(image.shape[:2],155,'u1')
        gray[38:41]=12
        gray[60:65]=252
        block=np.zeros_like(gray,bool)
        block[65:91]=True
        engine=object.__new__(Palette)
        engine.model=library()
        field=pg.neighbours(engine.model,t)
        signal=np.ones(gray.shape,'f'),np.full(gray.shape,32,'f')
        out,mask,stats=engine.apply(gray,image,image,s,block,field,signal)
        self.assertGreater(stats['pixels'],100)
        self.assertEqual(stats['pixels'],int((mask>0).sum()))
        self.assertFalse(mask[block|(gray<19)|(gray>=248)].any())
        self.assertFalse(mask[:34].any())
        self.assertEqual(edges(image,out),0)
        np.testing.assert_array_equal(moss_light.luma(image),moss_light.luma(out))
        with self.assertRaises(ValueError):
            engine.apply(gray,image,image[:-1],s,block,field,gray)
        # Entirely protected scans and white pages must never gain colour.
        clean=np.ones_like(block)
        restored=engine.apply(gray,image,image,s,clean,field,signal)[0]
        np.testing.assert_array_equal(restored,image)


if __name__=='__main__':
    unittest.main()
