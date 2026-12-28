"""No artwork, external models or GPU required."""
import copy
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from mip import cloth_complexion as method,cloth_colour
from mip.runtime import fingerprint
import moss_author_complexion as learn
import moss_book_complexion as launch


def data():
    return [[dict(c=14.,h=32.,pixels=130)for _ in method.LEVELS]for _ in range(7)]


def example():
    return (np.full((144,160),184,np.uint8),np.full((144,160,3),(227,156,194),np.uint8),
            np.broadcast_to(np.float32([0,.9,0,0]),(12,11,4)).copy(),
            np.zeros((144,160),bool),method.fit(data()),np.ones((39,48),np.uint16))


class Measurements(unittest.TestCase):
    def test_equal_page_votes(self):
        rows=data()
        for v in rows[0]:
            v.update(c=28,h=59,pixels=999999)
        for j in (2,3):
            rows[j][0]=None
        fitted=method.fit(rows)
        self.assertEqual(fitted['curve'][0],[14.,32.])
        self.assertEqual(fitted['votes'][0],5)
        rows[4][0]=None
        with self.assertRaises(ValueError):
            method.fit(rows)

    def test_validate(self):
        p=method.fit(data())
        for new in ((4,67),(18,73),(float('nan'),22),(30,14),(24,-30)):
            q=copy.deepcopy(p)
            q['curve'][3]=list(new)
            with self.assertRaises(ValueError):
                method.validate(q)
        p['votes'][-1]=8
        with self.assertRaises(ValueError):
            method.validate(p)

    def test_scope_and_integrity(self):
        card=dict(adapter='a',head='h',source='s',study='b',train=list('abcdefg'))
        doc={k:v for k,v in card.items() if k!='train'}
        doc.update(schema=learn.VERSION,role='style-observation',training=fingerprint(card['train']),
                   profile=method.fit(data()))
        doc['signature']=fingerprint(doc)
        self.assertEqual(learn.verify(doc,card),doc['profile'])
        for key in ('adapter','source','study','head','train'):
            with self.assertRaises(ValueError):
                learn.verify(doc,{**card,key:'alt'})
        doc['profile']['curve'][0][0]=14.3
        with self.assertRaises(ValueError):
            learn.verify(doc,card)

    def test_immutable_profile_choice(self):
        with patch.object(Path,'is_file',return_value=True):
            self.assertTrue(launch.available(SimpleNamespace(),ROOT/'adapter'))
            self.assertFalse(launch.available(SimpleNamespace(preserve_skin=True),ROOT/'adapter'))
        with patch.object(Path,'is_file',return_value=False):
            self.assertFalse(launch.available(SimpleNamespace(),ROOT/'adapter'))


class Gates(unittest.TestCase):
    def test_non_destructive_and_identical_shapes(self):
        gray,rgb,grid,exclude,curve,owner=example()
        rgb[:]=(217,149,164)
        exclude[:,:20]=True
        gray[60,:]=0
        old=rgb.copy()
        after,mask,proof=method.apply(gray,rgb,grid,exclude,curve,owner)
        self.assertGreater(mask.sum(),500)
        self.assertTrue(np.array_equal(rgb,old))
        self.assertTrue(np.array_equal(np.any(after!=old,2),mask))
        self.assertFalse(mask[60].any())
        self.assertFalse(mask[exclude].any())
        self.assertEqual(proof['pixels'],int(mask.sum()))
        self.assertLessEqual(proof['max_light'],.58)
        self.assertLessEqual(proof['max_colour'],9.)
        self.assertLessEqual(float(np.abs(cloth_colour.linear_lab(after)[:,:,0]-
                                          cloth_colour.linear_lab(rgb)[:,:,0]).max()),.58)

    def test_no_colour_invention(self):
        for value in ((255,255,255),(127,127,127),(0,0,0),(13,42,243),(162,15,53)):
            args=example()
            args[1][:]=value
            after,mask,proof=method.apply(*args)
            self.assertTrue(np.array_equal(after,args[1]))
            self.assertFalse(mask.any())

    def test_no_lone_object_and_no_owner_transfer(self):
        gray,rgb,grid,exclude,curve,owner=example()
        rgb[:]=(217,149,164)
        owner.fill(0)
        after,mask,_=method.apply(gray,rgb,grid,exclude,curve,owner)
        self.assertFalse(mask.any())
        owner[:,:24]=1
        after,mask,_=method.apply(gray,rgb,grid,exclude,curve,owner)
        self.assertTrue(mask.any())
        self.assertFalse(mask[:,80:].any())
        grid[:]=[0.,0.,0.,.9]
        self.assertFalse(method.apply(gray,rgb,grid,exclude,curve,owner)[1].any())

    def test_bright_cell_requires_whole_enclosure(self):
        gray,_,grid,exclude,*_=example()
        gray[:]=255
        self.assertFalse(method.support(gray,grid,exclude)[0].any())
        gray[25:60,45:90]=0
        gray[28:57,48:87]=255
        weight,allowed=method.support(gray,grid,exclude)
        self.assertTrue(allowed[42,67])
        self.assertGreater(weight[42,67],.55)
        self.assertFalse(weight[5,5])

    def test_prior_corrections_and_face_veto(self):
        y=np.zeros((100,127),np.uint8)
        label,region,paper,old=[y.copy() for _ in range(4)]
        label[5]=2
        label[9]=3
        label[11]=1
        region[10]=8
        paper[15]=255
        old[18]=7
        tile=dict(rect=[40,40,90,90],head=[45,47,83,83])
        parts=np.ones((4,50,50),np.uint8)
        parts[:2,20,20]=3
        stop=launch.guards(y,label,region,[(tile,parts)],paper,old)
        self.assertTrue(stop[[5,9,10,15,18]].all())
        self.assertFalse(stop[11].any())
        self.assertTrue(stop[60,60])
        self.assertFalse(stop[70,70])

    def test_nonfinite_or_mismatched_map(self):
        y,rgb,grid,exclude,curve,owner=example()
        with self.assertRaises(ValueError):
            method.apply(y,rgb,grid,exclude[:10],curve,owner)
        grid[0,0,0]=np.inf
        with self.assertRaises(ValueError):
            method.apply(y,rgb,grid,exclude,curve,owner)


if __name__=='__main__':
    unittest.main()
