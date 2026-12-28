"""Synthetic geometric and provenance tests for conditional author accents."""
from pathlib import Path
import copy
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
import cv2
from mip import cloth_hatching as h
from mip.runtime import fingerprint
import moss_author_hatching as study
import moss_book_complexion as sdk
from mip import cloth_complexion as method,cloth_colour as col


def observation(a=17.,b=9.,p=5.):
    return {'colours':[[91.,p,8.],[81.,a,b]]}


def portrait():
    g=np.full((212,220),226,'uint8')
    parts=np.ones((4,212,220),'uint8')
    parts[:,48:71,43:91]=4
    parts[:,48:71,134:182]=5
    parts[:,:26,:]=3
    for centre in (68,149):
        for dx in range(-23,25,6):
            cv2.line(g,(centre+dx,81),(centre+dx-12,101),22,1,cv2.LINE_AA)
    head={'head':[0,0,220,212],'rect':[0,0,220,212],'local':0}
    rgb=np.broadcast_to(np.uint8([234,207,192]),(*g.shape,3)).copy()
    rgb[g<125]=[33,26,21]
    grid=np.zeros((14,14,4),'f')
    grid[:,:,1]=1.
    return g,rgb,grid,[(head,parts)],np.zeros_like(g,bool)


class Hatching(unittest.TestCase):
    def setUp(self):
        self.profile=h.fit([[observation()]]*5)

    def test_training_requires_independent_pages_and_visible_warmth(self):
        with self.assertRaises(ValueError):
            h.fit([[observation()]*120]+[[] for _ in range(10)])
        with self.assertRaises(ValueError):
            h.fit([[observation(a=5.)]]*10)
        values=h.fit([[observation()]]*5+[[observation(a=25.)]*20,[]])
        self.assertEqual(values['votes'],6)
        self.assertEqual(values['pages'],7)
        self.assertEqual(values['tones'][1][1],17.)
        invalid=copy.deepcopy(values)
        invalid['tones'][1][1]=float('nan')
        with self.assertRaises(ValueError):
            h.validate(invalid)

    def test_profile_cannot_move_to_another_training_split(self):
        card=dict(source='test',study='test',adapter='x',head='y',train=list('abcde'))
        doc={k:v for k,v in card.items() if k!='train'}
        doc.update(schema=study.VERSION,training=fingerprint(card['train']),role='style-observation',
                   profile=self.profile)
        doc['signature']=fingerprint(doc)
        self.assertEqual(study.verify(doc,card),self.profile)
        with self.assertRaises(ValueError):
            study.verify(doc,dict(card,train=list('abedf')))
        with self.assertRaises(ValueError):
            study.verify(dict(doc,role='author-confirmed'),card)

    def test_no_hatching_anonymous_ink_or_conflicting_parts(self):
        gray,rgb,grid,heads,block=portrait()
        def verify(scan,field,faces,excluded):
            new,mask,stats=h.apply(scan,rgb,field,faces,excluded,self.profile)
            self.assertEqual(stats['pixels'],0)
            self.assertFalse(mask.any())
            np.testing.assert_array_equal(new,rgb)
        verify(np.full_like(gray,223),grid,heads,block)
        verify(gray,grid,[],block)
        verify(gray,grid,heads*2,block)
        verify(gray,grid,heads,~block)
        verify(gray,grid[:,:,::-1],heads,block)
        meta,parts=heads[0]
        parts[:,76:112]=9
        verify(gray,grid,heads,block)

    def test_dark_pupil_and_hand_outside_peak(self):
        gray=np.full((200,200),255,'uint8')
        cv2.circle(gray,(43,50),4,0,-1)
        cv2.circle(gray,(121,50),4,0,-1)
        heat=np.ones_like(gray,'f')
        guard=h.pupil_guard(gray,heat)
        self.assertTrue(guard[50,43] and guard[50,121])
        self.assertFalse(guard[119,43] or guard[72,121])
        weight=np.zeros_like(heat)
        weight[87:126,10:62]=1
        weight[88:127,74:128]=.135
        m=h.interior(gray,np.ones_like(guard),weight)
        self.assertTrue(m[109,28])
        self.assertFalse(m[109,101])

    def test_no_changes_to_paper_ink_eyes_or_an_existing_accent(self):
        g,rgb,grid,heads,protect=portrait()
        protect[:,100:]=True
        src=rgb.copy()
        result,active,stats=h.apply(g,rgb,grid,heads,protect,self.profile)
        self.assertGreater(stats['pixels'],80)
        self.assertEqual(int(active.sum()),stats['pixels'])
        self.assertLessEqual(stats['max_light'],.58)
        self.assertFalse((active&(protect|(g<=44)|(heads[0][1][0]!=1))).any())
        np.testing.assert_array_equal(src,rgb)
        np.testing.assert_array_equal(active,np.any(result!=src,2))
        rgb[71:122]=[235,155,150]
        unchanged,active,stats=h.apply(g,rgb,grid,heads,protect,self.profile)
        self.assertFalse(active.any())
        np.testing.assert_array_equal(unchanged,rgb)

    def test_profile_layer_can_be_disabled_and_cannot_recolour_existing_masks(self):
        g,rgb,grid,heads,protect=portrait()
        protect[:,100:]=True
        curve=method.fit([[dict(c=14.,h=32.,pixels=130)for _ in method.LEVELS]for _ in range(7)])
        owner=np.ones((39,48),np.uint16)
        prior,base,left,a=sdk.composite(g,rgb,grid,heads,protect,owner,curve)
        np.testing.assert_array_equal(prior,method.apply(
            g,rgb,grid,protect|method.details(g.shape,heads),curve,owner)[0])
        self.assertNotIn('hatching',a)
        self.assertFalse(left.any())
        out,mask,accent,notes=sdk.composite(g,rgb,grid,heads,protect,owner,curve,self.profile)
        self.assertTrue(accent.any())
        self.assertFalse(((mask|accent)&protect).any())
        np.testing.assert_array_equal(mask,base)
        np.testing.assert_array_equal(accent,np.any(prior!=out,2))
        dl=np.abs(col.linear_lab(out)[:,:,0]-col.linear_lab(rgb)[:,:,0])
        self.assertLessEqual(dl.max(),.58)
        self.assertEqual(notes['hatching']['covered'],int((mask&accent).sum()))

    def test_cumulative_light_and_no_reversal(self):
        src=np.full((17,21,3),(237,178,204),np.uint8)
        base=src.copy()
        base[:,:,0]+=1
        trial=base.copy()
        trial[:,4:8]+=45
        trial[:,12:17]=src[:,12:17]
        where=np.any(trial!=base,axis=2)
        actual,mark,limit=sdk.compose(src,base,trial,where)
        np.testing.assert_array_equal(actual[:,12:17],base[:,12:17])
        np.testing.assert_array_equal(mark,np.any(actual!=base,axis=2))
        self.assertLessEqual(limit,.58)
        dl=np.abs(col.linear_lab(actual)[:,:,0]-col.linear_lab(src)[:,:,0])
        self.assertLessEqual(dl.max(),.58)

    def test_receipt_requires_profile_and_disjoint_location_totals(self):
        marks=np.zeros((20,30),'uint8')
        marks[1:4,:5]=10
        marks[5:10,:15]=11
        sample=sdk.Complexion.__new__(sdk.Complexion)
        sample.accents=self.profile
        sample.config={'enabled':True}
        sample.accent_key='face'
        sample.key='base'
        proof=dict(profile='base',max_light=.1,pixels=18,hatching=dict(
            signature='face',pixels=75,covered=3,max_light=.2,
            faces=[dict(head=[0,5,15,10],lines=11,pixels=75)]))
        sample.verify(proof,marks)
        for key,value in [('signature','another'),('covered',4),('max_light',.59),('pixels',73)]:
            trial=copy.deepcopy(proof)
            trial['hatching'][key]=value
            with self.assertRaises(ValueError):
                sample.verify(trial,marks)
        moved=marks.copy()
        moved[5,4]=0
        moved[4,4]=11
        with self.assertRaises(ValueError):
            sample.verify(proof,moved)
        sample.accents=None
        with self.assertRaises(ValueError):
            sample.verify(proof,marks)

    def test_guard_schema(self):
        g,rgb,grid,heads,protect=portrait()
        with self.assertRaises(ValueError):
            h.apply(g,rgb,grid,heads,protect[:-1],self.profile)
        heads[0][1][0,0,0]=99
        with self.assertRaises(ValueError):
            h.apply(g,rgb,grid,heads,protect,self.profile)


if __name__=='__main__':
    unittest.main()
