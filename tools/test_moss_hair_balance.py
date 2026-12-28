"""CPU contract tests for conservative original-page portrait associations."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip import cloth_hair as h
import moss_hair_balance as cmd


def scene(n=3):
    heads=[dict(head=[18,18,98,98],score=.9,figure=0,page=i,frame=str(i)) for i in range(n)]
    d=np.full((4,n,n),.05,'f')
    for s in d:
        np.fill_diagonal(s,0)
    subjects={i:dict(head=head,aligned=.95,source=dict(light=126,dark=.1,support=782),
                     lab=dict(light=47,spread=3.,ab=[13,9]),vector=np.float32([1,0,0]))
              for i,head in enumerate(heads)}
    return heads,d,subjects


class Identity(unittest.TestCase):
    def test_orphan_head_can_match_another_page_no_body_action(self):
        heads,d,people=scene(2)
        heads[0]['figure']=3
        self.assertEqual(h.groups(heads,d,people)[0],[[0,1]])
        self.assertEqual(heads[1]['figure'],0)

    def test_different_person_or_noncontiguous_chain_is_not_confirmation(self):
        rows,d,s=scene()
        d[:,0,2]=d[:,2,0]=.33
        groups,_=h.groups(rows,d,s)
        self.assertEqual(groups,[])
        s[2]['vector']=np.float32([-1,0,0])
        groups,_=h.groups(rows,d,s)
        self.assertEqual(groups,[[0,1]])

    def test_weaker_pair_needs_two_distinct_witness_pages(self):
        rows,d,s=scene(4)
        d[:,0,1]=d[:,1,0]=.093
        del s[2],s[3]
        self.assertEqual(h.groups(rows,d,s)[0],[[0,1]])
        rows[3]['page']=rows[2]['page']
        self.assertEqual(h.groups(rows,d,s)[0],[])
        rows[3]['page']=3
        d[2,0,1]=.15
        self.assertEqual(h.groups(rows,d,s)[0],[])

    def test_follower_has_no_vote_and_needs_different_frame(self):
        rows,d,s=scene()
        rows[2]['page']=0
        d[:,1,2]=d[:,2,1]=.087
        groups,_=h.groups(rows,d,s)
        self.assertEqual(groups,[[0,1]])
        self.assertEqual(h.followers(groups,rows,d,s),{2:0})
        self.assertEqual(h.palette(groups[0],s)['samples'],[0,1])
        rows[2]['frame']='0'
        self.assertFalse(h.followers(groups,rows,d,s))
        rows[2]['frame']=None
        self.assertFalse(h.followers(groups,rows,d,s))

    def test_mismatch_and_unobservable_black_or_bald(self):
        rows,d,s=scene(2)
        for key in ('dark','light'):
            s[0]['source'][key]=.75 if key=='dark' else 5
            self.assertFalse(h.candidate(s[0]))
            s[0]['source'][key]=.1 if key=='dark' else 160
        s[0]['aligned']=.6
        self.assertFalse(h.groups(rows,d,s)[0])
        s[0]['aligned']=.95
        s[0]['lab']=None
        self.assertFalse(h.candidate(s[0]))
        self.assertIsNone(h.sample(np.zeros((12,18,3),'uint8'),np.ones((12,18),bool)))
        d[0,1,1]=np.nan
        with self.assertRaises(ValueError):
            h.groups(rows,d,s)

    def test_no_mixing_two_conflicting_saturated_colours(self):
        rows,d,s=scene(2)
        s[0]['lab']['ab']=[-20,-10]
        self.assertIsNone(h.palette([0,1],s))
        s[0]['lab']['ab']=[-2,-4]
        self.assertAlmostEqual(h.palette([0,1],s)['ab'][0],13,places=3)
        rows[1]['page']=rows[0]['page']
        with self.assertRaises(ValueError):
            h.palette([0,1],s)

    def test_ambiguous_measurements_and_single_page(self):
        rows,d,s=scene()
        s[0]['lab']['ab']=[3,3]
        s[1]['lab']['ab']=[2,2]
        self.assertIsNone(h.palette([0,1],s))
        s[0]['lab']['ab']=[6,8]
        s[1]['lab']['ab']=[6,8]
        self.assertIsNone(h.palette([0,1],s))
        rows[0]['page']=1
        s[1]['lab']['ab']=[-30,-2]
        self.assertIsNone(h.palette([0,1,2],s))

    def test_duplicate_scan_and_cross_work_rejected(self):
        src=SimpleNamespace(rows=[dict(book=b,sha256=k) for b,k in [('a','x'),('b','y')]])
        owners=SimpleNamespace(inputs=[0,1])
        for indices in ([0,0],[0,1],[0,3],[0]):
            with self.assertRaises(ValueError):
                cmd.chapter(src,owners,indices)


class Masks(unittest.TestCase):
    def setUp(self):
        self.gray=np.full((112,128),144,'uint8')
        self.box=[0,0,128,112]
        self.head=[15,16,101,94]
        self.parse=np.ones((4,112,128),'uint8')
        self.parse[:,12:46,13:104]=3
        self.grid=np.zeros((*self.gray.shape,4),'f')
        self.grid[:,:,1]=.82
        self.grid[12:46,13:104]=[.03,.02,.94,.01]

    def test_two_scales_and_other_face(self):
        mask,c=h.hairs(self.gray,self.grid,self.head,self.box,self.parse,[[70,11,101,49]])
        self.assertTrue(c[32,32])
        self.assertFalse(mask[61,45])
        self.assertFalse(mask[23,79])
        self.assertIsNone(h.hairs(self.gray,self.grid,self.head,self.box,self.parse*0))
        self.assertIsNone(h.hairs(self.gray,self.grid*0,self.head,self.box,self.parse))
        with self.assertRaises(ValueError):
            h.hairs(self.gray,self.grid,self.head,self.box,self.parse[1:])

    def test_face_and_far_spot_not_admitted(self):
        g=self.gray
        img=np.empty(g.shape+(3,),np.uint8)
        img[:]=[231,174,152]
        img[12:46,13:104]=[87,104,121]
        img[87:98,109:120]=[87,104,121]
        mask,core=h.hairs(g,self.grid,self.head,self.box,self.parse)
        sample=h.sample(img,core)
        wide=h.detail(g,img,mask,core,self.head,self.box,self.parse,[],sample)
        lock=h.strand_lock(g,img,core,wide,self.head,self.box,self.parse,sample)
        self.assertFalse(lock[56:,14:100].any())
        self.assertTrue(lock[22:35,25:72].all())
        self.assertFalse(lock[87:98,109:120].any())

    def test_nonoverlap_and_empty_fallback(self):
        mask=np.ones((20,30),bool)
        a=dict(mask=mask,rect=[0,0,30,20])
        b=dict(mask=mask,rect=[20,0,50,20])
        allowed=h.exclusive([a,b],(22,51))
        self.assertTrue(allowed[1,3])
        self.assertFalse(allowed[:,20:30][:20].any())
        with self.assertRaises(ValueError):
            h.exclusive([a,b],(22,48))
        rgb=np.ones((112,128,3),'uint8')*171
        result,marked,log=cmd.paint(rgb,0,{}, {})
        self.assertFalse(marked.any())
        self.assertTrue(np.array_equal(result,rgb))
        self.assertEqual(log['pixels'],0)

    def test_lab_bound_and_unmarked_pixels(self):
        img=np.full((112,128,3),[113,123,128],np.uint8)
        region=np.zeros(self.gray.shape,bool)
        region[17:76,13:86]=True
        img[33:43,33:43]=0
        img[48:53,39:45]=255
        first=h.sample(img,region)
        result,note=h.harmonise(img,region,first,dict(pages=2,ab=[11,11]))
        self.assertGreater(note['pixels'],2000)
        self.assertTrue(np.array_equal(result[~region],img[~region]))
        self.assertEqual(int(result[37,38].sum()),0)
        self.assertEqual(int(result[50,40].sum()),765)
        self.assertLess(float(np.max(np.abs(h.linear_lab(result)[:,:,0]-h.linear_lab(img)[:,:,0]))),.55)
        with self.assertRaises(ValueError):
            h.harmonise(img,region,first,dict(pages=1,ab=[15,12]))
        for aim in (first['ab'],[24,18]):
            _,stats=h.harmonise(img,region,first,dict(pages=2,ab=aim))
            self.assertEqual(stats['pixels'],0)


if __name__=='__main__':
    unittest.main()
