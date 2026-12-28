"""Synthetic identity and native-grid controls. No artwork or trained models required."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from mip import cloth_witness as w,cloth_hair as h
import moss_book_finish as finish


def example():
    # 0 and 2 have different poses. 1 resembles both. 3 and 4 are unpainted views.
    heads=[dict(head=[18,18,98,98],score=.9,figure=j+1,page=j,frame=None) for j in range(5)]
    d=np.full((4,5,5),.05,'f')
    for s in d:
        np.fill_diagonal(s,0)
    d[:,0,2]=d[:,2,0]=.144
    subjects={i:dict(head=head,aligned=.95,source=dict(light=126,dark=.1,support=782),
                     lab=dict(light=47,spread=3.,ab=[13,9]),vector=np.float32([1,0,0]))
              for i,head in enumerate(heads[:3])}
    return heads,d,subjects


def follow(rows,d,subjects):
    groups,edges=h.groups(rows,d,subjects)
    return w.supported(rows,d,subjects,groups,edges)


class ExtraViews(unittest.TestCase):
    def test_pivot_and_two_other_pages_per_pair(self):
        rows,d,subjects=example()
        self.assertEqual(h.groups(rows,d,subjects)[0],[])
        groups,links=follow(rows,d,subjects)
        self.assertEqual(groups,[[0,1,2]])
        self.assertEqual(links[0]['centres'],[1])
        self.assertEqual(len(links[0]['support']),3)
        for link in links[0]['support']:
            self.assertTrue({3,4}<=set(link['views']))
        self.assertTrue(links[0]['hypothesis'])

    def test_one_extra_page_and_one_intermediate_portrait_is_not_sufficient(self):
        rows,d,subjects=example()
        rows[3]['page']=rows[4]['page']=1
        self.assertEqual(follow(rows,d,subjects),([],[]))
        rows[3]['page']=3
        rows[4]['page']=4
        d[:,3,:]=d[:,:,3]=.27
        d[:,4,:]=d[:,:,4]=.27
        self.assertEqual(follow(rows,d,subjects),([],[]))

    def test_different_witnesses_on_same_page_cannot_be_substituted(self):
        rows,d,subjects=example()
        rows[3]['page']=rows[4]['page']
        d[:,0,3]=d[:,3,0]=.116
        d[:,2,4]=d[:,4,2]=.119
        self.assertEqual(follow(rows,d,subjects),([],[]))

    def test_all_pairs_and_each_view_must_agree(self):
        rows,d,subjects=example()
        old=d.copy()
        d[0,0,2]=d[0,2,0]=.218
        self.assertEqual(follow(rows,d,subjects),([],[]))
        d=old
        subjects[0]['vector']=np.float32([.72,.69,0])
        subjects[2]['vector']=np.float32([.72,-.69,0])
        self.assertEqual(follow(rows,d,subjects),([],[]))

    def test_no_cannibalising_a_previous_group_or_changing_palette_family(self):
        rows,d,subjects=example()
        _,edges=h.groups(rows,d,subjects)
        self.assertEqual(w.supported(rows,d,subjects,[[0,1]],edges),([],[]))
        subjects[1]['lab']['ab']=[-8,-15]
        self.assertEqual(follow(rows,d,subjects),([],[]))

    def test_bad_evidence_or_moved_page_fails_closed(self):
        rows,d,subjects=example()
        d[0,1,2]=np.nan
        with self.assertRaises(ValueError):
            w.supported(rows,d,subjects,[],{})
        rows,d,subjects=example()
        rows[1]=dict(rows[1],page=42)
        with self.assertRaises(ValueError):
            w.supported(rows,d,subjects,[],{})


def hair_inputs():
    gray=np.full((180,180),128,np.uint8)
    gray[:,126:129]=8
    gray[96:99,:]=8
    rgb=np.full((*gray.shape,3),(154,105,95),np.uint8)
    scores=np.broadcast_to(np.float32([0,0,.92,0]),(*gray.shape,4)).copy()
    labels=np.full((4,*gray.shape),3,'uint8')
    main=np.zeros_like(gray,bool)
    main[20:96,10:126]=True
    core=main.copy()
    prior=np.ones_like(main)
    basis=h.sample(rgb,core)
    return [gray,rgb,scores,labels,[10,20,126,96],core,main,prior,basis]


class Geometry(unittest.TestCase):
    def test_no_isolated_extension_no_fabric_no_skin(self):
        args=hair_inputs()
        args[3][:,:,135:143]=1
        args[3][:,127:,:]=9
        args[1][110:,62:88]=(53,142,201)
        mask=w.refine(*args)
        self.assertTrue(mask[52,75] and mask[108,40])
        self.assertFalse(mask[:,135:].any() or mask[127:].any() or mask[116:123,64:80].any())

    def test_no_paint_if_core_absent_or_ambiguous_grid(self):
        args=hair_inputs()
        args[5][:]=False
        self.assertFalse(w.refine(*args).any())
        args=hair_inputs()
        args[2][80,50,1]=np.inf
        with self.assertRaises(ValueError):
            w.refine(*args)
        args=hair_inputs()
        args[5][160,:]=True
        with self.assertRaises(ValueError):
            w.refine(*args)

    def test_keeps_existing_overlap_frozen(self):
        occupancy=np.zeros((20,30),bool)
        occupancy[:,3:13]=True
        previous={0:dict(rect=[0,0,30,20],index=0,mask=occupancy.copy()),
                  1:dict(rect=[5,0,35,20],index=0,mask=occupancy.copy())}
        common=h.exclusive(previous.values(),(20,35))
        target=previous[0]['mask']&common[:,:30]
        change=np.ones_like(occupancy)
        change[:,:9]=False
        w.avoid_overlap(previous,{1:change},(20,35))
        after=h.exclusive(previous.values(),(20,35))
        np.testing.assert_array_equal(target,previous[0]['mask']&after[:,:30])
        self.assertFalse(previous[1]['mask'][:,:9].any())

    def test_coverage_never_beats_an_existing_cover_reference(self):
        raw=np.full((64,64,3),118,'uint8')
        changed=raw.copy()
        changed[20:36,20:36,0]+=1
        labels=np.uint16(np.any(changed!=raw,2))
        info=dict(heads=[dict(portrait=0,pixels=256)])
        sub={0:dict(rect=[0,0,64,64],core=np.ones((64,64),bool))}
        goals={0:dict(links={'extra':True})}
        inset=raw.copy()
        inset[25:40,27:37,1]+=1
        with patch.object(finish.hb,'paint',return_value=(changed,labels,info)):
            image,mask,_=finish.combine(0,raw,sub,goals,{},{},inset)
        old=np.any(inset!=raw,2)
        np.testing.assert_array_equal(image[old],inset[old])
        self.assertTrue((mask[old]==3).all() and (mask==12).any())
        np.testing.assert_array_equal(mask>0,np.any(raw!=image,2))


class Repeated(unittest.TestCase):
    def setUp(self):
        self.gray=np.full((640,460),241,'uint8')
        self.rows={0:dict(head=[52,81,161,185],score=.95,figure=1),
                   1:dict(head=[284,76,377,182],score=.93,figure=2)}
        self.left=dict(rect=[18,9,211,291],method='detector',legacy=0)
        self.right=[240,8,425,285]
        self.raw=[(self.right,.076,0)]
        self.mirror=[([33,10,223,285],.228,0)]
        self.strip=[([242,10,427,287],.323,0)]

    def panels(self,reflection=True,strip=True,walls=True):
        from mip import cloth_repeated_view as rp
        def see(src,_):
            if src.shape!=self.gray.shape:
                return self.strip if strip else []
            if src is self.gray:
                return self.raw
            return self.mirror if reflection else []
        def rules(src):
            if src.shape==self.gray.shape:
                return [(222,287,433,287)]
            return [(14,422,287,422)] if walls else []
        with patch.object(rp.ps,'recover',return_value=[self.left]), \
             patch.object(rp.ps,'lines',side_effect=rules), \
             patch.object(rp.layout,'detections',side_effect=see):
            return rp.windows(self.gray,self.rows,{0,1},object())

    def test_strong_original_and_independently_recovered_view(self):
        frames=self.panels()
        self.assertEqual(frames[0]['box'],self.left['rect'])
        self.assertEqual(frames[1]['box'],self.right)
        self.assertIn('proof',frames[1]['source'])
        self.assertEqual(frames[1]['source']['proof']['reflected_score'],.228)

    def test_missing_original_support_flip_or_crop_vetoes_a_low_score(self):
        for cond in ('reflection','strip','walls'):
            with self.subTest(condition=cond):
                self.assertNotIn(1,self.panels(**{cond:False}))

    def test_characters_in_same_panel_are_not_repeated_views(self):
        self.rows[1]['head']=[39,188,121,254]
        self.assertFalse(self.panels())

    def test_overlapping_wrong_scale_and_duplicated_owner(self):
        self.mirror=[([0,5,442,382],.94,0)]
        self.assertNotIn(1,self.panels())
        self.rows[1]['figure']=1
        self.assertFalse(self.panels())


if __name__=='__main__':
    unittest.main()
