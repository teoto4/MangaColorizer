"""Controls for transferring hue across independently recognised panels."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from mip import cloth_scene as s


class PanelCases(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(head=[32,k*160+6,115,k*160+60],page=2,figure=k+1,score=.9) for k in range(3)]
        self.rows.extend(dict(page=i,score=.85,figure=1) for i in range(3,14))
        self.frames=s.local_frames(dict(enumerate(self.rows[:3])),[[0,t,240,t+160] for t in (0,160,320)],(480,240))
        self.links={(i,1):dict(track=7 if i<11 else 12) for i in range(3,14)}
        self.d=np.full((4,14,14),.049,'f')
        self.d[:,:,11:]=.109
        self.gray=np.zeros((480,240),'u1')
        self.owner=np.zeros_like(self.gray)
        self.scores=np.zeros((480,240,4),'f')
        self.color=np.zeros((480,240,3),'u1')
        self.tags=np.zeros_like(self.gray)
        for k in range(3):
            loc=np.s_[k*160+68:k*160+143,94:154]
            self.gray[loc]=160-k*3
            self.color[loc]=[76,87,123] if not k else [155,78,79]
            self.owner[loc]=k+1
            self.tags[loc]=3 if k<2 else 0
            self.scores[loc+(3,)]=.65
        self.scores[...,0][self.gray==0]=.6
        self.labels=(self.owner==1).astype('u1')
        self.spec=dict(similarities={'1':.71,'2':.69},targets=[dict(key=1,material='cloth',person=1,
                        track=7,ab=[4,-22],pixels=int(self.labels.sum()))])
        evidence=[[j,1,.05] for j in range(3,10)]
        self.guide=dict(figures={str(j):dict(mode='cloth',track=7,strong=11,score=.04,tone=158,
                            support=evidence,votes=evidence) for j in (1,2)})
        self.guide['figures']['3']=dict(mode='unknown',strong=3)
        self.ref=dict(track=7,tones={'cloth':{'ab':[4,-22]}})

    def transfer(self):
        with patch.object(s,'aligned',return_value=.95),patch.object(s,'structure',return_value=.96):
            return s.correct(self.gray,self.color,self.owner,self.tags,self.scores,self.labels,self.spec,
                    self.guide,self.ref,self.frames,(self.rows,self.links,{0,1},self.d))

    def test_two_confirmed_panels_and_unknown_profile(self):
        output,changed,proof=self.transfer()
        self.assertEqual([p['figure'] for p in proof],[2,3])
        self.assertTrue(changed[self.owner==2].all())
        self.assertTrue(changed[self.owner==3].all())
        self.assertFalse(changed[self.owner<=1].any())
        self.assertTrue(np.all(output[changed][:,2]>output[changed][:,0]))
        self.assertLess(float(np.max(abs(s.linear_lab(output)[...,0]-s.linear_lab(self.color)[...,0]))),.54)
        self.assertNotIn((2,3),self.links)

    def test_no_change_with_unrelated_or_simultaneous_person(self):
        self.guide['figures']['2']['track']=8
        self.assertFalse(self.transfer()[1].any())
        self.guide['figures']['2']['track']=7
        self.frames[2]['panel']=self.frames[1]['panel']
        self.assertFalse(self.transfer()[1].any())

    def test_never_paint_a_second_tentative_profile_from_first(self):
        self.guide['figures']['2']=dict(mode='unknown',strong=3)
        self.assertFalse(self.transfer()[1].any())

    def test_winner_requires_disjoint_pages_and_a_real_margin(self):
        self.d[:,:,11:]=.055
        output,mask,proof=self.transfer()
        self.assertEqual([p['figure'] for p in proof],[2])
        self.d[:,:,11:]=.109
        for r in self.rows[5:11]:
            r['page']=3
        self.assertIsNone(s.sources(7,self.rows,self.links,{0,1},2,self.d))

    def test_profile_that_already_has_an_identity_is_never_reassigned(self):
        self.links[(2,3)]={'track':8}
        mask=self.transfer()[1]
        self.assertFalse(mask[self.owner==3].any())
        self.assertTrue(mask[self.owner==2].any())

    def test_unrelated_shadow_or_other_shirt_not_used_as_reference(self):
        self.guide['figures']['2']['tone']=63
        self.assertFalse(self.transfer()[1].any())
        self.guide['figures']['2']['tone']=150
        self.color[self.owner==1]=[231,98,57]
        self.assertFalse(self.transfer()[1].any())

    def test_incomplete_or_skin_support_does_not_activate(self):
        self.tags[self.owner==2]=1
        self.assertFalse(self.transfer()[1].any())
        self.tags[self.owner==2]=3
        self.scores[self.owner==2]=[0,.62,0,.32]
        self.assertFalse(self.transfer()[1].any())

    def test_clipped_view_needs_both_a_matching_grey_and_raw_chroma(self):
        self.color[self.owner==3]=[69,126,56]
        self.assertFalse(self.transfer()[1][self.owner==3].any())
        self.color[self.owner==3]=[155,78,79]
        self.gray[self.owner==3]=110
        self.assertFalse(self.transfer()[1][self.owner==3].any())

    def test_do_not_extend_onto_another_person_even_with_an_identical_flat_tone(self):
        self.owner[247:263,114:140]=4
        self.color[282:289,114:140]=[17,201,72]
        after,mask,_=self.transfer()
        self.assertFalse(mask[self.owner==4].any())
        self.assertFalse(mask[282:289,114:140].any())
        self.assertTrue(mask[242,118])

    def test_reject_ambiguous_frames_and_duplicate_heads(self):
        person=self.rows[0]
        self.assertFalse(s.local_frames({0:person},[[0,0,124,145],[22,2,239,402]],self.gray.shape))
        self.assertFalse(s.local_frames({0:person,1:person},[[0,0,225,475]],self.gray.shape))
        got=s.local_frames({0:person},[[0,0,220,250],[5,4,223,246]],self.gray.shape)
        self.assertEqual(set(got),{1})


if __name__=='__main__':
    unittest.main()
