"""Safety cases for conditional cover colour under a large change of printed tone."""
import sys
import unittest
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from mip import cloth_relight as light


class InsetTests(unittest.TestCase):
    def setUp(self):
        rows=[dict(head=[2,2,214,224],page=4,score=.91,figure=1),
              dict(head=[248,24,348,135],page=4,score=.87,figure=2)]
        rows+=[dict(page=p,score=.87,figure=1) for p in (0,1,2,3,5,6,7,8,10,11)]
        self.rows=rows
        self.links={(r['page'],r['figure']):dict(track=10 if i<10 else 16) for i,r in enumerate(rows) if i}
        self.probes={i:dict(head=rows[i],source=dict(light=(180 if not i else 18),support=2143,dark=.05),
                          vector=np.float32([1,0])) for i in [0,1]}
        self.base=np.full((4,len(rows)),.107,'f')
        self.near=np.full((3,len(rows)),.054,'f')
        self.near[:,10:]=.109

    def choice(self):
        return light.decide(0,1,10,self.rows,self.links,self.base,self.near,{0,1})

    def test_scale_and_different_figures_required(self):
        self.assertEqual(light.witness(0,self.probes,self.links,10)['anchor'],1)
        self.rows[0]['head']=[0,0,131,131]
        self.assertIsNone(light.witness(0,self.probes,self.links,10))
        self.rows[0]['head']=[0,0,322,250]
        self.assertIsNone(light.witness(0,self.probes,self.links,10))

    def test_no_override_of_identity_or_other_cover(self):
        self.assertIsNone(light.witness(0,self.probes,self.links,11))
        self.links[4,1]={'track':10}
        self.assertIsNone(light.witness(0,self.probes,self.links,10))
        self.links[4,1]={'track':16}
        self.assertIsNone(light.witness(0,self.probes,self.links,10))

    def test_no_circular_support(self):
        self.assertEqual(set(self.choice()['pages']),{2,3,5,6,7,8})
        self.near[:,8:10]=.109
        self.assertIsNone(self.choice())

    def test_face_only_disagrees(self):
        self.base[1,2:]=.12
        self.assertIsNone(self.choice())

    def test_mutual_near_tie(self):
        self.near[:,10:]=.061
        self.assertIsNone(self.choice())

    def test_no_vote_from_three_views_of_one_page(self):
        for r in self.rows[4:10]:
            r['page']=8
        self.assertIsNone(self.choice())

    def test_refuse_secondary_identity_change(self):
        self.base[2,1]=.19
        self.assertIsNone(self.choice())

    def adjoining(self):
        rows=[dict(page=p,score=.89,figure=1,head=[2,2,214,224])
              for p in (6,0,1,2,3,4,5,7,8,9,10,11,12,13,14,15)]
        links={(r['page'],1):dict(track=10 if i<14 else 19) for i,r in enumerate(rows) if i}
        base=np.full((4,len(rows),len(rows)),.107,'f')
        normal=np.full((3,len(rows)),.049,'f')
        normal[:,14:]=.109
        item=dict(index=6,source=dict(light=196,dark=.04,support=4550),vector=np.float32([1,0]))
        cover=dict(index=0,vector=np.float32([1,0]))
        return rows,links,base,normal,item,cover

    def test_require_both_neighbours_without_propagating_a_new_link(self):
        rows,links,base,normal,subject,cover=self.adjoining()
        def find():
            return light.neighbours(0,subject,rows,links,10,base,cover)
        self.assertEqual(find()['adjacent'],[6,7])
        self.assertNotIn((6,1),links)
        base[1,0,6]=.19
        self.assertIsNone(find())
        base[1,0,6]=.107
        links[7,1]=dict(track=20)
        self.assertIsNone(find())
        links[7,1]=dict(track=10)
        links[6,1]=dict(track=12)
        self.assertIsNone(find())

    def test_large_inset_veto_for_tie_cover_and_duplicate_pages(self):
        rows,links,base,normal,subject,cover=self.adjoining()
        def vote():
            return light.decide(0,None,10,rows,links,base[:,0],normal,{0,1},adjacent=[6,7],portrait=1)
        self.assertEqual(len(vote()['pages']),11)
        normal[:,14:]=.065
        self.assertIsNone(vote())
        normal[:,14:]=.109
        normal[0,1]=.13
        self.assertIsNone(vote())
        normal[0,1]=.049
        rows[12]['page']=rows[13]['page']=10
        self.assertIsNone(vote())

    def test_tone_change_for_identity_does_not_change_scan(self):
        scan=np.full((230,220),213,'u1')
        votes=np.zeros((4,230,220),'u1')
        votes[:,:110]=3
        generated=light.descriptors(scan,votes)
        self.assertEqual(len(generated),3)
        self.assertTrue(all(v[2,50]<100 for v in generated))
        self.assertTrue((scan==213).all())
        self.assertTrue((votes[:,110:]==0).all())

    def test_registration(self):
        scan=np.full((180,140),255,'u1')
        for t in (15,35,75,103,127):
            cv2.ellipse(scan,(57,t),(35,15),20,20,310,0,2)
        rgb=cv2.cvtColor(scan,cv2.COLOR_GRAY2RGB)
        mask=np.ones(scan.shape,bool)
        self.assertGreater(light.structure(scan,rgb,mask),.925)
        self.assertLess(light.structure(scan,np.roll(rgb,6,1),mask),.90)
        self.assertEqual(light.structure(scan,rgb,~mask),0.)

    def test_other_figure_and_face_excluded_even_for_dense_prediction(self):
        r={'rect':[0,0,100,100],'head':{'head':[0,0,100,100],'figure':1},'core':np.ones((100,100),bool)}
        o=np.ones((100,100),'u1')
        o[5:15,10:20]=2
        grid=np.zeros((100,100,4),'f')
        grid[:,:,2]=.95
        raw=np.full((4,100,100),3,'u1')
        extra=raw[:2].copy()
        extra[:,20:25,30:40]=1
        mask=light.strands(r,o,grid,raw,extra,extra)
        self.assertTrue(mask[51,50])
        self.assertFalse(mask[5:15,10:20].any())
        self.assertFalse(mask[20:25,30:40].any())

    def test_edge_growth_only_in_matching_material(self):
        gray=np.full((128,128),175,'u1')
        rgb=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
        allow=np.ones(gray.shape,bool)
        allow[:,:2]=False
        owner=np.ones(gray.shape,'u1')
        owner[:6,:2]=2
        votes=np.full((4,*gray.shape),3,'u1')
        votes[:,6:9,:1]=1
        prior=np.zeros((*gray.shape,4),'f')
        prior[:,:,2]=.9
        rgb[9:11,:2]=[12,24,231]
        active=light.edge_strands(gray,rgb,allow,owner,prior,votes,votes[:2],votes[:2],1,[0,0,128,128],gray.shape)
        self.assertTrue(active[11:].all())
        self.assertFalse(active[:11,:2].any())
        self.assertFalse(allow[:,:2].any())

    def test_fine_votes_recover_broken_highlight_but_veto_foreign_face(self):
        r={'rect':[0,0,90,90],'head':{'head':[0,0,90,90],'figure':1},'core':np.ones((90,90),bool)}
        owner=np.ones((90,90),'u1')
        grid=np.zeros((90,90,4),'f')
        grid[:,:,0]=.60
        raw=np.full((4,90,90),3,'u1')
        extra=raw[:2].copy()
        region=np.s_[30:50,25:45]
        self.assertTrue(light.strands(r,owner,grid,raw,extra,extra)[region].all())
        raw[:,region[0],region[1]]=0
        self.assertFalse(light.strands(r,owner,grid,raw,extra,extra)[region].any())

    def test_fringe_respects_ink_skin_and_foreign_ownership(self):
        gray=np.full((110,110),164,'u1')
        rgb=np.full((110,110,3),[181,107,48],'u1')
        votes=np.full((4,110,110),3,'u1')
        owner=np.ones(gray.shape,'u1')
        mask=np.zeros(gray.shape,bool)
        mask[:,:58]=True
        owner[:22,58:]=2
        votes[:,22:54,58:]=1
        rgb[54:80,58:]=[47,94,164]
        gray[:,60]=0
        out=light.fringe(gray,rgb,mask,owner,votes,votes[:2],votes[:2],1,[0,0,110,110],[0,0,110,110])
        self.assertTrue(out[80:,58:60].all())
        self.assertFalse(out[:80,58:].any())
        self.assertFalse(out[:,60:].any())
        self.assertFalse(mask[:,58:].any())

    def test_curve_uses_tone_and_preserves_ink_and_paper(self):
        shape=(100,150)
        lab=np.zeros((*shape,3),'f')
        lab[:,:,0]=np.linspace(0,100,150)
        lab[:,:,1:]=[-1,-17]
        def to_rgb(a):
            return np.rint(cv2.cvtColor(a,cv2.COLOR_LAB2RGB)*255).astype('u1')
        cover=to_rgb(lab)
        mask=np.ones(shape,bool)
        curve=light.cover_curve(cover,mask,[-2,-16])
        self.assertTrue(curve)
        self.assertIsNone(light.cover_curve(cover,mask,[1,16]))
        self.assertIsNone(light.cover_curve(cover,~mask,[-2,-16]))
        lab[:,:,1:]=[16,13]
        rgb=to_rgb(lab)
        rgb[:,0]=0
        rgb[:,-1]=255
        mask[:9]=False
        out,info=light.colour(rgb,mask,curve)
        moved=np.any(out!=rgb,axis=2)
        self.assertEqual(info['pixels'],int(moved.sum()))
        self.assertGreater(info['pixels'],4700)
        self.assertLessEqual(info['max_light'],.54)
        self.assertFalse(moved[~mask].any())
        self.assertFalse(moved[:,[0,-1]].any())
        self.assertGreater(out[35,80,2],out[35,80,0])
        self.assertGreater(info['compressed'],0)
        rgb[70:80,20:110]=[255,245,190]
        out,info=light.colour(rgb,mask,curve)
        self.assertGreater(int(out[75,65,2]),int(out[75,65,0]))
        self.assertLessEqual(info['max_light'],.54)
        self.assertTrue(np.all(out[:,-1]==255))


if __name__=='__main__':
    unittest.main()
