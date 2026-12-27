"""Synthetic tests for links across original drawings. No model or user assets required."""
import json
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import fusion_book as book
from mip import fusion_scene as scene


class SceneBoundaries(unittest.TestCase):
    def test_slanted_borders_and_bare_edge(self):
        shape=(260,240)
        boxes=[[0,0,240,133],[0,108,240,260]]
        lines=[[(0,239,-.10,132.)],[]]
        mask,poly=scene.regions(shape,boxes,lines)
        self.assertEqual(mask[117,16],0)
        self.assertEqual(mask[117,221],1)
        self.assertEqual(mask[44,0],0)
        self.assertEqual(mask[252,233],1)
        self.assertEqual(json.loads(json.dumps(poly))[1][0],[-.10,132.])

    def test_blank_no_invented_boundary(self):
        gray=np.full((220,230),255,'uint8')
        self.assertEqual(scene.separators(gray),[[],[]])
        mask,_=scene.regions(gray.shape,[[0,0,230,220]],[[],[]])
        self.assertTrue(np.all(mask==0))

    def test_never_reference_another_title_or_isolated_page(self):
        rows={str(i):dict(book='A',colour=i==4)for i in range(1,9)}
        scope={'windows':{'5':list(rows),'7':['7']}}
        self.assertEqual(book.references('5',scope,rows),['3','5','6','7'])
        self.assertEqual(book.references('7',scope,rows),['7'])
        rows['6']['book']='B'
        with self.assertRaises(ValueError):
            book.references('5',scope,rows)

    def test_unavailable_neighbour_never_yields_a_fake_final(self):
        info={'1':dict(panels=[dict(index=0,roles=['recheck-skin'])])}
        rows={k:dict(book='A',colour=False)for k in ('1','2')}
        self.assertIsNone(book.choose(None,None,'1',{'windows':{'1':['1','2']}},rows,info,{},{}))


class Registration(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42)
        self.pts=rng.uniform(0,440,(54,2)).astype('f')
        self.des=rng.normal(size=(54,128)).astype('f')

    def match(self,other,same=False):
        return scene.connect((self.pts,self.des),(other,self.des),same)

    def test_translation_outliers_and_scale(self):
        p=self.pts+[5,527]
        p[7:16]*=.2
        proof=self.match(p,True)
        self.assertEqual(proof['inliers'],45)
        np.testing.assert_allclose(np.asarray(proof['matrix'])[:,2],[5,527],atol=.05)
        self.assertIsNone(self.match(self.pts*.23))
        self.assertIsNone(self.match(self.pts*2.7))

    def test_reject_duplicate_intersection_or_tiny_cluster(self):
        self.assertIsNone(self.match(self.pts,True))
        self.pts*=.1
        self.assertIsNone(self.match(self.pts+[52,107],True))
        self.assertIsNone(scene.connect(([],None),([],None)))

    def test_same_gradient_not_enough_without_eligible_area(self):
        field=np.random.default_rng(7).integers(50,200,(120,241),dtype='uint8')
        g=np.vstack((field,field))
        grid=np.zeros_like(g)
        grid[120:]=1
        page=dict(gray=g,grid=grid,fg=np.zeros_like(g,'f'),keep=g==0)
        value=scene.wall_alignment(page,0,page,1)
        self.assertEqual(value[1],120)
        self.assertGreater(value[0],.95)
        page['keep'][:]=True
        self.assertIsNone(scene.wall_alignment(page,0,page,1))

    def test_noises_are_not_the_same_room(self):
        g=np.random.default_rng(22).integers(20,234,(270,250),dtype='uint8')
        grid=np.zeros_like(g)
        grid[135:]=1
        data=dict(gray=g,grid=grid,fg=np.zeros_like(g,'f'),keep=g==0)
        self.assertIsNone(scene.wall_alignment(data,0,data,1))


class Retint(unittest.TestCase):
    def setUp(self):
        self.gray=np.full((212,267),166,'uint8')
        self.image=np.full((*self.gray.shape,3),[207,146,122],'uint8')
        self.image[:,:126]=[154,158,179]
        self.fg=np.ones_like(self.gray,'f')
        self.guard=np.zeros_like(self.gray,bool)
        self.seg=np.zeros((2,*self.gray.shape),'uint8')
        self.hair=np.zeros_like(self.gray)
        self.mask=self.gray>0
        self.ref=dict(tint=[30,-11,-20],present=self.mask.copy())

    def recover(self):
        return scene.correct_body(self.gray,self.image,self.image,self.fg,self.guard,self.seg,self.hair,
                                  self.mask,self.ref,dict(matrix=[[1,0,0],[0,1,0]]))

    def test_require_matched_surface_and_local_tone(self):
        self.ref['present'][:]=False
        self.assertIsNone(self.recover())
        self.ref['present'][:]=True
        self.image[:]=[154,158,179]
        self.assertIsNone(self.recover())

    def test_preserve_clothes_original_ink_shading_and_hair(self):
        self.seg[1,:13,13:34]=10
        self.hair[18:26,11:42]=1
        self.guard[40:47,10:65]=True
        self.gray[51:59,24:49]=15
        self.fg[105:115,42:77]=.08
        out=self.image.copy()
        receipt=scene.put(self.image,out,self.recover())
        blocked=(self.seg[1]==10)|(self.hair>0)|self.guard|(self.gray<52)|(self.fg<.2)
        np.testing.assert_array_equal(out[blocked],self.image[blocked])
        np.testing.assert_array_equal(scene.ml.luma(out),scene.ml.luma(self.image))
        self.assertGreater(receipt['changed'],18000)
        self.assertGreater(out[99,67,0],out[99,67,2])
        np.testing.assert_array_equal(out[:,150:],self.image[:,150:])

    def test_panel_recovery_uses_same_grayscale(self):
        self.guard[:56]=True
        self.mask[:,72:]=False
        source=np.full_like(self.image,[60,195,94])
        out=source.copy()
        scene.put(source,out,scene.recover_panel(self.gray,source,self.image,self.guard,self.mask))
        np.testing.assert_array_equal(scene.ml.luma(out),scene.ml.luma(source))
        np.testing.assert_array_equal(out[self.guard|~self.mask],source[self.guard|~self.mask])
        self.assertLess(np.ptp(out[171,31]),47)

    def test_tagger_alone_cannot_colour_outfit(self):
        def read(gray,box):
            return dict(nude=.97,nipples=.92,shirt=.8)
        _,info=scene.evidence(self.gray,self.image,self.image,self.fg,self.guard,
                              [dict(rect=[0,0,267,212])],read)
        self.assertEqual(info[0]['roles'],[])

    def test_unmatched_single_device_keeps_previous_image(self):
        info={'7':dict(panels=[dict(index=1,roles=['equipment'])])}
        self.assertEqual(book.apply(None,'7',None,info,{}),(None,[]))

    def test_catalogue_keeps_prior_and_queued(self):
        ready={'1':dict(best='after',original='before'),'2':dict(best='intact')}
        final={'1':dict(best='verified')}
        result=book.catalogue(ready,final)
        self.assertEqual(result['1'],dict(best='verified',original='before'))
        self.assertEqual(ready['1']['best'],'after')
        self.assertEqual(result['2'],ready['2'])


if __name__=='__main__':
    unittest.main()
