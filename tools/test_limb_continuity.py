"""Owned surface continuity, shape, ablation and rollback with no model downloads."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import limb_continuity as lc
from mip.runtime import digest


def sample():
    gray = np.full((180,200),145,'uint8')
    base = np.full((*gray.shape,3),(178,124,104),'uint8')
    color = base.copy()
    lock = np.zeros_like(gray,'bool')
    prior = np.ones_like(gray)
    mat = prior.copy()
    owner = prior.copy()
    b,a = np.ogrid[:180,:200]
    marked = (a-101)**2+(b-90)**2<=14**2
    color[marked] = [143,113,176]
    prior[marked] = 0
    mat[marked] = 10
    owner[marked] = 0
    layout = dict(panels=[dict(rect=[0,0,200,180])],texts=[])
    job = dict(personal_guidance=False,config=dict(fix_memory=False,character_studio=False),
               chapter=dict(approved=False),boxes=[[],[]])
    return [gray,base,color,lock,prior,mat,owner,[dict(id='first'),dict(id='second')],layout,job],marked


class TestContinuity(unittest.TestCase):
    def assert_abstain(self,args):
        out,report = lc.correct(*args)
        self.assertIs(out,args[2])
        self.assertEqual((report['status'],report['changed'],report['actions']),('no-conflict',0,[]))

    def test_patch_preserves_texture_owner_and_rollback(self):
        args,m = sample()
        args[0][91,98] = 0
        args[3][91,98] = True
        args[2][91,98] = 0
        old = [a.copy() for a in args[:7]]
        with tempfile.TemporaryDirectory() as tmp:
            out,record = lc.refine(Path(tmp),*args)
            self.assertEqual(record['status'],'applied')
            locations = np.any(out!=args[2],axis=2)
            self.assertEqual(record['changed'],int(locations.sum()))
            self.assertGreater(record['changed'],int(m.sum()*.95))
            self.assertFalse(locations[~m].any())
            self.assertFalse(locations[91,98])
            self.assertTrue(np.array_equal(lc.moss_light.luma(out),lc.moss_light.luma(args[2])))
            self.assertGreater(float(np.median(lc._tone(out)[m][:,1])),0.)
            event, = record['actions']
            self.assertEqual((event['portrait'],event['status']),('first','hypothesis'))
            for name,key,expected in [('prior','prior',args[2]),('changes','mask',locations*255)]:
                location = Path(tmp)/'seams'/(name+'.png')
                self.assertEqual(digest(location),record[key])
                with Image.open(location) as f:
                    self.assertTrue(np.array_equal(np.array(f),expected))
        for before,after in zip(old,args):
            self.assertTrue(np.array_equal(before,after))

    def test_other_material_is_a_veto(self):
        for slot in (3,10,12):
            with self.subTest(slot=slot):
                args,m = sample()
                args[4][m] = slot
                self.assert_abstain(args)
        args,m = sample()
        args[4][90,101] = 10
        self.assert_abstain(args)
        args,m = sample()
        args[5][m] = 1
        self.assert_abstain(args)

    def test_split_material_without_crossing_real_cloth(self):
        args,m = sample()
        x = np.indices(m.shape)[1]
        args[4][m] = 1
        args[5][m&(x>99)] = 1
        self.assert_abstain(args)
        args[6][m&(x>99)] = 1
        after,report = lc.correct(*args)
        self.assertGreater(report['changed'],500)
        self.assertEqual(report['actions'][0]['from_unknown'],0)
        self.assertTrue(np.all(after[~m]==args[2][~m]))
        args[4][90,101] = 10
        self.assert_abstain(args)

    def test_preserve_natural_cool_light_on_skin(self):
        args,m = sample()
        args[4][m] = 1
        args[6][m] = 1
        args[5][m] = 1
        self.assert_abstain(args)
        args[5][90:95,90:95] = 10
        self.assert_abstain(args)

    def test_ownership(self):
        args,m = sample()
        args[6][:] = 0
        self.assert_abstain(args)
        args[6][:,:50] = 1
        self.assert_abstain(args)
        args[6][:,50:] = 2
        args[6][m] = 0
        self.assert_abstain(args)
        args,m = sample()
        args[6][90,101] = 2
        self.assert_abstain(args)
        args[6][90,101] = 3
        with self.assertRaises(ValueError):
            lc.correct(*args)

    def test_closed_stroke_and_panel_do_not_leak(self):
        for item in ('stroke','panel','text','bubble','lock'):
            with self.subTest(item=item):
                args,m = sample()
                edge = (cv2.dilate(m.astype('uint8'),np.ones((3,3),'uint8'))>0)&~m
                rect = [84,73,118,107]
                if item=='stroke': args[0][edge] = 0
                if item=='panel': args[8]['panels'].insert(0,dict(rect=rect))
                if item=='text': args[8]['texts'].append(dict(rect=rect))
                if item=='bubble': args[9]['boxes'][1].append(rect)
                if item=='lock': args[3][edge] = True
                self.assert_abstain(args)

    def test_ignore_unconfirmed_or_small_colour_difference(self):
        args,m = sample()
        args[1][m] = args[2][m]
        self.assert_abstain(args)
        args,m = sample()
        args[2][m] = [148,124,123]
        self.assert_abstain(args)
        args,m = sample()
        args[2][m] = args[1][m]
        args[2][84:95,94:105] = [143,113,176]
        self.assert_abstain(args)

    def test_leave_no_artifact_when_nothing_changed(self):
        args,_ = sample()
        args[7] = []
        with tempfile.TemporaryDirectory() as tmp:
            out,_ = lc.refine(Path(tmp),*args)
            self.assertIs(out,args[2])
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_require_clean_page(self):
        for name in ('fix_memory','character_studio','approved','personal_guidance','missing'):
            args,m = sample()
            job = args[-1]
            if name in job['config']: job['config'][name] = True
            if name=='approved': job['chapter']['approved'] = True
            if name=='personal_guidance': job[name] = True
            if name=='missing': job.clear()
            with self.assertRaises(ValueError):
                lc.correct(*args)

    def test_fail_without_mutation(self):
        args,_ = sample()
        old = args[2].copy()
        with self.assertRaises(InterruptedError):
            lc.correct(*args,stop=iter([False,False,True]).__next__)
        def unsafe(dst,*args):
            dst[:1] = 0
            return dst.shape[1]
        with patch.object(lc.surface_tint,'transport',unsafe),self.assertRaises(ValueError):
            lc.correct(*args)
        self.assertTrue(np.array_equal(args[2],old))
        args[4] = args[4][1:]
        with self.assertRaises(ValueError):
            lc.correct(*args)


if __name__=='__main__':
    unittest.main()
