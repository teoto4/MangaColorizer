"""Final-pass isolation, opt-in and publication boundaries. No weights."""
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import moss_plus as plus, moss_checks as control
from mip.runtime import digest


def configuration():
    return dict(format='PNG',personal_guidance=False,fix_memory=False,character_studio=False)


class TestFinalChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root/'plus'
        (self.folder/'eyes').mkdir(parents=True)
        self.color = np.full((18,23,3),107,'uint8')
        self.original = self.color.copy()
        self.gray = self.color[:,:,0]
        self.cfg = configuration()
        self.rev = 'a'*64
        self.job = dict(source_hash='b'*64,config=self.cfg,personal_guidance=False,
                        chapter=dict(approved=False))
        self.warnings = {}
        self.history = object()
        self.state = object()
        self.accepted = []
        self.updated = object()
        self.trace = dict(memory=dict(groups=[['A','B']]))
        flag = patch.object(control.ip,'active',return_value=self.rev)
        self.addCleanup(flag.stop)
        self.active = flag.start()
        control.configure(self.root,self.cfg,True,'moss_plus')

    def check(self,stop=lambda:False,extra=None):
        def verify(before,checks,after,info):
            if after[0,0,0]!=before[0,0,0]:
                raise ValueError('protected')
            self.accepted.append(info['status'])
            return after,checks+[1],info
        marks = self.gray<0
        return control.refine(self.root,self.folder,self.gray,self.color,self.color,
            self.color,[],marks,self.gray,self.gray,self.gray,[],{},self.job,
            {},self.trace,self.history,self.state,stop,verify=verify,optional=plus._optional,
            warnings=self.warnings,extra=extra)

    def skin(self,*args,**kw):
        img = args[3].copy()
        img[2,3] = 77
        return img,dict(status='skin',changed=1)

    def iris(self,*args,**kw):
        assert kw==dict(enabled=True)
        assert args[9]==[['A','B']] and args[10] is self.history and args[11] is self.state
        img = args[4].copy()
        assert img[2,3,0]==77
        img[5,7] = 84
        return img,dict(status='eye',pixels=1,revision=self.rev),self.updated

    def test_finish_is_explicit_requires_clean_png_and_no_stale_flags(self):
        for value in (1, 'true', None, {}):
            with self.assertRaises(ValueError):
                control.configure(self.root,self.cfg,True,'moss_plus',consensus=True,finish=value)
        for enabled,consensus in ((True,False),(False,True)):
            with self.assertRaises(ValueError):
                control.configure(self.root,self.cfg,enabled,'moss_plus',consensus=consensus,finish=True)
        for key in ('personal_guidance','fix_memory','character_studio'):
            with self.assertRaises(ValueError):
                control.configure(self.root,dict(configuration(),**{key:True}),
                                  True,'moss_plus',consensus=True,finish=True)
        control.configure(self.root,self.cfg,True,'moss_plus',consensus=True,finish=True)
        self.assertIs(self.cfg['print_finish'],True)
        control.configure(self.root,self.cfg,True,'moss_plus',consensus=True)
        self.assertNotIn('print_finish',self.cfg)
        self.cfg['print_finish'] = True
        control.configure(self.root,self.cfg,False,'legacy')
        self.assertEqual(self.cfg,configuration())

    def test_consensus_explicit_and_never_inherited(self):
        for value in (1, 'true', {}):
            with self.assertRaises(ValueError):
                control.configure(self.root,configuration(),True,'moss_plus',consensus=value)
        with self.assertRaises(ValueError):
            control.configure(self.root,configuration(),False,'moss_plus',consensus=True)
        control.configure(self.root,self.cfg,True,'moss_plus',consensus=True)
        self.assertIs(self.cfg['skin_consensus'],True)
        control.configure(self.root,self.cfg,True,'moss_plus')
        self.assertNotIn('skin_consensus',self.cfg)
        self.cfg['skin_consensus'] = True
        control.configure(self.root,self.cfg,False,'legacy')
        self.assertEqual(self.cfg,configuration())

    def test_consensus_then_handoff_to_remaining_checks(self):
        control.configure(self.root,self.cfg,True,'moss_plus',consensus=True)
        donor = dict(match=.91)
        def resolve(*args):
            self.assertIs(args[-2],donor)
            q = args[4].copy()
            q[4,9] = 90
            return q,dict(status='applied',changed=1)
        with patch('mip.skin_conflict_pass.refine',resolve),patch.object(
                control.limb_continuity,'refine',self.skin),patch.object(
                control.iris_review,'refine',self.iris):
            out,checks,state,proof = self.check(extra=({},{},{},donor))
        self.assertEqual(self.accepted,['applied','skin','eye'])
        self.assertEqual(checks,[1,1,1])
        self.assertEqual(proof['consensus'],dict(status='applied',changed=1))
        self.assertEqual((out[4,9,0],out[2,3,0],out[5,7,0]),(90,77,84))
        self.assertEqual(self.warnings,{})
        self.assertTrue(np.array_equal(self.color,self.original))
        self.assertIs(state,self.updated)

    def test_corrupt_consensus_is_isolated(self):
        control.configure(self.root,self.cfg,True,'moss_plus',consensus=True)
        def bad(*args):
            q = args[4].copy()
            q[0,0] = 55
            return q,dict(status='applied',changed=1)
        with patch('mip.skin_conflict_pass.refine',bad),patch.object(
                control.limb_continuity,'refine',self.skin),patch.object(
                control.iris_review,'refine',self.iris):
            out,checks,state,proof = self.check(extra=({},{},{},{}))
        self.assertEqual(self.accepted,['skin','eye'])
        self.assertEqual(self.warnings,dict(consensus='protected'))
        self.assertEqual(proof['consensus']['status'],'unavailable')
        self.assertEqual((out[0,0,0],out[2,3,0],out[5,7,0]),(107,77,84))
        self.assertIs(state,self.updated)

    def test_request_only(self):
        self.assertEqual(self.cfg['iris_profile'],self.rev)
        control.configure(self.root,self.cfg,False,'legacy')
        self.assertEqual(self.cfg,configuration())
        out,checks,state,proof = self.check()
        self.assertIs(out,self.color)
        self.assertIs(state,self.state)
        self.assertEqual((checks,proof),([],{}))

    def test_reject_incompatible_inputs(self):
        for key in ('fix_memory','character_studio','personal_guidance','format'):
            cfg = configuration()
            cfg[key] = True
            with self.assertRaises(ValueError):
                control.configure(self.root,cfg,True,'moss_plus')
        for mode,jpg in [('legacy',False),('moss',False),('moss_plus',True)]:
            with self.assertRaises(ValueError):
                control.configure(self.root,configuration(),True,mode,jpg=jpg)
        self.job['chapter']['approved'] = True
        with self.assertRaises(ValueError):
            self.check()

    def test_keep_first_pass_and_fresh_history(self):
        with patch.object(control.limb_continuity,'refine',self.skin),patch.object(
                control.iris_review,'refine',self.iris):
            out,checks,state,proof = self.check()
        self.assertEqual(self.accepted,['skin','eye'])
        self.assertEqual(checks,[1,1])
        self.assertIs(state,self.updated)
        self.assertEqual(self.warnings,{})
        self.assertTrue(np.array_equal(self.color,self.original))
        p = self.folder/'eyes/prior.png'
        self.assertEqual(proof['eyes']['prior'],digest(p))
        with Image.open(p) as original:
            prior = np.array(original)
        self.assertEqual((prior[2,3,0],prior[5,7,0]),(77,107))
        self.assertEqual((out[2,3,0],out[5,7,0]),(77,84))
        self.assertIn('limb_continuity',proof['review_code'])

    def test_reject_failed_eye_transaction(self):
        def corrupt(*args,**kwargs):
            img = args[4].copy()
            img[0,0,0] = 12
            return img,dict(status='eye',pixels=1,revision=self.rev),self.updated
        with patch.object(control.limb_continuity,'refine',self.skin),patch.object(
                control.iris_review,'refine',corrupt):
            out,checks,state,proof = self.check()
        self.assertEqual(self.accepted,['skin'])
        self.assertEqual(checks,[1])
        self.assertIs(state,self.state)
        self.assertEqual(self.warnings,dict(eyes='protected'))
        self.assertEqual((out[2,3,0],out[0,0,0]),(77,107))
        self.assertEqual(proof['eyes'],dict(status='unavailable'))

    def test_skip_missing_profile(self):
        self.active.return_value = None
        control.configure(self.root,self.cfg,True,'moss_plus')
        with patch.object(control.limb_continuity,'refine',self.skin),patch.object(
                control.iris_review,'refine') as call:
            out,checks,state,proof = self.check()
        call.assert_not_called()
        self.assertEqual(self.warnings,{})
        self.assertEqual(proof['eyes']['status'],'no-profile')
        self.assertEqual(out[2,3,0],77)
        self.assertIs(state,self.state)

    def test_block_swap_and_resume_prior(self):
        self.active.return_value = '0'*64
        with patch.object(control.limb_continuity,'refine',side_effect=ValueError('bad')),patch.object(
                control.iris_review,'refine') as call:
            out,checks,state,_ = self.check()
        call.assert_not_called()
        self.assertEqual(set(self.warnings),{'eyes','seams'})
        self.assertIs(out,self.color)
        self.assertEqual(checks,[])
        self.assertIs(state,self.state)

    def test_cancellation(self):
        with patch.object(control.limb_continuity,'refine',self.skin):
            with self.assertRaises(InterruptedError):
                self.check(stop=iter([False,True]).__next__)
            self.assertEqual(self.warnings,{})
        with patch.object(control.limb_continuity,'refine',side_effect=MemoryError):
            with self.assertRaises(MemoryError):
                self.check()


if __name__=='__main__':
    unittest.main()
