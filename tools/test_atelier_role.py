"""Role Ref contracts without network, GPU, real references or a knowledge database."""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import atelier, atelier_plan as plan, atelier_pose as pose
from mip import atelier_store as store, role_assets as role
from mip.runtime import digest


class Role(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        (self.root/'Config').mkdir()
        shutil.copyfile(ROOT/role.MANIFEST,self.root/role.MANIFEST)
        self.folder = self.root/'study'
        self.folder.mkdir()
        self.request = plan.validate(dict(first='head',gesture='dance',count=2,steps=28))
        self.illus = dict(head=Image.new('RGB',(90,140),'green'),dance=Image.new('RGB',(90,120),'blue'))

    def source(self,root,groups,token):
        return self.illus[token].copy(),dict(kind='generation',id=token,adult=False,cast='woman')

    def make(self):
        with patch.object(store,'source',side_effect=self.source):
            refs = store.store_sources(self.root,{},self.request,self.folder)
        jobs,_ = atelier.plan_batch(self.root,self.request,self.folder,refs)
        return jobs

    def test_batch_has_one_identity_in_scoring(self):
        a,b = self.make()
        self.assertEqual(a['engine'],'role31')
        self.assertEqual(a['seed']+1,b['seed'])
        self.assertEqual([a['width'],a['height']],[1024]*2)
        self.assertNotIn('head and shoulders',a['text'])
        self.assertEqual(atelier.compact(a)['refs'],['first.png'])
        self.assertEqual(a['geometry'],b['geometry'])
        x,y = role.inputs(a,self.folder)
        self.assertEqual(digest(x),a['geometry']['first'])
        with Image.open(y) as sample:
            self.assertEqual(sample.size,(120,120))
            self.assertEqual(sample.getpixel((14,10)),(248,248,248))
            self.assertEqual(sample.getpixel((15,10)),(0,0,255))

    def test_no_implicit_competing_controls(self):
        for bad in (dict(first=''),dict(gesture='head'),dict(media='looks'),dict(backbone='moss'),
                    dict(backbone='aesthetic'),dict(cast='couple',second='other'),dict(body={}),
                    dict(look='paint'),dict(gesture='x'*181),dict(gesture=False),dict(identity='cs')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                plan.validate(dict(self.request,**bad))
        normal = plan.validate(dict(first='a'))
        self.assertEqual(plan.recipe(normal,['a'])['engine'],'snap3')
        self.assertEqual(plan.recipe(plan.validate({}),[])['engine'],'anima')

    def test_wardrobe_directions_are_independent(self):
        def prompt(outfit):
            return plan.recipe(plan.validate(dict(self.request,outfit=outfit)),['first.png'])['text']
        self.assertIn(' or a tailored',prompt('formal'))
        self.assertIn('sleeveless',prompt('gown'))
        self.assertNotIn('suit',prompt('gown'))
        self.assertIn('black trousers',prompt('suit'))
        self.assertNotIn('evening dress',prompt('suit'))
        self.assertNotIn('gown',prompt('suit'))
        self.assertIn('white dress shirt',prompt('suit'))

    def test_swapped_or_changed_files_fail(self):
        a,_ = self.make()
        for bad in (dict(refs=[str(self.folder/'gesture.png')]),dict(width=832),
                    dict(engine='snap3'),dict(two_characters=True)):
            with self.assertRaises(ValueError):
                role.inputs(dict(a,**bad),self.folder)
        (self.folder/'gesture.png').write_bytes(b'different')
        with self.assertRaises(ValueError):
            role.inputs(a,self.folder)

    def test_no_hidden_cast_or_mature_sources(self):
        for meta in (dict(kind='card'),dict(kind='generation',cast='women'),dict(kind='generation',adult=True)):
            with self.subTest(meta=meta), patch.object(store,'source',return_value=(self.illus['dance'],meta)):
                with self.assertRaises(ValueError):
                    store.store_sources(self.root,{},self.request,self.folder)

    def test_signed_call_trace(self):
        a,_ = self.make()
        trace = dict(a['geometry'],hits=28,calls=28,blocks=28,identity=True,pose=True,role='3.1',sha256='xyz')
        self.assertEqual(role.receipt(a,trace,'xyz'),trace)
        for key,bad in dict(identity=False,pose=False,hits=27,calls=29,blocks=12,first='bad',
                            gesture='bad',role='2.0',adapter='bad',sha256='bad').items():
            with self.subTest(field=key),self.assertRaises(ValueError):
                role.receipt(a,dict(trace,**{key:bad}),'xyz')

    def test_manifest_and_receipt_boundaries(self):
        spec = role.specification(self.root)
        self.assertEqual(len(spec['files']),10)
        spec['files']['../../foreign.py'] = dict(bytes=1,sha256='f'*64)
        store.write(self.root/role.MANIFEST,spec)
        with self.assertRaises(ValueError):
            role.specification(self.root)
        with self.assertRaises(ValueError):
            role.check_file(self.root/'foreign',dict(bytes=3,sha256='f'*64))

    def test_invisible_reference_joints_do_not_score(self):
        pts = np.ones((17,3),'f')
        pts[:,:2] *= 54
        pts[5,:2] = 15
        pts[9,2] = 0
        with patch.object(pose,'detect',return_value=(0,pts)):
            sample = pose.measure(Image.new('RGB',(1024,1024)),dict(points=[[54,54]]*17),uncertain=[0,5,8,9])
        self.assertEqual(sample['hits'],9)
        self.assertEqual(sample['visible'],9)
        self.assertEqual(sample['of'],9)
        self.assertEqual(sample['limbs'].count('skip'),3)
        self.assertEqual(sample['penalty'],0)


if __name__=='__main__':
    unittest.main()
