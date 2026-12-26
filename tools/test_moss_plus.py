"""Transactions and provenance of the opt-in MOSS+ pass. CPU only."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import color_engine as ce,color_sources,moss_color,moss_plus as lab, palette_memory as pm
from mip.runtime import digest


class Plus(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.g = np.full((288,224),169,'uint8')
        cv2.rectangle(self.g,(9,16),(220,258),18,2)
        cv2.line(self.g,(55,255),(98,32),32,3)
        cv2.circle(self.g,(95,135),64,17,5)
        self.rgb = np.stack([self.g]*3,-1)
        self.blank = np.zeros_like(self.g)
        self.lock = (self.g<=32)
        self.lock[25:37] = True
        self.work = self.root/'Logs/first/moss'
        self.work.mkdir(parents=True)
        Image.fromarray(self.g).save(self.work/'scan.png')
        Image.fromarray(self.rgb).save(self.work/'baseline.png')
        (self.work/'report.json').write_text('{}')
        self.p = dict(id='base',rect=[0,0,224,288])
        self.layout = dict(panels=[dict(self.p,parent='base')],texts=[],overlays=[],bodies=[])
        self.job = dict(source=str(self.work/'scan.png'),source_hash=digest(self.work/'scan.png'),
                        color_panels=[self.p],color_engine='moss_plus',color_generator='flux',
                        chapter={},personal_guidance=False,config=dict(personal_guidance=False,
                        fix_memory=False,chapter_review=True,mode='chapter',seed=35))
        self.old = dict(report_sha256=digest(self.work/'report.json'),alignment={},
                        baseline_sha256=digest(self.work/'baseline.png'),portraits=[])
        self.ctx = color_sources.Context()
        self.ctx.pigments = pm.Memory(4)
        self.info = dict(light=[dict(light='interior')])

    def invoke(self,stop=lambda:False):
        with patch.object(lab,'align',return_value=self.rgb):
            return lab.refine(self.root,self.work,self.g,self.rgb,self.rgb,self.lock,[self.p],self.rgb,
                              self.layout,self.blank,self.blank,self.job,self.info,self.old,self.ctx,stop)

    def test_isolated_mode(self):
        cfg = self.job['config']
        self.assertEqual(ce.options(cfg,'moss_plus'),('moss_plus','flux'))
        for p in (dict(personal_guidance=True),dict(fix_memory=True)):
            with self.assertRaises(ValueError):
                ce.options(dict(cfg,**p),'moss_plus')
        with self.assertRaises(ValueError):
            ce.options(cfg,'moss_plus','color-unet')

    def test_resets(self):
        ctx = self.ctx
        for change in (dict(independent=True),dict(chapter=dict(segment=9)),
                       dict(source=str(self.work/'other/a.png')),dict(review_scene=dict(cut='cut'))):
            ctx.begin(self.job)
            ctx.pigments = pm.Memory(1)
            ctx.begin(dict(self.job,**change))
            self.assertIsNone(ctx.pigments)
        ctx.begin(self.job)
        ctx.pigments = pm.Memory(5)
        ctx.begin(self.job)
        self.assertEqual(ctx.pigments.offset,5)

    def test_optional_pack_failure(self):
        with (patch.object(lab.portrait_angles,'survey',side_effect=FileNotFoundError('missing')),
                patch.object(lab,'decode',side_effect=ValueError('bad weight'))):
            out,meta,next_state = self.invoke()
        self.assertEqual(meta['warnings'],{'angles':'missing','materials':'bad weight'})
        self.assertEqual(meta['model']['status'],'unavailable')
        self.assertEqual(self.ctx.pigments.offset,4)
        self.assertEqual(next_state.offset,5)
        np.testing.assert_array_equal(out,self.rgb)
        f = self.work/'plus'
        self.assertEqual(meta['report_sha256'],digest(f/'report.json'))
        record = json.loads((f/'report.json').read_text('utf8'))
        for n,sha in record['maps'].items():
            self.assertEqual(sha,digest(f/(n+'.png')))
        self.assertTrue(all(c['passed'] for c in record['checks']))
        self.assertEqual(record['light']['rows'][0]['light'],'interior')

    def test_rejects_bad_baseline_and_no_state_leak(self):
        self.old['baseline_sha256'] = 'bad'
        with patch.object(lab.portrait_angles,'survey',return_value=([],[])):
            with self.assertRaisesRegex(ValueError,'Изменились'):
                self.invoke()
        self.assertFalse((self.work/'plus/report.json').exists())
        self.assertEqual(self.ctx.pigments.offset,4)

    def test_no_guidance_or_fix(self):
        self.job['config']['fix_memory'] = True
        with self.assertRaises(ValueError):
            self.invoke()
        self.job.update(personal_guidance=True,config=dict(fix_memory=False))
        with self.assertRaises(ValueError):
            self.invoke()
        self.assertFalse((self.work/'plus').exists())

    def test_abort(self):
        with self.assertRaises(InterruptedError):
            self.invoke(lambda:True)
        for exc in (InterruptedError(),MemoryError()):
            with self.assertRaises(type(exc)):
                lab._optional({},'test',lambda:(_ for _ in ()).throw(exc),None)

    def test_changed_luma_and_locked_tint(self):
        for value in ([10,10,10],[173,167,169]):
            b = self.rgb.copy()
            b[29,111] = value
            with self.assertRaises(ValueError):
                lab.final(self.g,self.rgb,self.rgb,b,self.lock,[self.p],lambda:False)

    def test_already_aligned_donor_has_no_method_key(self):
        record = dict(selected=.95,aligned=False,raw=.95)
        with patch.object(lab.registration,'align',return_value=(self.rgb,record)):
            self.assertIs(lab.align(self.g,self.rgb,record),self.rgb)
            with self.assertRaises(ValueError):
                lab.align(self.g,self.rgb,dict(method='wide',selected=.95))

    def test_reject_unrepeatable_alignment(self):
        first = dict(method='wide',selected=.45)
        with patch.object(lab.registration,'align',return_value=(self.rgb,first)):
            with self.assertRaises(ValueError):
                lab.align(self.g,self.rgb,dict(method='wide',selected=.69))
            with patch.object(lab.moss_detail,'retry',return_value=None):
                with self.assertRaises(ValueError):
                    lab.align(self.g,self.rgb,dict(method='local-retry',selected=.69))

    def test_direct_publish_rejects_dirty_configuration(self):
        self.job['config']['personal_guidance'] = True
        with self.assertRaises(ValueError):
            moss_color.publish(self.root,self.work,self.g,self.rgb,self.job,{},self.ctx,lambda:False,{})


if __name__=='__main__':
    unittest.main()
