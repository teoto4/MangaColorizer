"""Second-source colour arbitration on synthetic drawings. No weights."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import moss_light as ml, moss_second as job, surface_warmth as sw
from mip.runtime import digest


class Evidence(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        s = 256
        self.grey = np.full((s,s),198,'uint8')
        self.image = np.full((s,s,3),(147,149,181),'uint8')
        self.image[::19,:] = 21
        self.lock = np.zeros_like(self.grey,bool)
        self.lock[:,17:23] = True
        self.lock[::19,:] = True
        self.mask = np.ones_like(self.grey)
        self.features = np.full((16,16,4),(.05,.81,.04,.10),'f')
        self.base = np.full_like(self.image,(197,166,153))
        self.warm = np.full_like(self.image,(246,187,154))
        self.panels = [dict(id='left',rect=[0,0,128,256]),dict(id='right',rect=[128,0,256,256])]
        self.lights = [dict(panel='left',light='night'),dict(panel='right',light='interior')]

    def view(self):
        return sw.View(self.grey,self.image,self.lock,self.panels,self.lights,self.mask,self.features,(256,256))

    def test_only_text_boxes(self):
        data = dict(texts=[dict(score=.85,rect=[25,30,225,230],caption='private'),
                           dict(score=.25,rect=[30,25,40,44])],private='secret')
        geometry = job.lettering((300,400),(800,600),data)
        self.assertEqual(geometry['items'],[dict(label='text',caption='text',bbox=[-240,-350,160,50])])
        self.assertNotIn('private',job.text(geometry))
        self.assertNotIn('secret',job.text(geometry))
        for bad in [dict(geometry,instruction='x'),dict(geometry,items=[dict(bbox=[-20,2,3,2000])]),
                    dict(geometry,items=[dict(geometry['items'][0],caption='y')])]:
            with self.assertRaises(ValueError):
                job.text(bad)

    def test_locks_night_colour_value_and_input(self):
        self.grey[:,119:128] = 15
        self.image[:,119:128] = 15
        self.lock[:,119:128] = True
        before = self.image.copy()
        view = self.view()
        self.assertTrue(view.preflight()['needed'])
        out,report = view.apply(self.base,self.warm)
        self.assertGreater(report['changed'],18000)
        self.assertEqual(report['accepted'],1)
        self.assertTrue(np.all(ml.luma(out)==ml.luma(before)))
        self.assertTrue(np.array_equal(before,self.image))
        self.assertTrue(np.array_equal(before[:,:128],out[:,:128]))
        self.assertTrue(np.array_equal(before[self.lock],out[self.lock]))
        self.assertGreater(int(out[140,180,0]),int(out[140,180,2]))

    def test_no_visible_gutter(self):
        # A proposed cut is unsupported where both panels are visually identical.
        out,report = self.view().apply(self.base,self.warm)
        self.assertIs(out,self.image)
        self.assertIn('flat-cut',report['regions'][0]['veto'])

    def test_material_veto(self):
        for kind in (3,10,12):
            self.mask[:]=kind
            v = self.view()
            self.assertFalse(v.preflight()['needed'])
            self.assertIs(v.apply(self.base,self.warm)[0],self.image)
        self.mask[:] = 1
        self.features[:] = (.07,.18,.7,.05)
        self.assertIs(self.view().apply(self.base,self.warm)[0],self.image)

    def test_disagree_or_tiny(self):
        v = self.view()
        for source in (self.image,np.full_like(self.image,255),np.full_like(self.image,0)):
            self.assertIs(v.apply(self.base,source)[0],self.image)
        tiny = self.image.copy()
        tiny[90:95,162:167] = self.warm[90:95,162:167]
        self.assertIs(v.apply(self.base,tiny)[0],self.image)

    def test_skip_warm_page_without_render(self):
        self.image[:] = self.base
        self.assertFalse(self.view().preflight()['needed'])
        self.image[:] = 0
        self.assertIs(self.view().apply(self.base,self.warm)[0],self.image)

    def test_avoid_internal_border(self):
        # A proposed patch in the middle of an otherwise uniform cool field.
        self.mask[:] = 10
        self.mask[75:172,157:217] = 0
        v = self.view()
        out,report = v.apply(self.base,self.warm)
        self.assertTrue(v.preflight()['needed'])
        self.assertIs(out,self.image)
        self.assertIn('flat-cut',report['regions'][0]['veto'])

    def test_reject_bad_evidence(self):
        self.features[0,0,0] = np.nan
        with self.assertRaises(ValueError):
            self.view()
        self.features[0,0,0] = 0
        with self.assertRaises(ValueError):
            self.view().apply(self.base,self.warm[2:])

    def test_receipt_binds_all_inputs(self):
        d = self.folder
        Image.fromarray(self.grey).save(d/'scan.png')
        Image.fromarray(self.warm).save(d/'raw.png')
        (d/'geometry.json').write_text('{}',encoding='utf8')
        scan = digest(d/'scan.png')
        boxes = digest(d/'geometry.json')
        proof = dict(source=scan,sha256=digest(d/'raw.png'),manifest='v1',seed=7,layers=252,
                     steps=16,cfg=3,sampler='er_sde',second='v5',adapter=job.ADAPTER,
                     text=dict(mode=job.VERSION,geometry=boxes),
                     reference_shapes=[[1,42,2,256,3072]],calls=[16,16])

        def check(**updates):
            (d/'raw.json').write_text(json.dumps(dict(proof,**updates)),encoding='utf8')
            return job.load_result(d,'v5','v1',scan,boxes,(256,256))

        self.assertTrue(np.array_equal(check()[0],self.warm))
        for bad in [dict(calls=[1,16]),dict(reference_shapes=[]),dict(source='old'),
                    dict(text={}),dict(adapter='old'),dict(steps=50),dict(sha256='x')]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check(**bad)
        (d/'geometry.json').write_text('[]',encoding='utf8')
        with self.assertRaises(ValueError):
            check()


if __name__=='__main__':
    unittest.main()
