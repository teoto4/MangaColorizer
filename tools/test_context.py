"""Small offline regression tests. No weights, user annotations or GPU required."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))
from mip import color_engine as ce, color_sources, context_backends as back
from mip import context_color as color, context_gaps as gaps, context_scene as scene
from mip.runtime import digest


class Context(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.gray = np.full((300,300),180,np.uint8)
        self.gray[20:35] = 20
        self.rgb = np.stack([self.gray]*3,-1)
        self.panel = dict(id='one',rect=[0,0,300,300])
        self.cfg = dict(mode='chapter',chapter_review=True,personal_guidance=False,seed=42)
        self.job = dict(source=str(self.root/'input.png'),config=self.cfg,color_engine='context',
                        chapter=dict(guide={}),boxes=[[],[]],source_hash='test')
        self.empty = np.zeros_like(self.gray)
        self.lock = np.zeros_like(self.gray,bool)
        self.lock[60:70] = True
        self.trust = np.ones_like(self.gray,np.float32)
        self.ctx = color_sources.Context()

    def test_clean_only(self):
        self.assertEqual(ce.options(self.cfg,'context'),('context','flux'))
        for cfg,provider in [(self.cfg,'color-unet'),(dict(self.cfg,personal_guidance=True),'flux')]:
            with self.assertRaises(ValueError):
                ce.options(cfg,'context',provider)
        with self.assertRaises(ValueError):
            ce.compose(self.gray,self.rgb,self.rgb,self.rgb,self.lock,self.lock,'context')

    def test_cut_and_independence(self):
        self.ctx.begin(self.job)
        self.ctx.context_tracks['a'] = 1
        self.ctx.context_light = {'light':'night'}
        self.ctx.begin(self.job)
        self.assertTrue(self.ctx.context_tracks)
        self.ctx.begin(dict(self.job,independent=True))
        self.assertFalse(self.ctx.context_tracks)
        self.assertIsNone(self.ctx.context_light)
        self.ctx.context_tracks['b'] = 1
        self.ctx.begin(self.job)
        self.assertFalse(self.ctx.context_tracks)

    def test_lighting_transition(self):
        sample = lambda scores,dark,mean: dict(scores=scores,dark=dark,mean=mean)
        weak = sample([16,15,19],.19,144)
        night = sample([20,13,16],.48,119)
        strip = sample([12,19,17],.09,203)
        interior = sample([13,15,19],.18,169)
        routes = scene.decide([weak,night,strip,interior,weak])
        self.assertEqual([x['light'] for x in routes],
                         ['night','night','daylight','interior','unknown'])
        self.assertEqual(routes[0]['cue'],'neighbor')
        self.assertEqual(scene.decide([weak])[0]['strength'],0)
        self.assertNotEqual(routes[2]['segment'],routes[0]['segment'])
        pale = sample([20,13,16],.01,218)
        self.assertEqual(scene.decide([pale])[0]['light'],'unknown')

    def test_constrained_colours(self):
        mask = self.empty.copy()
        mask[:,:150] = color.SKIN
        cv = color.ab(self.rgb)
        out = color.lighting(self.gray,cv,mask,[self.panel],[dict(light='night',strength=1)],self.lock)
        self.assertLess(out[150,240,1],out[150,90,1])
        result = color.rebuild(self.rgb,out,self.gray,self.lock)
        same = self.lock | (self.gray<=32)
        np.testing.assert_array_equal(result[same],self.rgb[same])
        self.assertTrue(np.any(result[~same]!=self.rgb[~same]))

    def test_objects_and_strong_fabric(self):
        source = self.empty.copy()
        source[:,:130] = color.CLOTH
        source[:,250:] = color.OBJECT
        matte = np.empty_like(self.rgb)
        matte[:] = [0,255,0]
        matte[:,:130] = [0,0,255]
        base = np.full((300,300,2),15,'f')
        base[:,:130] = [1,-32]
        donor = np.full_like(base,14)
        labels = color.materials(source,base,donor,(matte,self.trust),colour_vote=source)
        self.assertTrue((labels[:,:120]==color.CLOTH).all())
        self.assertTrue((labels[:,150:240]==color.SKIN).all())
        self.assertTrue((labels[:,250:]==color.OBJECT).all())

    def test_gap_requires_two_votes_and_avoids_ink(self):
        labels = np.full_like(self.gray,color.SKIN)
        labels[160:] = color.CLOTH
        labels[130:190,135:176] = 0
        self.gray[165,155] = 15
        rgb = self.rgb.copy()
        rgb[:] = [232,179,161]
        for votes,expect in [(['skin','cloth'],False),(['skin','skin'],True)]:
            actual = labels.copy()
            rows,updates = gaps.inspect(self.gray,actual,[self.panel],self.lock,(rgb,self.trust),
                                        self.root,lambda:False,lambda *args:votes.pop(0))
            self.assertEqual(len(rows),1)
            self.assertEqual(bool(updates),expect)
            self.assertEqual(actual[165,155],0)
            self.assertEqual(actual[154,149]==color.SKIN,expect)
            np.testing.assert_array_equal(labels[labels!=0],actual[labels!=0])

    def test_missing_pack_keeps_precise(self):
        Image.fromarray(self.gray).save(self.job['source'])
        self.job['source_hash'] = digest(Path(self.job['source']))
        Image.fromarray(self.rgb).save(self.root/'color.png')
        base = self.rgb.copy()
        base[130:160,:,1] = 113
        report = dict(mode='precise',version=ce.VERSION)
        analysis = dict(graph={'panels':[self.panel]},owners=self.empty)
        with patch.object(ce,'analyze',return_value=analysis), patch.object(
                ce,'render',return_value=(base,self.empty,report)):
            out,_ = ce.publish_pass(self.gray,self.rgb,self.job,self.root,self.root,self.ctx,lambda:False)
        np.testing.assert_array_equal(out,base)
        self.assertIn('context_fallback',self.job['color_pass'])
        self.assertEqual(self.job['color_pass']['mode'],'precise')
        np.testing.assert_array_equal(np.array(Image.open(self.root/'color-engine/precise.png')),base)

    def test_reject_bad_model(self):
        (self.root/'Config').mkdir()
        directory = self.root/'models/context'
        directory.mkdir(parents=True)
        (directory/'one.bin').write_bytes(b'wrong')
        spec = dict(name='one.bin',bytes=5,sha256='0'*64)
        (self.root/'Config/context-weights.json').write_text(json.dumps({'pp':spec}))
        with self.assertRaises(ValueError):
            back.weights(self.root,['pp'],{})

    def test_inset_is_not_a_page(self):
        tiny = dict(id='child',rect=[120,210,280,260])
        with self.assertRaises(ValueError):
            color.check_coverage(self.gray.shape,[tiny]*9)
        self.assertEqual(color.check_coverage(self.gray.shape,[tiny,self.panel]),1)

    def test_vivid_colour_respects_different_hue(self):
        source = np.full((300,300,2),20,'f')
        blended = source*.5
        out = color.retain_chroma(source,blended,self.lock,self.empty)
        self.assertGreater(out[150,160,1],blended[150,160,1])
        np.testing.assert_array_equal(out[self.lock],blended[self.lock])
        np.testing.assert_array_equal(color.retain_chroma(source,-blended,self.lock,self.empty),-blended)

    def test_palette_does_not_cross_outfit_or_light(self):
        gray = self.gray
        owner = np.ones_like(gray)
        labels = np.full_like(gray,color.CLOTH)
        sample = np.full((300,300,2),12,'f')
        person = dict(face=[115,35,185,115],panel='one',identity='one',outfit='one',automatic=True)
        analysis = dict(people={1:person},graph=dict(panels=[self.panel]))
        state = {}
        def visit(colour,light):
            return color.palette(gray,colour,labels,owner,analysis,
                                 [dict(segment=1,light=light)],state,self.lock)[0]
        visit(sample,'daylight')
        other = sample-9
        self.assertTrue(np.any(visit(other,'daylight')!=other))
        np.testing.assert_array_equal(visit(other,'night'),other)
        person['outfit'] = 'two'
        np.testing.assert_array_equal(visit(other,'daylight'),other)


if __name__=='__main__':
    unittest.main()
