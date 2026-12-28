"""CPU-only Studio checks for matched palette training. No MOSS weights or private images."""
from pathlib import Path
import copy
import importlib.util
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('Palette loss uses the Studio interpreter')
import torch
from mip import moss_author_gamut as method,moss_colour_head as ch


def demo(n=7):
    pages=[dict(sha256=str(i),file=str(i)) for i in range(n)]
    view=[dict(source=row,group='train',cue=k%2==0) for row in pages for k in range(5)]
    return dict(pairs=view,split=dict(train=pages)),[(j,None) for j in range(len(view))]


class Exposure(unittest.TestCase):
    def test_rounds_balance_every_training_source(self):
        spec,data=demo()
        proposal=method.rounds(spec,data,28,732)
        self.assertEqual(proposal,method.rounds(spec,data,28,732))
        self.assertNotEqual(proposal,method.rounds(spec,data,28,733))
        self.assertEqual(len({r['index'] for r in proposal}),28)
        self.assertTrue(all(.16<=r['sigma']<=.993 for r in proposal))
        for turn in (1,2,3,4):
            chunk=[r for r in proposal if r['round']==turn]
            self.assertEqual(len(chunk),7)
            self.assertEqual({q['index']//5 for q in chunk},set(range(7)))
        for i in range(7):
            self.assertEqual(sum(r['cue'] for r in proposal if r['index']//5==i),2)

    def test_no_unplanned_control_and_no_duplicates(self):
        spec,data=demo()
        for bad in (data+data[:1],data[5:]):
            with self.assertRaises(ValueError):
                method.rounds(spec,bad,14,312)
        for key,value in [('group','test'),('cue',1),('source',{'sha256':'unknown'})]:
            alt=copy.deepcopy(spec)
            alt['pairs'][3][key]=value
            with self.assertRaises(ValueError):
                method.rounds(alt,data,14,312)


class TrainingSignal(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(723)
        self.reader=ch.head().eval().requires_grad_(False)
        self.tone=torch.zeros(1,2,16,16)
        self.tone[:,0,:8,:]=.7
        self.tone[:,1,8:,:]=-.6
        self.sample=dict(chroma=self.tone,pair=torch.randn(2,128,16,16))
        self.w=torch.ones(1,1,16,16)

    def test_neutral_colours_remain_separate(self):
        labels=method.labels(self.tone)
        self.assertEqual(len(labels.unique()),2)
        self.assertEqual(int(method.labels(torch.zeros_like(self.tone)).max()),0)
        self.assertEqual(int(method.labels(torch.zeros_like(self.tone)+.2).max()),1)

    def test_swatches_do_not_change_target_or_look_at_test(self):
        expected=self.tone.clone()
        method.attach(self.reader,dict(train=[(0,self.sample)]))
        entry=self.sample['swatch']
        self.assertFalse(entry['expected'].requires_grad)
        self.assertLess(float((entry['expected']-expected).abs().max()),.21)
        self.assertTrue(torch.equal(self.tone,expected))
        self.assertAlmostEqual(float(entry['weight'].mean()),1.,places=5)
        with self.assertRaises(ValueError):
            method.attach(self.reader,dict(test=[(0,self.sample)]))

    def test_region_and_edge_contrast_without_gaining_saturation(self):
        method.attach(self.reader,dict(validation=[(1,self.sample)]))
        entry=self.sample['swatch']
        x=entry['expected']
        measured=method.forecast(x,entry,self.w)
        self.assertAlmostEqual(float(measured),0.,places=5)
        for wrong in (x*1.52,x.flip(2),x*.5,-x,torch.zeros_like(x)):
            self.assertGreater(float(method.forecast(wrong,entry,self.w)),.02)

    def test_latent_gradient_reaches_estimated_velocity(self):
        method.attach(self.reader,dict(train=[(1,self.sample)]))
        guided=torch.randn(1,128,16,16,requires_grad=True)
        loss=method.penalty(self.reader,guided,torch.randn_like(guided),torch.tensor([.81]),
                            self.sample,self.w)
        loss.backward()
        self.assertTrue(torch.isfinite(guided.grad).all())
        self.assertGreater(float(guided.grad.norm()),0.)
        self.assertTrue(all(p.grad is None for p in self.reader.parameters()))


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
