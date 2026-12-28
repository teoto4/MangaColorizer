"""CPU tests for the Studio internals, isolated from the editor and all study data."""
from pathlib import Path
import importlib.util
import tempfile
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('Run torch, VAE and decoder checks in Studio')
from studio_anima import torch,comfy,np,Image
from mip import moss_colour_head as ch
from mip import moss_colour_steer as steer
from moss_guided_render import cue,capture_latent


class PaletteLoss(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)

    def test_native_final_capture_is_private_and_optional(self):
        x=torch.randn(1,128,5,8)
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)
            def dummy(_,y):
                return y
            with patch.object(comfy.sd.VAE,'decode',dummy):
                with capture_latent(path,False) as off:
                    self.assertIs(comfy.sd.VAE.decode(None,x),x)
                self.assertFalse(off)
                with capture_latent(path,True) as stored:
                    self.assertIs(comfy.sd.VAE.decode(None,x),x)
                self.assertIs(comfy.sd.VAE.decode,dummy)
                self.assertEqual(stored['shape'],[1,128,5,8])
                self.assertTrue((path/stored['file']).is_file())
                with self.assertRaises(ValueError):
                    with capture_latent(path,True):
                        comfy.sd.VAE.decode(None,x)
                self.assertIs(comfy.sd.VAE.decode,dummy)

    def test_loss_and_gradient(self):
        f=ch.head().eval().requires_grad_(False)
        x=torch.randn(1,128,12,16)
        clean=torch.randn_like(x)
        sigma=torch.tensor([.625])
        residual=(x-clean)/sigma
        weight=torch.ones(1,1,12,16)
        truth=f(clean)
        exact=ch.penalty(f,residual,x,sigma,truth,weight)
        self.assertAlmostEqual(float(exact),0.,6)
        prediction=torch.randn_like(x,requires_grad=True)
        loss=ch.penalty(f,prediction,x,sigma,truth,weight)
        self.assertGreater(float(loss.detach()),0.)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertGreater(float(prediction.grad.norm()),0.)
        self.assertFalse(any(t.grad is not None for t in f.parameters()))

    def test_decoder_seal(self):
        rows=[(i,dict(chroma=torch.randn(1,2,9,10),pair=torch.randn(2,128,9,10))) for i in range(5)]
        with tempfile.TemporaryDirectory() as home:
            folder=Path(home)/'decoder'
            proof=ch.store(folder,dict(train=rows[:4],validation=rows[4:]),23,1,'key')
            f=ch.restore(folder,proof,'key')
            self.assertFalse(any(p.requires_grad for p in f.parameters()))
            self.assertFalse(f.training)
            self.assertRaises(ValueError,ch.restore,folder,proof,'different')
            self.assertRaises(ValueError,ch.restore,folder,dict(proof,hash='xx'),'key')

    def test_control_has_local_support(self):
        x=torch.randn(1,128,14,18)
        mask=torch.zeros(224,288,dtype=torch.bool)
        mask[32:112,16:96]=True
        axis=torch.randn(128,2,3,3)*.0004
        model=ch.head().eval().requires_grad_(False)
        h=steer.Regulator(model,axis,[(mask,[-6,-15])],1.)
        self.assertRaises(ValueError,steer.Regulator,model,axis,[(mask,[3,10]),(mask,[4,-7])],1.)
        untouched=x.clone()
        def result(s):
            return h(dict(denoised=x,sigma=torch.tensor([s])))
        self.assertIs(result(.99),x)
        self.assertIs(result(.01),x)
        z=result(.46)
        self.assertTrue(torch.equal(untouched,x))
        valid=steer.attention(mask)>0
        self.assertTrue(torch.equal(x[~valid.expand_as(z)],z[~valid.expand_as(z)]))
        self.assertGreater(float((x-z).norm()),0)
        self.assertEqual(len(h.observations),1)
        self.assertRaises(ValueError,steer.attention,mask[:-1])

    def test_measured_response(self):
        x=torch.randn(5,2,13,16)*10.
        true=torch.randn(128,2,3,3)*.002
        z=steer.response(x,true)
        axis=steer.directions(z,x)
        self.assertLess(float((axis-true).norm()),.01*float(axis.norm()))
        # A zero request must leave every channel unchanged.
        self.assertTrue(torch.equal(steer.response(x*0,axis),z*0))

    def test_vae_input_and_padding(self):
        with tempfile.TemporaryDirectory() as home:
            s,r=Path(home)/'s.png',Path(home)/'r.png'
            gray=np.full((17,30),177,'uint8')
            color=np.repeat(gray[...,None],3,axis=-1)
            color[-1,-1,2]=195
            Image.fromarray(gray).save(s)
            Image.fromarray(color).save(r)
            ref=torch.full((1,32,32,3),177/255)
            def capture(_,x):
                return x.clone()
            with patch.object(comfy.sd.VAE,'encode',capture):
                with cue(s,r) as calls:
                    result=comfy.sd.VAE.encode(None,ref)
                    self.assertAlmostEqual(float(result[0,-1,-1,2]),195/255,6)
                    self.assertAlmostEqual(float(ref[0,-1,-1,2]),177/255,6)
                    self.assertRaises(ValueError,comfy.sd.VAE.encode,None,ref)
                self.assertEqual(calls[0]['padded'],[32,32])
                self.assertEqual(calls[0]['changed'],1)
                self.assertIs(comfy.sd.VAE.encode,capture)
                with self.assertRaises(ValueError):
                    with cue(s,r):
                        comfy.sd.VAE.encode(None,ref*.7)
                with self.assertRaises(ValueError):
                    with cue(s,r):
                        comfy.sd.VAE.encode(None,torch.ones(1,32,64,3))
                self.assertIs(comfy.sd.VAE.encode,capture)


if __name__=='__main__':
    torch.set_num_threads(3)
    unittest.main()
