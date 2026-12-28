"""Reference invariants and adapter isolation. Run with both project interpreters."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
VISION=importlib.util.find_spec('cv2') is not None
TORCH=importlib.util.find_spec('torch') is not None
if VISION:
    from moss_author_set import boxes,check_split,grayscale
    from moss_author_scores import metrics,verified
    from mip.runtime import digest
if TORCH:
    import torch
    from mip import moss_author as net


@unittest.skipUnless(VISION,'Main interpreter')
class PairTests(unittest.TestCase):
    def test_material_spread_ignores_pure_light_changes(self):
        from moss_author_track import region,dispersion
        centres=[[15,15],[50,15],[85,15]]
        patches=[np.full((32,104,3),v,np.uint8) for v in (80,150,240)]
        records=[region(p,centres) for p in patches]
        self.assertLess(dispersion(records)['mean'],.1)
        patches[2][:,:,0]=95
        records[-1]=region(patches[-1],centres)
        self.assertGreater(dispersion(records)['mean'],8)
        self.assertRaises(ValueError,region,patches[0],centres+[centres[0]])
        self.assertRaises(ValueError,region,patches[0],[[0,0]]+centres)

    def test_reference_preserves_grid_and_ink(self):
        image=np.arange(256,dtype='uint8')[None].repeat(64,0)[:,:,None].repeat(3,2)
        original=image.copy()
        for style in ('gray','screen','paper','ink'):
            scan=grayscale(image,style)
            self.assertEqual(scan.shape,image.shape[:2])
            self.assertTrue(np.all(scan[:,:30]==image[:,:30,0]))
            self.assertTrue(np.all(scan[:,247:]==image[:,247:,0]))
        self.assertTrue(np.array_equal(original,image))
        self.assertRaises(ValueError,grayscale,image,'unknown')

    def test_disjoint_pages(self):
        splits={key:[dict(sha256=key+'1'),dict(sha256=key+'2')] for key in ('train','validation','test')}
        check_split(splits)
        splits['test'].append(splits['train'][0])
        self.assertRaises(ValueError,check_split,splits)

    def test_native_crops(self):
        for mode in (False,True):
            for x,y,w,h in boxes(1280,1791,[560,672],mode):
                self.assertTrue(x>=0 and y>=0 and x+w<=1280 and y+h<=1791)
                self.assertEqual((w,h),(560,672))
        self.assertRaises(ValueError,boxes,540,650,(560,672),True)
        self.assertRaises(ValueError,boxes,560,680,(559,672),True)

    def test_measure_identity_and_shift(self):
        g=np.full((64,64),190,np.uint8)
        g[:,16:24]=0
        rgb=np.repeat(g[...,None],3,axis=-1)
        same=metrics(g,rgb,rgb)
        self.assertEqual(same['stroke_pct'],100.)
        self.assertEqual(same['ab_error'],0.)
        new=np.roll(rgb,4,axis=1)
        new[:,:,2]//=2
        test=metrics(g,new,rgb)
        self.assertLess(test['stroke_pct'],same['stroke_pct'])
        self.assertGreater(test['ab_error'],5.)
        self.assertRaises(ValueError,metrics,g,rgb[1:])

    def test_changed_receipt(self):
        import json
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)
            (path/'setup.json').write_text('{}')
            sub=path/'0'
            sub.mkdir()
            image=sub/'raw.png'
            image.write_bytes(b'old')
            meta=dict(index=0,scan='sample',raw=digest(image),setup=digest(path/'setup.json'))
            (sub/'accepted.json').write_text(json.dumps(meta))
            self.assertEqual(verified(path,0,dict(sha256='sample'))[0],image)
            self.assertRaises(ValueError,verified,path,0,dict(sha256='other'))
            image.write_bytes(b'new')
            self.assertRaises(ValueError,verified,path,0,dict(sha256='sample'))


@unittest.skipUnless(TORCH,'Studio interpreter')
class AdapterTests(unittest.TestCase):
    def test_chroma_penalty_is_zero_for_exact_or_orthogonal_predictions(self):
        from moss_author_train import colour_penalty
        x=torch.zeros(1,128,2,2)
        ref=x.clone()
        weight=torch.ones(1,1,2,2)
        sigma=torch.tensor([.77])
        axis=torch.eye(128)[:,:2]
        self.assertAlmostEqual(colour_penalty(x,ref,weight,sigma,axis).item(),0.)
        x[:,2]=2
        self.assertAlmostEqual(colour_penalty(x,ref,weight,sigma,axis).item(),0.)
        x[:,0]=1
        x.requires_grad_(True)
        loss=colour_penalty(x,ref,weight,sigma,axis)
        loss.backward()
        self.assertTrue((x.grad[:,0]>0).all())
        self.assertEqual(torch.count_nonzero(x.grad[:,2:]).item(),0)

    def test_render_refuses_empty_adapter_on_pages(self):
        from moss_author_render import render
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/'set.json').write_text('{}')
            opts=SimpleNamespace(run=None,step=None,group='pages')
            with self.assertRaisesRegex(ValueError,'No base regeneration'):
                render(folder,opts)

    def test_zero_and_gradient(self):
        torch.manual_seed(41)
        patch=net.Delta(12,18,4,'cpu')
        x=torch.randn((8,12))
        out=patch(x)
        self.assertEqual(out.abs().sum().item(),0.)
        out.sum().backward()
        self.assertGreater(patch.up.grad.norm().item(),0.)

    def test_layout(self):
        self.assertEqual(len(list(net.layout(8,8))),68)
        self.assertRaises(ValueError,net.verify_config,64,5)
        self.assertRaises(ValueError,net.verify_config,4,-1)

    def test_fold_matches_hook(self):
        layer=torch.nn.Linear(8,7,bias=False)
        model=SimpleNamespace(layers=[SimpleNamespace(proj={'o':layer})])
        x=torch.randn(8)
        a,b=torch.randn(4,8),torch.randn(7,4)
        delta=[(0,'o',a,b)]
        expected=layer(x)+.65*(b@(a@x))
        net.fold(model,delta,.65)
        self.assertTrue(torch.allclose(layer(x),expected,atol=1.e-5))
        self.assertRaises(ValueError,net.fold,model,delta,.5)

    def test_strength_guard(self):
        for value in (0,-1,1.51,float('nan')):
            self.assertRaises(ValueError,net.fold,object(),[1],value)

    def test_proof_and_frozen_targets(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp, patch.object(net,'CHANNELS',8):
            model=torch.nn.Module()
            model.layers=torch.nn.ModuleList()
            for _ in range(42):
                layer=torch.nn.Module()
                layer.proj=torch.nn.ModuleDict({'qkv':torch.nn.Linear(8,24,bias=False),'o':torch.nn.Linear(8,8,bias=False)})
                model.layers.append(layer)
            model.requires_grad_(False)
            bank,hooks=net.attach(model,38,4)
            self.assertEqual(len(hooks),8)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            file=Path(temp)/'version.safetensors'
            proof=net.save_lora(file,bank,38,4,'run',5)
            self.assertEqual(len(net.load_lora(file,proof)),8)
            self.assertRaises(ValueError,net.load_lora,file,dict(proof,run='other'))
            self.assertRaises(ValueError,net.load_lora,file,dict(proof,step=6))
            self.assertRaises(FileExistsError,net.save_lora,file,bank,38,4,'run',5)
            file.write_bytes(b'invalid')
            self.assertRaises(ValueError,net.load_lora,file,proof)


if __name__=='__main__':
    unittest.main()
