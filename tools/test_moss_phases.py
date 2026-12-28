"""Tiny numerical checks of the denoiser residual without importing the GPU worker."""
import importlib.util
import sys
import unittest
from types import SimpleNamespace
from pathlib import Path

sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'engine')]
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('Use the Studio interpreter for the phase hook checks')
import torch
from mip import moss_author_phases as m


def example():
    layer=torch.nn.Linear(2,2,bias=False)
    layer.weight.data.copy_(torch.eye(2))
    down=torch.tensor([[0.,1.]])
    up=torch.tensor([[1.],[0.]])
    model=SimpleNamespace(layers=[SimpleNamespace(proj={'test':layer})],_author_folded=True)
    pack=[(0,'test',down,up)]
    return layer,model,pack


class Schedule(unittest.TestCase):
    def test_scale(self):
        for name,lo,hi in [('early',.56,1.),('late',1.,.48),('strong-early',1.24,1.)]:
            rates=m.schedule(name)
            self.assertEqual(len(rates),30)
            self.assertEqual((rates[0],rates[-1]),(lo,hi))
            self.assertEqual(sorted(rates,reverse=lo>hi),rates)
            self.assertLess(max(abs(a-b) for a,b in zip(rates,rates[1:])),.1)
        with self.assertRaises(ValueError):
            m.schedule('custom')

    def test_denoising_only(self):
        layer,model,pack=example()
        x=torch.tensor([[2.,3.]])
        phase=m.Phase(pack,'strong-early')
        with torch.inference_mode():
            expected=layer(x)
            with phase.attach(model):
                for i,rate in enumerate(phase.rates):
                    output=layer(x)
                    self.assertTrue(torch.allclose(output,torch.tensor([[2+3*(rate-1),3.]])))
                    phase.observe(dict(i=i,sigma=1.-i/30))
            self.assertTrue(torch.equal(expected,layer(x)))
            self.assertEqual(len(phase.records),30)
            self.assertFalse(layer._forward_hooks)
            with self.assertRaises(ValueError):
                with phase.attach(model):
                    pass

    def test_callback_and_unwind(self):
        layer,model,pack=example()
        class Sampler:
            @staticmethod
            def sample_er_sde(guider,x,steps,callback):
                for i,sigma in enumerate(steps[:-1]):
                    layer(x)
                    callback(dict(i=i,sigma=sigma))
                return 'done'
        original=Sampler.sample_er_sde
        guider=SimpleNamespace(inner_model=SimpleNamespace(
            model_patcher=SimpleNamespace(model=SimpleNamespace(diffusion_model=model))))
        phase=m.Phase(pack,'late')
        hits=[]
        with torch.inference_mode(),phase.run(Sampler):
            answer=Sampler.sample_er_sde(guider,torch.ones(1,2),torch.arange(31),callback=hits.append)
        self.assertEqual(len(hits),30)
        self.assertEqual(answer,'done')
        self.assertIs(Sampler.sample_er_sde,original)
        self.assertFalse(layer._forward_hooks)

    def test_early_exception(self):
        layer,model,pack=example()
        with self.assertRaises(RuntimeError):
            with m.Phase(pack,'late').attach(model):
                raise RuntimeError('manual cancellation')
        self.assertFalse(layer._forward_hooks)

    def test_reject_incomplete_paths(self):
        layer,model,pack=example()
        with self.assertRaises(ValueError):
            m.Phase(pack,'early').observe({'i':0,'sigma':.9})
        with self.assertRaises(ValueError):
            with m.Phase(pack*2,'late').attach(model):
                pass
        model._author_folded=False
        with self.assertRaises(ValueError):
            with m.Phase(pack,'late').attach(model):
                pass
        self.assertFalse(layer._forward_hooks)


if __name__=='__main__':
    unittest.main()
