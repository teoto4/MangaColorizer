"""Trajectory supervision invariants, without the GPU, private book, or sampler."""
from pathlib import Path
import importlib.util
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('Use the Studio interpreter for the author trajectory loss')
import torch
from mip import moss_author_trajectory as m


def demo(n=6):
    train=[dict(sha256=str(i)) for i in range(n)]
    pairs=[dict(source=row,group='train') for row in train for _ in range(2)]
    bank=dict.fromkeys(range(len(pairs)))
    split=dict(train=train,validation=[dict(sha256='v')],test=[],evaluation=[])
    return dict(pairs=pairs,split=split),bank,list(range(0,2*n,2))


def state():
    return dict(sigma=torch.tensor([.96,.88,.79,.68,.55,.35,.15]),
                x=torch.ones(7,128,4,3),clean=torch.zeros(7,128,4,3))


class Schedule(unittest.TestCase):
    def test_stratified_deterministic(self):
        args=demo()
        rows=m.select(*args,12,23,False)
        self.assertEqual(rows,m.select(*args,12,23,False))
        self.assertNotEqual(rows,m.select(*args,12,24,False))
        for i in args[2]:
            self.assertEqual([0,1],sorted(r['slot'] for r in rows if r['index']==i))
        self.assertEqual(len(m.select(*args,1,23,True)),1)

    def test_no_second_view_or_leaks(self):
        study,bank,ids=demo()
        for bad in (ids[:-1],ids+[1],ids[1:]+[3],ids+[77]):
            with self.assertRaises(ValueError):
                m.select(study,bank,bad,6,9,False)
        study['split']['test']=study['split']['train'][:1]
        with self.assertRaises(ValueError):
            m.select(study,bank,ids,6,9,False)

    def test_no_partial_epochs(self):
        for steps in (0,1,4,7,24):
            with self.assertRaises(ValueError):
                m.select(*demo(),steps,1,False)

    def test_invalid_grid_nan_and_time(self):
        data=state()
        m.validate_record(data,(4,3))
        with self.assertRaises(ValueError):
            m.validate_record(data,(3,4))
        for key in ('x','clean','sigma'):
            bad=state()
            bad[key][0]=float('nan')
            with self.assertRaises(ValueError):
                m.validate_record(bad,(4,3))
        data['sigma'][2]=.04
        with self.assertRaises(ValueError):
            m.validate_record(data,(4,3))

    def test_training_input_does_not_contain_print(self):
        record=dict(pair=torch.randn(2,128,4,3),weight=torch.ones(1,1,4,3),
                    importance=torch.ones(1,1,4,3))
        data=state()
        sample=m.batch(record,data,1,'cpu')
        record['pair'][1].fill_(float('nan'))
        other=m.batch(record,data,1,'cpu')
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(sample,other)))
        self.assertTrue(torch.equal(sample[1],record['pair'][:1].bfloat16()))
        self.assertTrue(torch.equal(sample[2],data['sigma'][1:2]))


class Supervision(unittest.TestCase):
    def loss(self,current,teacher,goal):
        def ab(point):
            return torch.tensor(point,dtype=torch.float32).reshape(1,2,1,1)
        p=ab(current).requires_grad_(True)
        v=m.residual(p,ab(teacher),ab(goal),torch.ones(1,1,1,1))
        v.backward()
        self.assertTrue(torch.isfinite(v) and torch.isfinite(p.grad).all())
        return float(v.detach()),p.grad.flatten().tolist()

    def test_match_stays_still(self):
        for c in ((0,0),(.5,.2),(-2.,1.)):
            v,g=self.loss(c,c,c)
            self.assertAlmostEqual(v,0,places=6)
            self.assertLess(max(map(abs,g)),1e-6)

    def test_improve_saturation_and_wrong_hue(self):
        _,g=self.loss((.2,.3),(.2,.3),(.7,1.3))
        self.assertLess(max(g),0)
        _,g=self.loss((1,0),(1,0),(0,1))
        self.assertLess(g[1],0)
        self.assertGreater(g[0],0)
        _,g=self.loss((1.1,0),(1.1,0),(.6,0))
        self.assertGreater(g[0],0)

    def test_wrong_direction_cannot_be_solved_by_desaturating_correct_hue(self):
        self.assertGreater(self.loss((.6,0),(1,0),(1.3,0))[0],
                           self.loss((1.,0),(1,0),(1.3,0))[0])

    def test_cap_disagreement(self):
        v1,_=self.loss((0,0),(0,0),(1,0))
        v2,_=self.loss((0,0),(0,0),(100,0))
        self.assertAlmostEqual(v1,v2,places=6)


if __name__=='__main__':
    unittest.main()
