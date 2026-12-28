"""Small paired-view loss checks in Studio. No private inputs or hardware required."""
from pathlib import Path
import copy
import importlib.util
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('Paired author views use the Studio interpreter')
import torch
from mip import moss_author_paired as m


def demo(n=5):
    train=[dict(sha256=str(i),file=str(i)) for i in range(n)]
    pairs=[dict(source=row,page=i,group='train',crop=[j*8,j*3,176,160],
                mode='gray' if j==0 else 'print',cue=j>0)
           for i,row in enumerate(train) for j in range(3)]
    split=dict(train=train,validation=[dict(sha256='v')],test=[],evaluation=[])
    return dict(pairs=pairs,split=split),[(j,None) for j in range(len(pairs))]


class Schedule(unittest.TestCase):
    def test_rounds_balance_and_reverse(self):
        study,bank=demo()
        before=copy.deepcopy(study)
        rows=m.rounds(study,bank,10,7)
        self.assertEqual(study,before)
        self.assertEqual(rows,m.rounds(study,bank,10,7))
        self.assertNotEqual(rows,m.rounds(study,bank,10,6))
        self.assertEqual({(q['index'],q['other'])for q in rows[:5]},
                         {(q['other'],q['index'])for q in rows[5:]})
        self.assertEqual(len({q['index']//3 for q in rows[:5]}),5)
        for q in rows:
            self.assertLess(q['observer'],q['sigma'])
            self.assertEqual(q['index']//3,q['other']//3)
            self.assertEqual(abs(q['index']-q['other']),1)

    def test_no_holdout_or_repeat(self):
        study,bank=demo()
        for change in (
                lambda s:s['split']['test'].append(s['split']['train'][0]),
                lambda s:s['pairs'][3].update(group='validation'),
                lambda s:s['pairs'][0].update(crop=[900,2,128,128]),
                lambda s:s['pairs'][1].update(crop=[0,0,131,128]),
                lambda s:s['pairs'][1].update(page=8,source=s['split']['validation'][0])):
            case=copy.deepcopy(study)
            change(case)
            with self.assertRaises(ValueError):
                m.rounds(case,bank,10,7)
        for rows,count in ((bank,11),(bank[:-3],8),(bank+bank[:1],9)):
            with self.assertRaises(ValueError):
                m.rounds(study,rows,count,3)


class Colour(unittest.TestCase):
    def test_subcell_registration(self):
        # The two scalar fields are absolute position, so the exact answer is known.
        ix=torch.arange(10)*16+8
        iy=torch.arange(13)*16+8
        gy,gx=torch.meshgrid(iy,ix,indexing='ij')
        fields=torch.stack((gx+9,gy+19))[None].float()
        value,valid=m.align(fields,[44,3,144,176],[9,19,160,208])
        y,x=torch.meshgrid(iy[:11],ix[:9],indexing='ij')
        truth=torch.stack((x+44,y+3))[None]
        self.assertGreater(int(valid.sum()),20)
        self.assertLess(float(((value-truth).abs()*valid).max()),.0001)
        self.assertFalse(valid[0,0,0].any())
        self.assertFalse(valid[0,0,:,-1].any())

    def loss(self,estimate=1.6,target=.65,peer=.67,reference=.65,offset=0):
        values=[torch.full((1,2,11,11),v,requires_grad=True) for v in (estimate,target,peer,reference)]
        choice=dict(box=[0,0,176,176],peer_box=[offset,0,176,176])
        loss,stats=m.consistency(*values,torch.ones(1,1,11,11),choice)
        loss.backward()
        return loss.item(),stats,values

    def test_only_learner_gets_gradients(self):
        loss,stats,data=self.loss()
        self.assertGreater(loss,.01)
        self.assertEqual(stats['correctable'],81)
        self.assertTrue((data[0].grad[0,:,1:-1,1:-1]>0).all())
        self.assertFalse(data[0].grad[0,:,0].any())
        self.assertTrue(all(x.grad is None for x in data[1:]))

    def test_peer_is_not_a_label(self):
        # The observer knows the colour approximately but is biased. Never copy it.
        first,_,_=self.loss(peer=.68)
        other,_,_=self.loss(peer=.62)
        self.assertAlmostEqual(first,other,places=5)

    def test_abstain_without_reliable_support(self):
        for opts in (dict(offset=180),dict(reference=.29),dict(target=.03,reference=.03),
                     dict(peer=1.6),dict(estimate=.63),dict(peer=1.20)):
            loss,stats,data=self.loss(**opts)
            self.assertEqual(stats['correctable'],0)
            self.assertEqual(loss,0)
            self.assertEqual(data[0].grad.norm().item(),0)


if __name__=='__main__':
    unittest.main()
