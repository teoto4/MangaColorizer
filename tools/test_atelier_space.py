"""Spatial conditioning. These tests require neither torch nor any models."""
from pathlib import Path
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import atelier_space as space, atelier_plan as plan


class Spatial(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.refs = [self.folder/name for name in ('a.png','b.png')]
        for p in self.refs:
            p.write_bytes(p.name.encode())
        self.inputs = dict(first='a',second='b',sides='left',cast='women',steps=24)
        self.job = plan.recipe(plan.validate(self.inputs),self.refs)

    def test_extra_head_needs_repetition(self):
        from mip import atelier_heads as heads

        known = [([1,1,24,32],.92),([28,5,50,31],.81)]
        third = ([52,3,75,31],.62)
        weak = ([51,5,76,31],.38)
        once = [known+[third,third],known+[weak],known]
        self.assertEqual(heads.inspect(once,2)['count'],2)
        twice = once[:2]+[known+[([51,5,76,31],.84)]]
        report = heads.inspect(twice,2)
        self.assertEqual((report['status'],report['count']),('extra',3))
        self.assertEqual(report['boxes'][1]['sides'],[1056,640])
        self.assertEqual(heads.inspect([[],[],[]],2)['status'],'no-extra-evidence')
        with self.assertRaises(ValueError):
            heads.inspect([known],2)

    def test_new_heads_block_identity_claim_even_if_two_faces_match(self):
        from mip import atelier_check

        q = dict(expected=2,status='measured',assignment_margin=.12,
                 faces=[dict(rotate=0,probability=.8,face=[x,0,x+32,36]) for x in (100,600)],
                 matches=[dict(face=i,reference=i,median=.04,face_cosine=.85) for i in range(2)])
        self.assertEqual(atelier_check.ownership(q,800),[0,1])
        for status in ('unavailable','extra'):
            q['heads'] = dict(status=status)
            self.assertIsNone(atelier_check.ownership(q,800))
            self.assertEqual(space.observation(self.job,q)['status'],'uncertain')

    def test_explicit_and_opt_in(self):
        self.assertEqual(self.job['sides'],'left')
        plain = plan.validate(dict(self.inputs,sides='off'))
        self.assertNotIn('sides',plan.recipe(plain,self.refs))
        other = plan.validate(dict(self.inputs,backbone='aesthetic',identity='char',sides='right'))
        ordered = plan.recipe(other,self.refs)
        self.assertEqual(space.parameters(ordered)['first'],'right')
        self.assertEqual(ordered['text'],plan.recipe(dict(other,sides='off'),self.refs)['text'])

    def test_unsupported(self):
        for bad in [dict(first='',second=''),dict(cast='woman',second=''),dict(look='art'),
                    dict(backbone='moss'),dict(second='a'),dict(sides=1),dict(sides='middle')]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                plan.validate(dict(self.inputs,**bad))
        self.refs[1].write_bytes(self.refs[0].read_bytes())
        with self.assertRaises(ValueError):
            space.parameters(self.job)

    def backend(self):
        snap = SimpleNamespace(_set_attn_state=lambda dm,state:state,
                               _rows_attention=lambda q,k,v,kv,sizes,biases,*ignored:biases)
        return snap,snap._set_attn_state,snap._rows_attention

    @staticmethod
    def attention(snap,tokens):
        return snap._rows_attention(SimpleNamespace(shape=(1,tokens,16),device='cpu'),None,None,
                                     None,[33,22],[.5,.5],[0])

    def test_measure_and_verify(self):
        snap,state,normal = self.backend()
        j = self.job
        with patch.object(space,'_maps',return_value=(.24,-.24)) as maps, space.route(snap,j) as trace:
            self.assertIsNone(snap._set_attn_state(0,None))
            for _ in range(j['steps']):
                self.assertEqual(snap._set_attn_state(0,{'cache':[]})['rows'],[0])
                for _ in range(28):
                    self.assertEqual(self.attention(snap,j['width']*j['height']//256),[.74,.26])
            maps.assert_called_once()
        self.assertIs(snap._set_attn_state,state)
        self.assertIs(snap._rows_attention,normal)
        p = self.folder/'out.png'
        p.write_bytes(b'output')
        space.receipt(p,j,trace)
        receipt = json.loads(p.with_suffix('.spatial.json').read_text('utf-8'))
        self.assertEqual(space.verify(j,receipt,trace['sha256']),trace)
        for key,bad in [('blocks',[27]*j['steps']),('tokens',0),('first','right'),('seed',73),
                        ('sha256','unknown'),('reference_tokens',[32]),('refs',trace['refs'][::-1])]:
            with self.subTest(field=key),self.assertRaises(ValueError):
                space.verify(j,dict(trace,**{key:bad}),trace['sha256'])
        self.refs[1].write_bytes(b'replaced')
        with self.assertRaises(ValueError):
            space.verify(j,receipt,trace['sha256'])

    def test_restore_on_failure(self):
        snap,state,normal = self.backend()
        with self.assertRaises(RuntimeError),space.route(snap,self.job):
            snap._set_attn_state(None,dict(cache=1))
            self.attention(snap,8)
        self.assertIs(snap._rows_attention,normal)
        self.assertIs(snap._set_attn_state,state)

    def test_refuse_short_run(self):
        snap,_,_ = self.backend()
        with space.route(snap,self.job) as trace:
            snap._set_attn_state(None,{'cache':True})
        with self.assertRaises(ValueError):
            space.verify(self.job,dict(trace,sha256='a'),'a')

    def test_dont_assume_assignment_from_prompt(self):
        d = dict(status='measured',expected=2,assignment_margin=.5,
                 faces=[dict(probability=.95,face=[x,30,x+130,230]) for x in (100,575)],
                 matches=[dict(face=i,reference=1-i,median=.023,face_cosine=.69) for i in range(2)])
        self.assertEqual(space.observation(self.job,d)['status'],'reversed')
        self.assertEqual(space.observation(dict(self.job,sides='right'),d)['status'],'consistent')
        d['assignment_margin'] = .001
        self.assertEqual(space.observation(self.job,d)['status'],'uncertain')


if __name__=='__main__':
    unittest.main()
