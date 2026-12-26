"""Regression tests for the optional, source-only second portrait pass."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys
import json
from io import BytesIO

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import cast_recheck as cr, portrait_judge as pj
from mip.runtime import digest


def rows(n=4):
    return [dict(id=str(n),face_score=.83,face=[8,9,18,21],head=[5,6,25,26],
                 offset=n+1,page=f'page-{n}') for n in range(n)]


def trial(a,b,*labels):
    return dict(left=a,right=b,answers=[dict(answer=k) for k in labels])


class TestPairs(unittest.TestCase):
    def test_all_edges_required(self):
        items = rows(3)
        units = [(0,),(1,),(2,)]
        passed = ('SAME','SAME')
        votes = [trial(0,1,*passed),trial(1,2,*passed)]
        for extra in ([],[trial(0,2,'SAME','UNSURE')],[trial(0,2,'DIFFERENT')],[trial(0,2,'SAME')]):
            result = cr.unite(items,units,votes+extra)
            self.assertEqual([o['members'] for o in result],[['0','1'],['2']])
        result = cr.unite(items,units,votes+[trial(0,2,*passed)])
        self.assertEqual(len(result),1)
        self.assertEqual(len(result[0]['parents']),3)
        self.assertEqual(result[0]['status'],'hypothesis')

    def test_affinity_veto(self):
        values = np.full((4,4),.11)
        units = [(0,1),(2,3)]
        for d in (1.,.90,.46,np.nan):
            cost=values.copy()
            cost[0,2]=d
            self.assertFalse(cr.plan(rows(),units,cost)[1])
        self.assertFalse(cr.plan(rows(),units,np.full((4,4),.14))[1])
        self.assertEqual(len(cr.plan(rows(),units,values)[1]),1)

    def test_priority_robust_to_outlier(self):
        # Both rows qualify. The first is a better match for most of the views.
        cost = np.ones((5,5))
        cost[0,2:] = [.10,.10,.26]
        cost[1,2:] = [.13,.13,.13]
        _,tests = cr.plan(rows(5),[(0,),(1,),(2,3,4)],cost)
        self.assertEqual([(t['left'],t['right']) for t in tests],[(0,2),(1,2)])

    def test_flip_and_wider_single(self):
        def tile(value):
            return (Image.new('L',(294,294),value),Image.new('L',(256,256),value),
                    Image.new('L',(256,256),value+5))
        samples = {0:tile(30),1:tile(70),2:tile(200)}
        x = Image.open(BytesIO(cr.panel(samples,[0,1],[2])))
        y = Image.open(BytesIO(cr.panel(samples,[0,1],[2],True)))
        self.assertEqual(x.size,(598,294))
        self.assertEqual(y.size,(522,518))
        self.assertEqual([x.getpixel(i)[0] for i in ((1,1),(320,1))],[30,200])
        self.assertEqual([y.getpixel(i)[0] for i in ((1,1),(310,1),(1,300),(310,300))],[200,30,205,70])

    def test_source_has_changed(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/'untrusted.png'
            Image.new('L',(32,32),143).save(f)
            items = rows(1)
            items[0]['page'] = digest(f)
            self.assertEqual(cr.views([f],items,[(0,)],{0})[0][0].size,(294,294))
            f.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                cr.views([f],items,[(0,)],{0})

    def test_empty_seed_no_model(self):
        info = dict(proof={})
        with patch.object(pj,'worker',side_effect=AssertionError):
            with cr.scorer(ROOT,[],info,lambda *a:None,lambda:False) as evaluate:
                self.assertEqual(evaluate([],[],[]),[])
                self.assertEqual(len(evaluate(rows(1),[[1]],[{}])),1)
        self.assertEqual(len(info['comparisons']),2)
        self.assertNotIn('runtime',info['proof']['recheck'])

    def test_io_bound(self):
        self.assertLessEqual(cr.PAIR_LIMIT,96)
        with self.assertRaises(ValueError):
            cr.square(Image.new('L',(60,80)),[10,-1,50,59],.08,256)


class TestReader(unittest.TestCase):
    def test_exact_answer_only(self):
        for text,reason,want in [('Same.','stop','SAME'),('Different','stop','DIFFERENT'),
                                 ('SAME','length','UNSURE'),('SAME and others','stop','UNSURE'),
                                 ('','stop','UNSURE'),(None,'stop','UNSURE')]:
            result = {'choices':[{'finish_reason':reason,'message':{'content':text}}]}
            self.assertEqual(pj.parse(result),want)

    def test_private_request(self):
        obj = pj.payload('foo',b'png','prompt')
        self.assertEqual(obj['temperature'],0)
        self.assertFalse(obj['cache_prompt'])
        self.assertEqual(obj['max_tokens'],22)
        self.assertNotIn('http',json.dumps(obj))
        args = pj.options(15220,'foo',dict(model='x',vision='y'))
        self.assertIn('--offline',args)
        self.assertIn('--no-webui',args)
        self.assertEqual(args[args.index('--host')+1],'127.0.0.1')
        self.assertNotIn('api-key',str(args))

    def test_missing_pack_and_interrupt(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(pj.available(Path(d)))
            with self.assertRaises(InterruptedError):
                with pj.worker(Path(d),lambda:True):
                    self.fail('Launched after interruption')


if __name__=='__main__':
    unittest.main()
