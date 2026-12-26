"""Atelier scene preparation never implicitly submits a render."""
import contextlib
import hashlib
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from mip import atelier,atelier_director as ad,atelier_plan,portrait_judge as judge


SCENE = dict(text='Она наливает чай. Окно справа.',cast='woman',method='body')
ANSWER = 'She pours tea from a small teapot into the cup.'


def result(text=ANSWER,reason='stop'):
    return {'choices':[{'message':{'content':text},'finish_reason':reason}]}


@contextlib.contextmanager
def mock_worker(root,stop,*,make_body,read_reply):
    def call(instruction,prompt):
        query = make_body('local',instruction,prompt)
        if 'image' in str(query) or query['messages'][-1]['content']!='Cast: one adult woman. Brief: '+SCENE['text']:
            raise AssertionError('Expected only local cast and text')
        return dict(image=hashlib.sha256(instruction).hexdigest(),
                    prompt=hashlib.sha256(prompt.encode()).hexdigest(),answer=read_reply(result()))
    yield call,{'model':'fixture'}


class Director(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_strict_input(self):
        for item in [None,{},dict(SCENE,cast=[]),dict(SCENE,method=''),
                     dict(SCENE,id='hello'),dict(SCENE,text=' '),dict(SCENE,text='\0'),
                     dict(SCENE,text='а'*1201),dict(SCENE,text='test <image>'),dict(SCENE,text='http://x')]:
            with self.subTest(item=str(item)[:30]),self.assertRaises(ValueError):
                ad.prepare(item)
        self.assertEqual(set(ad.CAST),set(atelier_plan.MENU['cast']))
        for k in ad.CAST:
            for m in ad.RULES:
                self.assertEqual(ad.prepare(dict(SCENE,cast=k,method=m))['cast'],k)

    def test_data_minimization(self):
        text = 'Test prompt'
        req = ad.payload('local',b'Test',text)
        self.assertEqual(req['messages'],[dict(role='system',content='Test'),dict(role='user',content=text)])
        self.assertFalse(req['cache_prompt'])
        self.assertEqual(req['temperature'],0)
        self.assertEqual(req['max_tokens'],168)

    def test_parse_rejects_bad_or_incomplete_reply(self):
        for value in [result(None),result('just a label'),result(ANSWER,'length'),
                      result('<script>'+ANSWER),result(ANSWER+' https://click'),
                      result('ф'*77),result('x'*681),result('*'*23)]:
            with self.assertRaises(ValueError):
                ad.parse(value)
        self.assertEqual(ad.parse(result(' “'+ANSWER+'” ')),ANSWER)

    def test_hypothesis_preserves_source(self):
        with patch.object(judge,'worker',mock_worker):
            item = ad.propose(self.root,SCENE,lambda:False)
        self.assertEqual(item['original'],SCENE)
        self.assertEqual(item['text'],ANSWER)
        self.assertNotIn(SCENE['text'],str(item['proof']))
        self.assertEqual(item['status'],'hypothesis')
        self.assertFalse((self.root/'Result').exists())

    def test_preview_cancel_before_start(self):
        with patch.object(judge,'worker') as w,self.assertRaises(InterruptedError):
            ad.propose(self.root,SCENE,lambda:True)
        w.assert_not_called()

    def wait(self,c):
        stop = time.monotonic()+4
        while c.busy and time.monotonic()<stop:
            time.sleep(.005)
        self.assertFalse(c.busy)

    def test_controller_does_not_render(self):
        c = atelier.Controller(self.root,{})
        with patch.object(atelier,'render') as draw,patch.object(judge,'worker',mock_worker):
            j = c.direct(SCENE)
            self.wait(c)
            self.assertEqual(c.status['run'],j['run'])
            self.assertEqual(c.status['phase'],'preview')
            self.assertEqual(c.status['proposal']['text'],ANSWER)
            draw.assert_not_called()

    def test_controller_interlock_and_stop(self):
        c = atelier.Controller(self.root,{})
        go = threading.Event()
        def stage(*args):
            go.wait(timeout=2)
            return {}
        with patch.object(ad,'propose',stage):
            c.direct(SCENE)
            self.assertTrue(c.busy)
            with self.assertRaises(ValueError):
                c.start({})
            with self.assertRaises(ValueError):
                c.direct(SCENE)
            c.stop()
            go.set()
            self.wait(c)
        self.assertEqual(c.status['phase'],'cancelled')
        self.assertNotIn('proposal',c.status)
        self.assertEqual(list(self.root.iterdir()),[])

    def test_unavailable_model_keeps_editor(self):
        c = atelier.Controller(self.root,{})
        with patch.object(ad,'propose',side_effect=ValueError('Нет модели')):
            c.direct(SCENE)
            self.wait(c)
        self.assertEqual(c.status['phase'],'error')
        self.assertNotIn('proposal',c.status)


if __name__=='__main__':
    unittest.main()
