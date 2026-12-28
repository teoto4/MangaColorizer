"""Tiny offline checks for the illustration pilot and locked review."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parent))
import atelier_repose as pilot
import atelier_pilot_review as review


class DummyReader:
    def extract(self,path):
        return [dict(head=[10,20,76,89],face=[11,39,68,86],rotate=0)]

    def compare(self,refs,image):
        return dict(status='face-count')


class PilotTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.book = self.root/'input/album'
        self.home = self.root/'Logs/atelier'
        self.home.mkdir(parents=True)
        self.book.mkdir(parents=True)
        def pic(where,name,color):
            path = where/(name+'.png')
            Image.new('RGB',(140,200),color).save(path)
            return dict(page=path.name,box=[2,2,136,188],sha256=pilot.digest(path))
        self.ori = pic(self.book,'a','red')
        self.hold = pic(self.book,'b','green')
        self.art = pic(self.home,'test','orange')
        self.job = dict(id='one',refs=['first'],seed=11,text='A fictional landscape')
        self.recipe = dict(book='album',references={'first':self.ori},holdout=[self.hold],
                           engine='moss4',jobs=[self.job])
        self.labels = dict(label='test',detail='ok')
        self.decision = dict(book='album',winner='winner',
            sources=[dict(self.ori,**self.labels,id='source',control=False),
                     dict(self.hold,**self.labels,id='control',control=True)],
            candidates=[dict(self.labels,id='winner',file='test.png',sha256=self.art['sha256'],
                             source_hashes=[self.ori['sha256']])],
            boards=[dict(ids=['source','winner'],title='Comparison')])

    def test_crop_and_split_on_content_before_crop(self):
        refs,control = pilot.originals(self.recipe,self.book)
        self.assertEqual(refs['first'].size,(134,186))
        self.assertEqual(control,{self.hold['sha256']})
        (self.book/'duplicate.png').write_bytes((self.book/'a.png').read_bytes())
        self.recipe['holdout'] = [dict(self.ori,page='duplicate.png',box=[3,3,111,135])]
        with self.assertRaises(ValueError):
            pilot.originals(self.recipe,self.book)

    def test_source_bounds_and_version(self):
        for bad in [dict(self.ori,box=[-1,2,30,40]),dict(self.ori,page='../a.png'),
                    dict(self.ori,sha256='x'),dict(self.ori,box=[2,3,150,180])]:
            self.recipe['references']['first'] = bad
            with self.assertRaises(ValueError):
                pilot.originals(self.recipe,self.book)

    def test_separate_engines_and_adapters(self):
        refs = self.recipe['references']
        j = pilot.build_job(self.job,self.home,'moss4',refs)
        self.assertEqual(j['slg'],22)
        self.assertNotIn('adapters',j)
        for override in [dict(refs=[]),dict(refs=['alien']),dict(mode='mix'),
                         dict(adapter_strength=.7),dict(size=[832,999]),dict(id='../output')]:
            with self.assertRaises(ValueError):
                pilot.build_job(dict(self.job,**override),self.home,'moss4',refs)
        cfg = pilot.build_job(dict(self.job,adapter_strength=.7),self.home,'snap3',refs,{'file':'x'})
        self.assertEqual(cfg['adapters'][0]['strength'],.7)

    def test_unverified_worker(self):
        def simulate(root,folder,jobs,tick):
            with Image.new('RGB',(832,1152),'orange') as im:
                im.save(jobs[0]['output'])
            pilot.store.write(Path(jobs[0]['output']).with_suffix('.moss.json'),
                              dict(sha256=pilot.digest(Path(jobs[0]['output'])),read_count=0))
            return 0
        with patch.object(pilot.store,'verify',return_value={}), \
             patch.object(pilot.atelier,'worker_script',return_value=Path(__file__)), \
             patch.object(pilot.atelier,'execute',side_effect=simulate),self.assertRaises(ValueError):
            pilot.render(self.root,self.recipe,'invalid')
        self.assertFalse((self.home/'study-invalid/result.json').exists())

    def test_no_control_leak_or_overwrite(self):
        self.decision['candidates'][0]['source_hashes'].append(self.hold['sha256'])
        with self.assertRaises(ValueError):
            review.freeze(self.root,self.decision,'bad')
        self.decision['candidates'][0]['source_hashes'].pop()
        review.freeze(self.root,self.decision,'kept')
        with self.assertRaises(ValueError):
            review.freeze(self.root,self.decision,'kept')
        (self.home/'test.png').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            review.publish(self.root,'kept',DummyReader(),lambda im:{})
        self.assertFalse((self.root/'Result/Illustrations/album/kept').exists())

    def test_validate_review_before_locking(self):
        self.decision['sources'][1]['box'] = [0,-5,50,80]
        with self.assertRaises(ValueError):
            review.freeze(self.root,self.decision,'invalid')
        self.assertFalse((self.home/'review-invalid').exists())

    def test_experiment_cannot_be_downgraded_to_import(self):
        run = self.home/'study-demo'
        run.mkdir()
        (self.home/'test.png').rename(run/'test.png')
        self.decision['candidates'][0]['file'] = 'study-demo/test.png'
        with self.assertRaises(ValueError):
            review.freeze(self.root,self.decision,'invalid')
        plan = dict(recipe=dict(self.recipe,holdout=[]))
        pilot.store.write(run/'plan.json',plan)
        pilot.store.write(run/'result.json',dict(plan=pilot.fingerprint(plan),
                          frames=[dict(file='test.png',sha256=self.art['sha256'])]))
        with self.assertRaises(ValueError):
            review.freeze(self.root,self.decision,'late')
        plan['recipe']['holdout'] = [self.hold]
        pilot.store.write(run/'plan.json',plan)
        pilot.store.write(run/'result.json',dict(plan=pilot.fingerprint(plan),
                          frames=[dict(file='test.png',sha256=self.art['sha256'])]))
        review.freeze(self.root,self.decision,'kept')
        (run/'plan.json').unlink()
        with self.assertRaises(ValueError):
            review.publish(self.root,'kept',DummyReader(),lambda im:{})

    def test_exact_local_export_and_hypothesis(self):
        self.decision['sources'][1]['label'] = '</script><img src=x>'
        review.freeze(self.root,self.decision,'panel')
        out = review.publish(self.root,'panel',DummyReader(),lambda im:{})
        self.assertEqual(pilot.digest(out/'Art.png'),self.art['sha256'])
        self.assertEqual(json.loads((out/'Evidence.json').read_text())['status'],'hypothesis')
        self.assertNotIn('</script><img src=x>',(out/'Compare.html').read_text('utf-8'))
        for filename in ['Faces.png','Comparison.png','images/control.png']:
            self.assertTrue((out/filename).is_file())
        db = review.Knowledge(self.root/'Logs/platform/knowledge.sqlite3')
        self.assertIsNone(db.get('input/album','generation.pilot','panel',confirmed_only=True))
        with self.assertRaises(ValueError):
            review.publish(self.root,'panel',DummyReader(),lambda im:{})


if __name__=='__main__':
    unittest.main()
