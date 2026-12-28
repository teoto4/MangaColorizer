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
from mip import atelier_focus as focus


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

    def test_distinct_poses_and_prior_drawing(self):
        for key,color in [('side','purple'),('previous','blue')]:
            path = self.home/(key+'.png')
            Image.new('RGB',(140,200),color).save(path)
            self.decision['candidates'].append(dict(self.decision['candidates'][0],
                id=key,file=path.name,sha256=pilot.digest(path)))
        self.decision.update(companion='side',baseline='previous')
        for key in ('winner','source','previous','missing'):
            with self.assertRaises(ValueError):
                review.freeze(self.root,dict(self.decision,companion=key),'invalid')
        review.freeze(self.root,self.decision,'pair')
        out = review.publish(self.root,'pair',DummyReader(),lambda im:{})
        proof = pilot.store.read(out/'Evidence.json')
        self.assertEqual(proof['outputs'],{'winner':'Art.png','side':'Art-2.png'})
        self.assertEqual(pilot.digest(out/'Art-2.png'),pilot.digest(self.home/'side.png'))
        self.assertNotIn('previous',proof['analysis']['winner']['checks'])
        self.assertEqual(proof['baseline'],'previous')
        with Image.open(out/'Faces.png') as im:
            self.assertEqual(im.width,56+4*430)
        db = review.Knowledge(self.root/'Logs/platform/knowledge.sqlite3')
        record = db.get('input/album','generation.pilot','pair')
        self.assertEqual(record.status,'hypothesis')
        self.assertEqual(len(record.value['selected']),2)
        self.assertNotIn('previous',[i['id'] for i in record.value['references']])

    def test_eye_alignment_uses_uniform_scale_for_display_only(self):
        np = review.np
        image = np.zeros((180,180,3),'uint8')
        image[56:65,36:45,0] = 255
        image[116:125,116:125,1] = 255
        image[126:135,46:55,2] = 255
        pic = Image.fromarray(image)
        out = np.asarray(review.eye_alignment(pic,[[40,60],[120,120]]))
        for color,xy in enumerate([(155,192),(263,192),(209,246)]):
            y,x = np.where(out[:,:,color]>180)
            self.assertTrue(np.allclose([x.mean(),y.mean()],xy,atol=1.5))
        self.assertTrue(np.array_equal(np.asarray(pic),image))
        with self.assertRaises(ValueError):
            review.eye_alignment(pic,[[120,120],[40,60]])

    def test_leg_landmarks_require_confident_detection(self):
        pts = review.np.zeros((17,3))
        pts[13:17] = [[60,30,.8],[50,30,.2],[5,30,.9],[20,110,.8]]
        with patch('pose.skeleton',return_value=pts):
            self.assertEqual(set(review.pose_evidence(Image.new('L',(100,100)))),{'13','15'})

    def test_local_pass_does_not_change_other_pixels(self):
        np = review.np
        cfg = dict(ellipses=[[50,50,32,28],[120,90,25,30]],denoise=.93)
        mask,alpha = focus.fields(cfg,160,160)
        self.assertTrue(np.all(mask>=alpha))
        self.assertTrue(np.any((alpha>0)&(alpha<1)))
        old = np.full((160,160,3),200,'uint8')
        new = np.full_like(old,50)
        result,receipt = focus.finish((old,alpha),new)
        self.assertTrue(np.array_equal(result[alpha==0],old[alpha==0]))
        self.assertTrue(np.array_equal(result[alpha==1],new[alpha==1]))
        self.assertEqual(receipt['outside'],0)
        for bad in (dict(denoise=0),dict(ellipses=[]),dict(ellipses=[[40,40,44,40]]),
                    dict(ellipses=[[80,80,78,78]]),dict(ellipses=[[10,20,1,1]])):
            with self.assertRaises(ValueError):
                focus.fields(dict(cfg,**bad),160,160)
        with self.assertRaises(ValueError):
            focus.finish((old,alpha),old)
        with self.assertRaises(ValueError):
            pilot.build_job(dict(self.job,focus=cfg),self.home,'snap3',self.recipe['references'])

    def test_local_pass_requires_original_plan_and_split(self):
        run = self.home/'study-previous'
        run.mkdir()
        src = run/'out-initial.png'
        src.write_bytes((self.home/'test.png').read_bytes())
        spec = dict(file='study-previous/out-initial.png',sha256=pilot.digest(src))
        def proof(recipe):
            plan = dict(recipe=recipe)
            pilot.store.write(run/'plan.json',plan)
            pilot.store.write(run/'result.json',dict(plan=pilot.fingerprint(plan),
                                frames=[dict(file=src.name,sha256=pilot.digest(src))]))
        proof(self.recipe)
        blocked = {self.hold['sha256']}
        self.assertEqual(focus.origin(self.root,'album',blocked,spec),(src,{self.ori['sha256']}))
        for album,control,recipe in [('other',blocked,self.recipe),('album',{'a'*64},self.recipe),
                      ('album',blocked,dict(self.recipe,references={'one':self.hold})),
                      ('album',blocked,dict(self.recipe,jobs=[dict(self.job,focus=spec)]))]:
            proof(recipe)
            with self.assertRaises(ValueError):
                focus.origin(self.root,album,control,spec)
        proof(self.recipe)
        src.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            focus.origin(self.root,'album',blocked,spec)

    def test_choose_whole_regions_only_from_same_drawing(self):
        np = review.np
        def proof(folder,recipe,path):
            plan = dict(recipe=recipe)
            pilot.store.write(folder/'plan.json',plan)
            pilot.store.write(folder/'result.json',dict(plan=pilot.fingerprint(plan),
                                frames=[dict(file=path.name,sha256=pilot.digest(path))]))
        prev = self.home/'study-initial'
        prev.mkdir()
        parent = prev/'out-one.png'
        parent.write_bytes((self.home/'test.png').read_bytes())
        proof(prev,self.recipe,parent)
        with Image.open(parent) as im:
            base = np.array(im)
        parts = []
        control = {self.hold['sha256']}
        for i,coords in enumerate(([50,60,30,30],[60,140,30,30],[51,65,30,30])):
            folder = self.home/f'study-sibling{i}'
            folder.mkdir()
            spec = dict(file='study-initial/out-one.png',sha256=pilot.digest(parent),
                        denoise=1.,ellipses=[coords])
            _,a = focus.fields(spec,140,200)
            variant = base.copy()
            variant[a>0] = 40+i
            path = folder/'out-one.png'
            Image.fromarray(variant).save(path)
            proof(folder,dict(self.recipe,jobs=[dict(self.job,focus=spec)]),path)
            parts.append(dict(file=path.relative_to(self.home).as_posix(),sha256=pilot.digest(path),
                              source_hashes=[self.ori['sha256']],indices=[0]))
        pic,sources = review.assemble(self.root,parts[:2],control)
        single,_ = review.assemble(self.root,[parts[1]],control)
        self.assertEqual(single.getpixel((50,60)),tuple(base[60,50]))
        self.assertEqual(single.getpixel((60,140)),(41,41,41))
        self.assertEqual(pic.getpixel((50,60)),(40,40,40))
        self.assertEqual(pic.getpixel((60,140)),(41,41,41))
        self.assertEqual(pic.getpixel((0,0)),tuple(base[0,0]))
        folder = self.home/'selection-demo'
        folder.mkdir()
        path = folder/'final.png'
        pic.save(path)
        entry = dict(file='selection-demo/final.png',sha256=pilot.digest(path),source_hashes=sources,
                     parts=parts[:2])
        self.assertEqual(review.check_case(self.root,entry,control),path)
        with self.assertRaises(ValueError):
            review.assemble(self.root,[parts[0],parts[2]],control)
        with self.assertRaises(ValueError):
            review.assemble(self.root,[parts[0],dict(parts[1],indices=[2])],control)
        pic.putpixel((0,0),(0,0,0))
        pic.save(path)
        with self.assertRaises(ValueError):
            review.check_case(self.root,dict(entry,sha256=pilot.digest(path)),control)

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
