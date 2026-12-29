"""Small offline regression tests. No weights, GPU or private examples."""
import tempfile
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parent))
import atelier_repose as pilot
from mip import atelier_adapter as art, atelier_focus as focus


class StudioTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.book = self.root/'input/book'
        self.book.mkdir(parents=True)
        self.run = self.root/'Logs/atelier/study-first'
        self.run.mkdir(parents=True)
        def pic(where,key,color,split):
            path = where/(key+'.png')
            Image.new('RGB',(480,480),color).save(path)
            return dict(page=path.name,box=[2,2,427,427],size=[288,288],sha256=pilot.digest(path),
                        id=key,split=split,caption='Landscape')
        self.p = pic(self.book,'summer','red','train')
        self.q = pic(self.book,'spring','pink','train')
        self.h = pic(self.book,'winter','white','val')
        self.blocked = {self.h['sha256']}
        self.data = dict(book='book',samples=[self.p,self.q,self.h],holdout=list(self.blocked))
        result = pic(self.run,'out-first','green','')
        self.port = dict(file='study-first/out-first.png',box=[0,0,200,210],sha256=result['sha256'])
        self.recipe = dict(engine='moss4',book='book',holdout=[self.h],
                      jobs=[dict(id='new',refs=['source','old'])],references={'source':self.q},
                      portraits={'old':self.port})
        self.prior = dict(engine='moss4',book='book',holdout=[self.h],
                    jobs=[dict(id='first',refs=['base'])],references={'base':self.p})
        self.record(self.prior)
        self.area = dict(zoom=3,window=[96,128,352,384],ellipses=[[216,260,52,59]],denoise=.91)

    def record(self,recipe):
        plan = dict(recipe=recipe)
        pilot.store.write(self.run/'plan.json',plan)
        pilot.store.write(self.run/'result.json',dict(plan=pilot.fingerprint(plan),
                          frames=[dict(file='out-first.png',sha256=self.port['sha256'])]))

    def test_portrait_has_provenance(self):
        refs,control = pilot.originals(self.recipe,self.book)
        pilot.portrait_refs(self.root,self.recipe,refs,control)
        self.assertEqual(refs['old'].size,(200,210))
        self.assertEqual(focus.sources(self.root,self.recipe,control),{self.p['sha256'],self.q['sha256']})
        self.assertNotIn('old',self.recipe['references'])

    def test_an_original_is_mandatory(self):
        for changed in [dict(jobs=[dict(refs=['old'])]),dict(portraits={'source':self.port}),
                        dict(portraits={'old':dict(self.port,box=[0,0,900,900])}),
                        dict(portraits={'old':dict(self.port,sha256='x'*64)})]:
            with self.assertRaises(ValueError):
                pilot.portrait_refs(self.root,dict(self.recipe,**changed),{'source':None},self.blocked)

    def test_no_feedback_loop_or_holdout_leak(self):
        for bad in [dict(portraits={'old':self.port}),dict(holdout=[]),dict(references={'base':self.h}),
                    dict(book='other')]:
            self.record(dict(self.prior,**bad))
            with self.assertRaises(ValueError):
                pilot.portrait_refs(self.root,self.recipe,{'source':None},self.blocked)

    def test_sample_resolution_and_weights(self):
        self.p['polygon'] = [[30,70],[310,310],[60,310]]
        rows = list(art.samples(self.root,self.data))
        self.assertEqual(rows[0][1].size,(288,288))
        self.assertEqual(rows[0][2].size,(18,18))
        self.assertEqual(rows[0][2].getextrema(),(7,255))
        self.assertEqual(rows[-1][2].getextrema(),(255,255))

    def test_malformed_crops_and_leakage(self):
        for changed in [dict(size=[256,368]),dict(size=[301,301]),dict(page='../escape.png'),
                       dict(id='winter'),dict(split='val'),dict(sha256='0'*64),
                       dict(polygon=[[1,4],[100,220],[200,100]]),dict(box=[-1,2,96,98])]:
            with self.assertRaises(ValueError):
                list(art.samples(self.root,dict(self.data,samples=[dict(self.p,**changed),self.q,self.h])))
        copy = self.book/'duplicate.png'
        copy.write_bytes((self.book/'winter.png').read_bytes())
        with self.assertRaises(ValueError):
            list(art.samples(self.root,dict(self.data,samples=[
                dict(self.h,id='fake',page=copy.name,split='train'),self.q,self.h])))

    def test_proof_is_per_work_per_training_run(self):
        path = self.run/'step-0001.safetensors'
        path.write_bytes(b'fake checkpoint for manifest only')
        tool = self.root/'tools/atelier_train_moss.py'
        tool.parent.mkdir()
        tool.write_bytes(b'version')
        spec = dict(file='study-first/'+path.name,sha256=pilot.digest(path))
        plan = dict(base=art.BASE,format=art.FORMAT,first=32,rank=8,dataset=self.data,
                   trainer=pilot.digest(tool),loader=pilot.digest(Path(art.__file__)))
        pilot.store.write(self.run/'train.json',plan)
        record = dict(run=pilot.fingerprint(plan),finished=True,
                      snapshots=[dict(file=path.name,sha256=spec['sha256'],step=1)])
        pilot.store.write(self.run/'epochs.json',record)
        self.assertEqual(art.proof(self.root,'book',self.blocked,spec)['step'],1)
        for book,control in [('elsewhere',self.blocked),('book',set()),('book',{self.p['sha256']})]:
            with self.assertRaises(ValueError):
                art.proof(self.root,book,control,spec)
        for changed in [dict(finished=False),dict(run='another run'),dict(snapshots=[])]:
            pilot.store.write(self.run/'epochs.json',dict(record,**changed))
            with self.assertRaises(ValueError):
                art.proof(self.root,'book',self.blocked,spec)

    def test_zoom_preserves_every_other_pixel(self):
        _,a = focus.fields(self.area,480,480)
        parent = np.full((480,480,3),19,'uint8')
        raw = np.full((768,768,3),200,'uint8')
        updated,doc = focus.finish((parent,a,self.area['window'],3),raw)
        self.assertEqual(doc['zoom'],3)
        self.assertEqual(doc['outside'],0)
        self.assertTrue(np.all(updated[a==0]==19))
        self.assertTrue(np.all(updated[260,216]==200))
        with self.assertRaises(ValueError):
            focus.finish((parent,a,self.area['window'],3),raw[:320])

    def test_bad_zoom_fails_before_render(self):
        for change in [dict(zoom=5),dict(zoom=True),dict(window=[0,0,256,256]),
                       dict(window=[96,128,351,384]),dict(window=[96,128,352,500]),
                       dict(ellipses=[[116,260,51,59]])]:
            with self.assertRaises(ValueError):
                focus.fields(dict(self.area,**change),480,480)

    def test_review_is_offline_immutable_and_escaped(self):
        import atelier_showcase as show
        item = dict(src='out-first.png',name='A',caption='</script><img src=x>')
        section = dict(title='A',short='B',note='C',label='D',cols=1,view='plain',items=[item])
        doc = dict(title='a',lead='b',mark='c',other=['#','Top'],sections=[section])
        for key in ('../album.png','C:/x.png','https://example.org/a.png'):
            with self.assertRaises(ValueError):
                show.write(self.run,dict(doc,sections=[dict(section,items=[dict(item,src=key)])]),{})
        html = show.write(self.run,doc,{}).read_text('utf8')
        self.assertNotIn(item['caption'],html)
        self.assertIn("default-src 'none'",html)
        self.assertEqual(pilot.store.read(self.run/'Evidence.json')['images'][item['src']]['sha256'],
                         self.port['sha256'])
        with self.assertRaises(ValueError):
            show.write(self.run,doc,{})

    def test_no_cross_load_between_anima_and_moss(self):
        job = dict(id='work',seed=2,text='Landscape',refs=['source'],art_strength=.6)
        for engine,extra in [('snap3',{'art_adapter':{}}),('moss4',{}),('moss4',{'adapter':{}})]:
            with patch.object(pilot.store,'verify',side_effect=AssertionError), self.assertRaises(ValueError):
                pilot.render(self.root,dict(self.recipe,engine=engine,jobs=[job],**extra),'test')


if __name__=='__main__':
    unittest.main()
