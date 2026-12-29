"""CPU contract tests for optional editor training. Synthetic pages, no user library."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from mip import atelier_books as books,atelier_charref as cr
from mip.runtime import digest,fingerprint
from atelier_charref import requests
from atelier_link_lesson import link
from atelier_snap_compare import inputs
import atelier_snap_lesson as snap


class BookLesson(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.book = self.root/'input/book'
        self.book.mkdir(parents=True)
        self.rows = []
        self.refs = {}
        for k,rgb in enumerate(('red','green','blue')):
            name = 'ref'+str(k)
            path = self.book/(name+'.png')
            Image.new('RGB',(384,384),rgb).save(path)
            ref = dict(page=path.name,box=[2,2,376,376],size=[288,288],sha256=digest(path))
            self.rows.append(dict(ref,id=name,split='train' if k<2 else 'val',caption='Manga sky'))
            if k<2:
                self.refs[name] = ref
        self.data = dict(book='book',references=self.refs,samples=self.rows,
                         holdout=[self.rows[2]['sha256']],pairs=dict(ref0='ref1',ref1='ref0',ref2='ref0'))
        self.opt = books.parameters(56,28,8,16,.00012,32)
        self.req = dict(book='book',references=deepcopy(self.refs),holdout=list(self.data['holdout']),
                        jobs=[dict(id='scene',seed=105,ref='ref0',size=[768,1024],text='Morning')])
        mock = patch.object(books,'code',return_value={'trainer':'revision'})
        mock.start()
        self.addCleanup(mock.stop)

    def plan(self,data=None):
        return books.recipe(self.root,data or self.data,self.opt,'torch','gpu')

    def complete(self,p):
        directory = books.cache(self.root,p)
        directory.mkdir(parents=True)
        (directory/'train.json').write_text(json.dumps(p))
        report = dict(run=fingerprint(p),finished=True,snapshots=[])
        for n in (28,56):
            f = directory/f'step-{n:04d}.safetensors'
            f.write_bytes(bytes([n]))
            report['snapshots'].append(dict(file=f.name,step=n,sha256=digest(f)))
        (directory/'epochs.json').write_text(json.dumps(report))
        return directory

    def test_pair(self):
        rows,pics = books.examples(self.root,self.data)
        self.assertEqual(len(rows),3)
        self.assertEqual(pics['ref0'].size,(288,288))
        original,none = inputs(self.root,self.req)
        self.assertEqual(original['ref0'].size,(374,374))
        self.assertIsNone(none)

    def test_cache_depends_on_book_split_captions_and_parent(self):
        p = self.plan()
        key = books.cache(self.root,p)
        self.assertEqual(key,books.cache(self.root,self.plan(deepcopy(self.data))))
        for field,value in [('parent','other'),('rank',4),('seed',56),('gpu','other'),('code',{})]:
            self.assertNotEqual(key,books.cache(self.root,dict(p,**{field:value})))
        for field,value in [('book','other'),('holdout',[]),('pairs',{})]:
            self.assertNotEqual(key,books.cache(self.root,self.plan(dict(self.data,**{field:value}))))
        for field,value in [('caption','new'),('box',[1,1,345,345]),('sha256','new')]:
            data = deepcopy(self.data)
            data['samples'][0][field] = value
            self.assertNotEqual(key,books.cache(self.root,self.plan(data)))

    def test_no_self_reference(self):
        self.data['pairs']['ref0'] = 'ref0'
        self.data['pairs']['ref2'] = 'ref1'
        with self.assertRaises(ValueError):
            books.examples(self.root,self.data)

    def test_held_out_reference(self):
        self.refs['ref1'] = self.rows[2]
        with self.assertRaises(ValueError):
            books.examples(self.root,self.data)

    def test_exact_book_and_model(self):
        folder = self.complete(self.plan())
        linked,worker = link(self.root,self.req,folder.name,56,.98)
        self.assertEqual(worker,'atelier_charref.py')
        self.assertNotIn('child',self.req)
        self.assertEqual(books.validate_child(self.root,linked)['step'],56)
        for changes in (dict(book='alt'),dict(library='study'),dict(holdout=[])):
            with self.assertRaises(ValueError):
                books.validate_child(self.root,dict(linked,**changes))
        with self.assertRaises(ValueError):
            snap.child(self.root,linked)
        (folder/'step-0028.safetensors').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            books.validate_child(self.root,linked)

    def test_snap_parent_and_switch(self):
        with patch.object(snap,'digest',return_value='code'):
            p = snap.recipe(self.root,self.data,self.opt,'torch','gpu')
            folder = self.complete(p)
            req,worker = link(self.root,self.req,folder.name,28,.8)
            self.assertEqual(worker,'atelier_snap_compare.py')
            self.assertEqual(snap.child(self.root,req)['rank'],16)
            with self.assertRaises(ValueError):
                books.validate_child(self.root,req)

    def test_partial_or_moved_training(self):
        p = self.plan()
        folder = self.complete(p)
        report = books.read(folder/'epochs.json')
        for bad in (dict(report,finished=False),dict(report,snapshots=report['snapshots'][1:]),
                    dict(report,run='changed')):
            (folder/'epochs.json').write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                books.completed(folder,p)

    def test_modified_page(self):
        folder = self.complete(self.plan())
        (self.book/'ref1.png').write_bytes(b'stale')
        with self.assertRaises(ValueError):
            link(self.root,self.req,folder.name,28,.8)

    def test_holdout_and_bounds(self):
        with self.assertRaises(ValueError):
            cr.picture(self.root,'book',self.rows[2],self.req['holdout'])
        for field,value in [('page','../../fake.png'),('box',[0,0,410,410]),('size',[2048,2048])]:
            with self.assertRaises(ValueError):
                cr.picture(self.root,'book',dict(self.refs['ref0'],**{field:value}),[])
        for field,value in [('id','../escape'),('ref','absent'),('size',[96,96]),('seed',True)]:
            j = dict(self.req['jobs'][0],**{field:value})
            with self.assertRaises(ValueError):
                requests(dict(self.req,jobs=[j]))

    def test_snapshot_choice(self):
        folder = self.complete(self.plan())
        for step,strength in ((30,.99),(56,1.28),(56,float('nan')),(56,False)):
            with self.assertRaises(ValueError):
                link(self.root,self.req,folder.name,step,strength)

    def review_pair(self):
        plan = dict(recipe=self.req,steps=50,cfg=3,worker='version')
        for k in ('control','trial'):
            folder = self.root/('Logs/atelier/book-'+k)
            folder.mkdir(parents=True)
            data = deepcopy(plan)
            file = folder/'out-scene.png'
            Image.new('RGB',(768,1024),'red' if k=='control' else 'blue').save(file)
            if k=='trial':
                spec = dict(step=56,strength=.9,sha256='f'*64)
                data['recipe']['child'] = dict(spec,folder='adapt-test')
                data['child'] = dict(spec,file='adapt-test/step-0056.safetensors')
            frame = dict(id='scene',file=file.name,sha256=digest(file),slg=[50,50],
                         reference=dict(calls=2,shapes=[[12,64]]))
            (folder/'plan.json').write_text(json.dumps(data))
            (folder/'result.json').write_text(json.dumps(dict(plan=fingerprint(data),complete=True,frames=[frame])))
        return plan,data

    def test_blind_pair(self):
        from atelier_book_review import create
        self.review_pair()
        gallery = create(self.root,'control','trial','test')
        evidence = books.read(gallery.parent/'Evidence.json')
        key = evidence['answers']['scene']['trained']
        self.assertIn(key,('A','B'))
        with Image.open(gallery.parent/('1-'+key+'.png')) as im:
            self.assertEqual(im.getpixel((0,0)),(0,0,255))
        self.assertNotIn('adapt-test',gallery.read_text('utf8'))
        with self.assertRaises(ValueError):
            create(self.root,'control','trial','test')

    def test_review_fixed_settings(self):
        from atelier_book_review import match
        base,trial = self.review_pair()
        match(base,trial)
        for k,v in [('worker','different'),('cfg',9),('steps',35),('child',None)]:
            with self.assertRaises(ValueError):
                match(base,dict(trial,**{k:v}))
        for k,v in [('seed',100),('text','Different'),('size',[512,512]),('ref','ref1')]:
            copy = deepcopy(trial)
            copy['recipe']['jobs'][0][k] = v
            with self.assertRaises(ValueError):
                match(base,copy)

    def test_review_altered_output(self):
        from atelier_book_review import create
        self.review_pair()
        file = self.root/'Logs/atelier/book-trial/out-scene.png'
        Image.new('RGB',(768,1024),'pink').save(file)
        with self.assertRaises(ValueError):
            create(self.root,'control','trial','altered')
        self.assertFalse((self.root/'Result/Illustrations/book-ab-altered').exists())

    def test_limits(self):
        for k,v in [('steps',301),('every',0),('first',0),('rank',64),('lr',.2),('seed',-1)]:
            with self.assertRaises(ValueError):
                books.parameters(**dict(self.opt,**{k:v}))
        with self.assertRaises(ValueError):
            books.library(self.root,{'library':'other'})


if __name__=='__main__':
    unittest.main()
