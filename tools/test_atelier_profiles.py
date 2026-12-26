"""Offline tests for scoped private portrait adapters."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import atelier, atelier_profiles as ap, atelier_store as store, atelier_plan as plan
from mip.runtime import digest
from mip.knowledge import Knowledge


class Profiles(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.logs = self.root/'Logs'
        self.logs.mkdir()
        self.db = Knowledge(self.logs/'test.sqlite3')
        self.meta = self.logs/'corpus.json'
        self.weights = self.logs/'sample.safetensors'
        self.first = self.create('woman')
        self.other = self.create('woman')
        store.write(self.root/'studio-weights.json',[dict(path=ap.BASE,sha256='a'*64)])
        (self.logs/'a.png').write_bytes(b'input')
        body = dict(kind='character',trigger='hero1',holdout=['b'*64],
            samples=[dict(image='a.png',sha256=digest(self.logs/'a.png'),
                          page_sha256=store.frame(self.root,self.first)[1]['sha256'])])
        store.write(self.meta,body)
        self.seed()

    def create(self,cast):
        run = atelier.new_run()
        folder = self.root/store.AREA/run
        folder.mkdir(parents=True)
        path = folder/'01.png'
        path.write_text(run,encoding='utf8')
        store.write(folder/'receipt.json',dict(run=run,version=plan.VERSION,request=dict(cast=cast),
            frames=[dict(id='01',sha256=digest(path))]))
        return run+'.01'

    def seed(self,**changes):
        meta = dict(kind='character',trigger='hero1',dataset=digest(self.meta),base='a'*64,
                    trainer='d'*64,steps='24')
        meta.update(changes)
        groups = {'lora_unet_a.'+k:{} for k in ('alpha','lora_down.weight','lora_up.weight')}
        data = json.dumps(dict(__metadata__=meta,**groups)).encode()
        self.weights.write_bytes(len(data).to_bytes(8,'little')+data+b'123')

    def publish(self,first=None):
        return ap.register(self.root,first or self.first,self.meta,self.weights,'Test',db=self.db)

    def test_scoped(self):
        r = self.publish()
        self.assertEqual(self.publish(),r)
        self.assertEqual(len(ap.menu(self.root,{},self.first,db=self.db)),1)
        self.assertEqual(ap.menu(self.root,{},self.other,db=self.db),[])
        for first,cast in [(self.other,'woman'),(self.first,'man')]:
            req = plan.validate(dict(first=first,cast=cast,profile=r['id']))
            with self.assertRaises(ValueError):
                ap.resolve(self.root,{},req,db=self.db)

    def test_invalid_claims(self):
        for args in (dict(profile='a'),dict(profile='x'*64),dict(profile='0'*64),
                     dict(first='a',profile='0'*64,backbone='moss'),
                     dict(first='a',profile='0'*64,backbone='aesthetic'),
                     dict(first='a',second='b',cast='women',profile='0'*64)):
            with self.assertRaises(ValueError):
                plan.validate(args)
        with self.assertRaises(ValueError):
            self.publish(self.other)
        for args in (dict(kind='style'),dict(base='c'*64),dict(trigger='fake'),dict(dataset='e'*64)):
            self.seed(**args)
            with self.assertRaises(ValueError):
                self.publish()

    def test_data_leak(self):
        a = store.read(self.meta)
        a['holdout'] = [a['samples'][0]['page_sha256']]
        store.write(self.meta,a)
        self.seed()
        with self.assertRaises(ValueError):
            self.publish()

    def test_portable(self):
        r = self.publish()
        copy = ap.backup(self.root,r)
        self.assertEqual(copy,ap.backup(self.root,r))
        db = Knowledge(self.logs/'second.sqlite3')
        self.assertEqual(ap.restore(self.root,copy,db=db),r)
        self.assertEqual(len(ap.menu(self.root,{},self.first,db=db)),1)
        (copy/'character.safetensors').write_bytes(b'broken')
        with self.assertRaises(ValueError):
            ap.restore(self.root,copy,db=db)
        with self.assertRaises(ValueError):
            ap.backup(self.root,r)

    def fresh(self):
        new = self.root/'empty-project'
        new.mkdir()
        store.write(new/'studio-weights.json',store.read(self.root/'studio-weights.json'))
        return new

    def test_restore_with_empty_database_and_no_illustrations(self):
        item = self.publish()
        copy = ap.backup(self.root,item)
        fresh = self.fresh()
        self.assertEqual(ap.restore(fresh,copy),item)
        self.assertEqual(ap.restore(fresh,copy),item)
        self.assertEqual(ap.menu(fresh,{},self.first)[0]['id'],item['id'])
        path,_,_ = store.frame(fresh,self.first)
        self.assertEqual(digest(path),item['original'])
        self.assertEqual(digest(ap._file(fresh,item)),item['sha256'])
        path.write_bytes(b'changed after restore')
        with self.assertRaises(ValueError):
            ap.restore(fresh,copy)
        self.assertEqual(path.read_bytes(),b'changed after restore')

    def test_bad_index_and_mixed_archives(self):
        item = self.publish()
        copy = ap.backup(self.root,item)
        fresh = self.fresh()
        record = store.read(copy/'profile.json')
        store.write(copy/'profile.json',dict(record,name='different label'))
        with self.assertRaises(ValueError):
            ap.restore(fresh,copy)
        store.write(copy/'profile.json',record)
        f = copy/'series/receipt.json'
        good = f.read_bytes()
        modified = store.read(f)
        modified['frames'][0]['id'] = '../01'
        store.write(f,modified)
        with self.assertRaises(ValueError):
            ap.restore(fresh,copy)
        f.write_bytes(good)
        (copy/'series/01.png').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            ap.restore(fresh,copy)
        self.assertFalse((fresh/store.AREA).exists())
        self.assertFalse(ap._file(fresh,item).exists())

    def test_artwork_or_weights_changed(self):
        r = self.publish()
        req = plan.validate(dict(first=self.first,profile=r['id']))
        path = ap._file(self.root,r)
        path.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            ap.resolve(self.root,{},req,db=self.db)
        store.frame(self.root,self.first)[0].write_bytes(b'changed')
        with self.assertRaises(ValueError):
            ap.menu(self.root,{},self.first,db=self.db)

    def test_jobs(self):
        r = self.publish()
        req = plan.validate(dict(first=self.first,profile=r['id'],style='wash',media='acting'))
        proof = ap.resolve(self.root,{},req,db=self.db)
        jobs,_ = atelier.plan_batch(self.root,req,self.logs,dict(first={},profile=proof))
        self.assertEqual(len(jobs),3)
        for j in jobs:
            self.assertEqual(j['reference_mode'],'cs')
            self.assertTrue(j['text'].startswith('hero1, '))
            self.assertEqual(len(j['adapters']),1)
            rec = dict(adapters=[dict(j['adapters'][0],layers=1,tensors=3)],seed=j['seed'],sha256='output')
            self.assertEqual(ap.check_trace(j,rec,'output',proof),rec['adapters'])
            for changes in (dict(sha256='wrong'),dict(adapters=[]),dict(seed=-1),
                            dict(adapters=[dict(rec['adapters'][0],layers=2)])):
                with self.assertRaises(ValueError):
                    ap.check_trace(j,dict(rec,**changes),'output',proof)
        with self.assertRaises(ValueError):
            atelier.plan_batch(self.root,req,self.logs,dict(first={},profile=dict(proof,id='0'*64)))

    def test_studio_cross_work(self):
        card = {'id':'card-id','refs':{'original':{}}}
        mock = dict(work='one',card=card)
        r = dict(self.publish(),source='trained',owner='different',anchors=['original'])
        with patch.object(store,'Studio') as repo,patch.object(store,'approved',return_value=[('card-x',mock)]), \
                patch.object(ap.library,'catalog',return_value={'r':r}):
            self.assertEqual(ap.menu(self.root,{},'card-x'),[])
            r['owner'] = 'card-id'
            self.assertEqual(len(ap.menu(self.root,{},'card-x')),1)
            repo.return_value.source_file.assert_called_once_with({})
            with self.assertRaises(ValueError):
                ap.menu(self.root,{},'card-new')


if __name__=='__main__':
    unittest.main()
