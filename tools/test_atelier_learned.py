"""Private original-page training crops. All pages, anchors and weights are fixtures."""
import json
from pathlib import Path
import tempfile
import unittest
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import atelier_profiles as ap, atelier_store as store, atelier_plan as plan
from mip import atelier_learned as learned
from mip.runtime import digest


class Learned(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.logs = self.root/'Logs'
        self.logs.mkdir()
        (self.root/'input').mkdir()
        self.meta = self.logs/'set.json'
        self.weights = self.logs/'trial.safetensors'
        self.parent = self.root/'input/scan.png'
        Image.new('L',(100,150),103).save(self.parent)
        self.crop = self.logs/'head.png'
        Image.new('RGB',(42,60),(97,97,97)).save(self.crop)
        self.mask = self.logs/'weight.png'
        Image.new('L',(42,60),185).save(self.mask)
        self.base(self.root)
        self.body = dict(kind='character',trigger='tested',holdout=['b'*64],samples=[
            dict(key='head',image='head.png',sha256=digest(self.crop),mask='weight.png',mask_sha256=digest(self.mask),
                 source='input/scan.png',page_sha256=digest(self.parent),rect=[1,2,43,62])])
        self.seed()

    def base(self,root):
        store.write(root/'studio-weights.json',[dict(path=ap.BASE,sha256='a'*64)])

    def seed(self,**changes):
        store.write(self.meta,self.body)
        meta = dict(kind='character',trigger='tested',dataset=digest(self.meta),base='a'*64,trainer='d'*64,steps='24')
        meta.update(changes)
        groups = {'lora_unet_a.'+k:{} for k in ('alpha','lora_down.weight','lora_up.weight')}
        data = json.dumps(dict(__metadata__=meta,**groups)).encode()
        self.weights.write_bytes(len(data).to_bytes(8,'little')+data+b'123')

    def publish(self,**opts):
        return learned.register(self.root,self.meta,self.weights,'head','Sample','woman',**opts)

    def test_scoped(self):
        r = self.publish()
        self.assertEqual(self.publish(),r)
        token = r['anchor']
        item, = learned.catalogue(self.root)
        self.assertEqual(item['id'],token)
        self.assertEqual(item['versions'],1)
        self.assertTrue(store.image(self.root,token,True).startswith(bytes([255,216])))
        self.assertEqual(ap.menu(self.root,{},token)[0]['id'],r['id'])
        self.assertEqual(ap.menu(self.root,{},'learn-'+'a'*64),[])
        for first,cast in [(token,'man'),('learn-'+'a'*64,'woman')]:
            req = plan.validate(dict(first=first,cast=cast,profile=r['id']))
            with self.assertRaises(ValueError):
                ap.resolve(self.root,{},req)
        req = plan.validate(dict(first=token,cast='woman',profile=r['id']))
        self.assertEqual(ap.resolve(self.root,{},req)['source'],'atelier-manga')
        im,info = store.source(self.root,{},token)
        self.assertEqual(im.size,(42,60))
        self.assertEqual(info['page'],digest(self.parent))
        self.assertEqual(info['status'],'hypothesis')
        self.assertEqual(info['kind'],'training-sample')

    def test_moved_input(self):
        original = self.publish()
        Image.new('L',(100,150),226).save(self.parent)
        with self.assertRaises(ValueError):
            self.publish()
        im,proof = learned.choose(self.root,original['anchor'])
        self.assertEqual(proof['page'],original['source_page'])
        self.assertNotEqual(proof['page'],digest(self.parent))
        self.assertEqual(im.getpixel((4,4)),(97,97,97))

    def test_scope_and_integrity(self):
        first = self.publish()
        self.seed(steps='36')
        second = self.publish()
        self.assertEqual(first['anchor'],second['anchor'])
        self.assertNotEqual(first['id'],second['id'])
        self.assertEqual(learned.catalogue(self.root)[0]['versions'],2)
        learned._path(self.root,first).write_bytes(b'changed')
        self.assertEqual(learned.catalogue(self.root),[])
        self.assertEqual(ap.menu(self.root,{},first['anchor']),[])
        with self.assertRaises(ValueError):
            self.publish()

    def test_holdout_overlap(self):
        self.body['holdout'] = [digest(self.parent)]
        self.seed()
        with self.assertRaises(ValueError):
            self.publish()

    def test_dataset_drift(self):
        self.seed(dataset='4'*64)
        with self.assertRaises(ValueError):
            self.publish()
        self.seed()
        self.mask.write_bytes(b'new')
        with self.assertRaises(ValueError):
            self.publish()

    def test_bounds_and_ambiguous(self):
        for rect in [[0,0,9,151],[3,8,2,9],[0,0,4,.9]]:
            self.body['samples'][0]['rect'] = rect
            self.seed()
            with self.assertRaises(ValueError):
                self.publish()
        self.body['samples'][0]['rect'] = [1,2,43,62]
        self.body['samples'] *= 2
        self.seed()
        with self.assertRaises(ValueError):
            self.publish()

    def test_external_path(self):
        self.body['samples'][0].update(source='Logs/head.png',page_sha256=digest(self.crop),rect=[0,0,10,5])
        self.seed()
        with self.assertRaises(ValueError):
            self.publish()

    def test_mature_mode(self):
        entry = self.publish(adult=True)
        req = plan.validate(dict(first=entry['anchor']))
        with self.assertRaises(ValueError):
            store.store_sources(self.root,{},req,self.logs)
        req['adult'] = True
        self.assertTrue(store.store_sources(self.root,{},req,self.logs)['first']['adult'])

    def test_recover(self):
        r = self.publish()
        d = ap.backup(self.root,r)
        self.assertEqual(d,ap.backup(self.root,r))
        other = self.root/'fresh'
        other.mkdir()
        self.base(other)
        self.assertEqual(ap.restore(other,d),r)
        self.assertEqual(ap.restore(other,d),r)
        self.assertEqual(store.image(other,r['anchor'],False),store.image(self.root,r['anchor'],False))
        self.assertEqual(ap.menu(other,{},r['anchor'])[0]['id'],r['id'])
        self.assertFalse((other/'input').exists())
        self.assertFalse((other/store.AREA).exists())

    def test_portable_training(self):
        r = self.publish()
        dataset = learned.backup_training(self.root,r,self.meta)
        self.assertEqual(digest(dataset),digest(self.meta))
        self.assertEqual({p.name for p in dataset.parent.iterdir()},
                         {'manifest.json','training.json','head.png','weight.png'})
        other = self.root/'new'
        other.mkdir()
        self.base(other)
        folder = dataset.parent.parent
        self.assertEqual(ap.restore(other,folder),r)
        self.assertEqual(learned.verify_training(other,r,folder),dataset)
        (dataset.parent/'weight.png').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            learned.verify_training(other,r,folder)
        with self.assertRaises(ValueError):
            learned.backup_training(self.root,r,self.meta)
        self.assertEqual((dataset.parent/'weight.png').read_bytes(),b'changed')

    def test_changed_bundle(self):
        r = self.publish()
        d = ap.backup(self.root,r)
        other = self.root/'empty'
        other.mkdir()
        self.base(other)
        (d/'sample.png').write_bytes(b'another image')
        with self.assertRaises(ValueError):
            ap.restore(other,d)
        self.assertFalse((other/learned.AREA).exists())
        self.assertFalse(ap._file(other,r).exists())


if __name__=='__main__':
    unittest.main()
