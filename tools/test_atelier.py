"""Atelier contracts on temporary local assets. No diffusion, downloads or real cards."""
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import sys
import urllib.error
import urllib.parse
import urllib.request

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

import guide
from mip import atelier, atelier_plan as plan, atelier_store as store, portrait_score
from mip.knowledge import Knowledge
from mip.runtime import digest, local_gpu_job


def fixture(job,colour=(173,49,121)):
    im = Image.new('RGB',(job['width'],job['height']),colour)
    ImageDraw.Draw(im).ellipse((22,44,422,481),fill=(220,247,139))
    im.save(job['output'])


class Atelier(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root/'engine').mkdir()
        (self.root/'input').mkdir()
        (self.root/'engine/studio_anima.py').write_text('# test fixture')
        self.db = Knowledge(self.root/'test.sqlite3')

    def fake(self,root,folder,jobs,progress):
        for i,j in enumerate(jobs):
            fixture(j,(30+i*20,50,157))
        return 0

    def render(self,data,worker=None,run=None):
        with patch.object(store,'verify',return_value={'example':'xx'}), patch.object(
                atelier,'execute',side_effect=worker or self.fake), patch.object(
                atelier,'vram_monitor',return_value=None), patch.object(
                portrait_score,'Reader',side_effect=ValueError('offline')):
            return atelier.render(self.root,{},run or atelier.new_run(),data,lambda **k:None,db=self.db)

    def test_bad_requests(self):
        for data in (None,[],{'width':1},dict(text='a'*1201),dict(style='/?'),dict(identity='cs'),
                dict(seed=-1),dict(seed=True),dict(seed=2**31),dict(steps='30'),dict(count=5),
                dict(adult=1),dict(media='triptych',text='x\ny'),dict(outfit='nude'),dict(mood='ahegao'),
                dict(cast='couple',first='xx'),dict(cast='women',first='xx',second='xx'),
                dict(pose='kiss'),dict(look='x',first='x'),dict(look='x',media='looks'),
                dict(cast='men',media='acting'),dict(setting='custom',text='  ')):
            with self.subTest(data=str(data)[:46]),self.assertRaises(ValueError):
                plan.validate(data)

    def test_same_seed_and_identity_when_comparing_styles(self):
        q = plan.validate(dict(media='looks',style='ink',seed=180,traits='braided hair'))
        jobs,rows = atelier.plan_batch(self.root,q,self.root,{})
        self.assertEqual(len(jobs),4)
        self.assertEqual(rows[0][0],'anchor')
        self.assertEqual([x[1]['style'] for x in rows[1:]],['ink','wash','classic'])
        for j in jobs[1:]:
            self.assertEqual(j['reference_mode'],'char')
            self.assertEqual(j['seed'],180)
            self.assertEqual(j['refs'],[jobs[0]['output']])
            self.assertIn('braided hair',j['text'])
        self.assertFalse(jobs[0]['refs'])
        faces = list(plan.layouts(plan.validate(dict(media='acting',mood='smile'))))
        self.assertEqual(len(set(x['mood'] for x in faces)),3)
        self.assertTrue(all(x['pose']=='head' for x in faces))

    def test_cast_and_style_roles(self):
        for keys,mode,duo in [(('look',),'style',False),(('first',),'cs',False),
                                  (('first','look'),'mix',False),(('first','second','look'),'mix',True),
                                  (('first','second'),'cs',True)]:
            refs = {k:k for k in keys}
            q = plan.validate(dict(cast='couple' if duo else 'woman',**refs))
            jobs,_ = atelier.plan_batch(self.root,q,self.root,refs)
            self.assertEqual([Path(p).stem for p in jobs[0]['refs']],list(keys))
            self.assertEqual(jobs[0]['reference_mode'],mode)
            self.assertEqual(jobs[0]['two_characters'],duo)
        with self.assertRaises(ValueError):
            plan.recipe(q,[])

    def test_page_order_and_unconfirmed_history(self):
        entry = self.render(dict(media='triptych',text='wide\nreaction\nending',style='ink',seed=25))
        key = entry['run']
        self.assertEqual(entry['status'],'draft')
        self.assertEqual(entry['provenance'],'alternative')
        self.assertEqual([f['id'] for f in entry['frames']],['anchor','01','02','03','page'])
        folder = self.root/store.AREA/key
        rects = entry['frames'][-1]['observations']['rects']
        self.assertGreater(rects[1][0],rects[2][0])
        self.assertLess(rects[0][3],rects[1][1])
        with Image.open(folder/'page.png') as im:
            self.assertEqual(im.size,(1760,2467))
            for ix,r in enumerate(rects,1):
                a = im.getpixel((r[0]+5,r[1]+5))
                self.assertEqual(len(set(a)),1)
                with Image.open(folder/f'{ix:02}.png') as panel:
                    self.assertEqual(panel.getpixel((5,5)),a)
        self.assertEqual(self.db.get(store.WORK,'generation.study',key).status,'hypothesis')
        self.assertIsNone(self.db.get(store.WORK,'generation.study',key,confirmed_only=True))
        self.assertFalse((self.root/'Logs/platform/knowledge.sqlite3').exists())
        self.assertEqual(store.archive(self.root)[0]['run'],key)
        with self.assertRaises(ValueError):
            self.render(dict(first=key+'.page'))
        with self.assertRaises(FileExistsError):
            self.render({},run=key)

    def test_interrupted_series_preserves_finished_images(self):
        def stop(root,folder,jobs,progress):
            fixture(jobs[0])
            (folder/'stop.request').touch()
            return 0
        record = self.render(dict(count=3),stop)
        self.assertEqual(record['status'],'stopped')
        self.assertEqual(len(record['frames']),1)
        def fail(root,folder,jobs,progress):
            fixture(jobs[0])
            Path(jobs[1]['output']).write_bytes(b'bad')
            return 1
        identifier = atelier.new_run()
        with self.assertRaises(ValueError):
            self.render(dict(count=3),fail,identifier)
        data = store.find_receipt(self.root,identifier)
        self.assertEqual(data['status'],'incomplete')
        self.assertEqual(len(data['frames']),1)
        self.assertTrue(store.image(self.root,identifier+'.01',False).startswith(b'\x89PNG'))

    def test_assets_and_provenance(self):
        r = self.render(dict(adult=True,outfit='nude',style='ink'))
        uid = r['run']+'.01'
        with self.assertRaises(ValueError):
            self.render(dict(first=uid))
        with Image.open(io.BytesIO(store.image(self.root,uid,True))) as im:
            self.assertLessEqual(im.width,300)
            self.assertLessEqual(im.height,330)
        again = self.render(dict(first=uid,adult=True))
        self.assertEqual(again['references']['first']['sha256'],r['frames'][0]['sha256'])
        self.assertEqual(again['frames'][0]['recipe']['refs'],['first.png'])
        self.assertNotIn(str(self.root),json.dumps(again))
        path,_,_ = store.frame(self.root,uid)
        path.write_bytes(b'changed test fixture')
        for token in [uid,uid+'../../x','../x.01','..\\x.01',r['run']+'.02',uid+'.01','invalid']:
            with self.assertRaises(ValueError):
                store.image(self.root,token,False)
        with self.assertRaises(ValueError):
            self.render(dict(first=uid,adult=True))

    def test_weights_and_lock(self):
        path = self.root/'engine/studio_runtime/comfy/models/test.safetensors'
        path.parent.mkdir(parents=True)
        path.write_bytes(b'test')
        reg = {'k':dict(path=path.name,bytes=4,sha256=digest(path))}
        self.assertEqual(store.sign(self.root,reg,{},'k'),digest(path))
        path.write_bytes(b'fail')
        with self.assertRaises(ValueError):
            store.sign(self.root,reg,{},'k')
        with local_gpu_job(self.root),self.assertRaises(ValueError):
            self.render({})

    def test_canonical_orientation(self):
        up = dict(face=[8,42,90,91],head=[0,0,100,100],face_score=.8,head_score=.8)
        down = dict(up,face=[8,9,90,58],face_score=.83)
        a,_ = portrait_score.orientation([up],2,1)
        b,_ = portrait_score.orientation([down],0,1)
        self.assertGreater(a,b)

    def test_loopback_and_exclusion(self):
        # The real request handler with a temporary root and no GPU tasks.
        session = guide.Session(self.root/'input',self.root/'Result',self.root/'Logs/guides')
        ready = threading.Event()
        urls = []
        def launched(url):
            urls.append(url)
            ready.set()
        with patch.object(guide,'ROOT',self.root),patch.object(guide.webbrowser,'open',launched):
            thread = threading.Thread(target=guide.serve,args=(session,),daemon=True)
            thread.start()
            self.assertTrue(ready.wait(8))
            base = urls[0]
            origin = 'http://'+urllib.parse.urlsplit(base).netloc
            def status(path,post=None,ok=True):
                headers = {'Origin':origin,'X-Guide':'1'} if ok else {}
                req = urllib.request.Request(base+path,None if post is None else json.dumps(post).encode(),headers)
                try:
                    with urllib.request.urlopen(req,timeout=5) as response:
                        return response.status
                except urllib.error.HTTPError as error:
                    error.close()
                    return error.code
            try:
                self.assertEqual(status('atelier/index'),200)
                self.assertEqual(status('atelier/generate',{},False),403)
                self.assertEqual(status('atelier/asset?id=../x.01'),400)
                self.assertEqual(status('atelier/generate',{'pose':'bad'}),400)
                self.assertEqual(status('atelier/status'),200)
                session.atelier.status = dict(phase='drawing',run=atelier.new_run())
                for route in ['close','paint','automatic','studio/train','studio/generate','atelier/generate']:
                    self.assertEqual(status(route,{}),409)
                self.assertEqual(status('atelier/stop',{}),200)
                self.assertTrue(session.atelier.status.get('stopping'))
            finally:
                if session.atelier:
                    session.atelier.status = dict(phase='idle')
                status('close',{})
                thread.join(5)
                self.assertFalse(thread.is_alive())


if __name__=='__main__':
    unittest.main()
