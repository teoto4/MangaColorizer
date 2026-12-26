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

    def test_moss4_planning(self):
        import studio_moss
        for fields,mode,reserved in [({},'cs',1.35),({'first':'a'},'cs',1.35),
            (dict(cast='men',first='a',second='b'),'cs',6.8),
            (dict(cast='men',first='a',second='b',identity='char'),'char',5.6),
            (dict(cast='couple',first='a',second='b',look='c'),'mix',5.6)]:
            q = plan.validate(dict(backbone='moss',steps=28,**fields))
            jobs,_ = atelier.plan_batch(self.root,q,self.root,fields)
            self.assertEqual(atelier.worker_script(self.root,jobs).name,'studio_moss.py')
            self.assertEqual(studio_moss.reserve(jobs),reserved)
            j = jobs[0]
            self.assertEqual((j['engine'],j['cfg'],j['slg'],j['scheduler']),('moss4',4.,22,'simple'))
            self.assertEqual(j['reference_mode'],mode)
        with self.assertRaises(ValueError):
            plan.validate(dict(backbone='moss',style='nero'))

    def test_moss4_proof(self):
        (self.root/'engine/studio_moss.py').write_text('# test fixture')
        def worker(root,folder,jobs,progress):
            for job in jobs:
                fixture(job)
                path = Path(job['output'])
                store.write(path.with_suffix('.moss.json'),dict(sha256=digest(path),slg=[28,28],
                            read_count=28 if job['refs'] and active else 0))
            return 0
        active = True
        data = dict(backbone='moss',media='acting',steps=28)
        study = self.render(data,worker)
        self.assertEqual([x['runtime']['read_count'] for x in study['frames']],[0,28,28,28])
        active = False
        key = atelier.new_run()
        with self.assertRaises(ValueError):
            self.render(data,worker,key)
        receipt = store.find_receipt(self.root,key)
        self.assertEqual(receipt['status'],'incomplete')
        self.assertEqual([x['id'] for x in receipt['frames']],['anchor'])
        self.assertIn('референса',receipt['frame_error'])

    def test_geometry_plan_and_proof(self):
        from mip import atelier_pose as geom
        (self.root/'engine/studio_pose.py').write_text('# test fixture')
        for name in geom.menu()['templates']:
            pose = geom.validate(dict(source=name))
            self.assertEqual(len(pose['points']),17)
            pose['points'][0][0] = 0
            self.assertNotEqual(geom.validate(dict(source=name))['points'][0][0],0)
            self.assertEqual(geom.draw(pose).size,(1024,1024))
        def worker(root,folder,jobs,progress):
            for j in jobs:
                self.assertEqual((j['width'],j['height']),(1024,1024))
                self.assertNotIn('head and shoulders',j['text'])
                self.assertEqual(j['body']['sha256'],digest(folder/'body.png'))
                self.assertEqual(j['body']['strength'],.9)
                fixture(j)
                path = Path(j['output'])
                store.write(path.with_suffix('.body.json'),dict(adapter=j['body']['model'],pose=j['body']['sha256'],
                            sha256=digest(path),layers=508,projections=60,calls=60 if active else 59))
            return 0
        active = True
        req = dict(count=2,body=dict(source='step',weight=90))
        with patch.object(geom,'measure',return_value={'hits':8}):
            study = self.render(req,worker)
        self.assertEqual(study['request']['pose'],'free')
        self.assertEqual(study['request']['size'],'square')
        self.assertEqual([x['observations']['pose']['hits'] for x in study['frames']],[8,8])
        active = False
        with self.assertRaises(ValueError):
            self.render(req,worker)

    def test_geometry_invalid(self):
        for body in (True,{},dict(source='step',weight=True),dict(source='step',weight=170),
                     dict(points=[[100,100]]*17),dict(source='none'),dict(source='rise',stroke=[]),
                     dict(source='step',points=[[10,20]]),dict(source='bound',points=[[100,1024]]*17),
                     dict(source='dance',path='x')):
            with self.subTest(data=str(body)[:30]),self.assertRaises(ValueError):
                plan.validate({'body':body})
        for row in [dict(media='looks'),dict(cast='couple'),dict(backbone='moss')]:
            with self.assertRaises(ValueError):
                plan.validate(dict(row,body=dict(source='chair')))

    def test_geometry_observations(self):
        from mip import atelier_pose as geom
        import numpy as np
        body = geom.validate(dict(source='side'))
        scores = np.ones((17,3),'f')
        scores[:,:2] = body['points']
        scores[5,0] += 90
        scores[6,2] = .12
        picture = Image.new('RGB',(1024,1024))
        with patch.object(geom,'detect',return_value=(-90,scores)):
            m = geom.measure(picture,body)
            self.assertEqual((m['hits'],m['visible'],m['estimate']),(10,11,-90))
            self.assertEqual((m['limbs'].count('hit'),m['limbs'].count('miss'),m['limbs'].count('absent')),(10,1,1))
            self.assertEqual(geom.transfer(picture)['uncertain'],[6])
            scores[6:10,2] = .1
            with self.assertRaises(ValueError):
                geom.transfer(picture)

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
                self.assertEqual(status('atelier/pose',{'id':'x'},False),403)
                self.assertEqual(status('atelier/pose',{'id':'../foo.01'}),400)
                self.assertEqual(status('atelier/status'),200)
                self.assertEqual(status('atelier/direct',{},False),403)
                self.assertEqual(status('atelier/direct',{}),400)
                session.atelier.status = dict(phase='directing',run=atelier.new_run())
                self.assertEqual(status('atelier/generate',{}),409)
                self.assertEqual(status('atelier/stop',{'run':'old'}),409)
                self.assertFalse(session.atelier.status.get('stopping'))
                self.assertEqual(status('atelier/stop',{'run':session.atelier.status['run']}),200)
                self.assertTrue(session.atelier.status.get('stopping'))
                session.atelier.status = dict(phase='drawing',run=atelier.new_run())
                for route in ['close','paint','automatic','studio/train','studio/generate','atelier/generate','atelier/pose','atelier/direct']:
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
