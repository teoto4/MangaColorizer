"""One chapter, independently identified portraits, chroma-only output."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

import guide
from mip import book_palette as palette,book_review as book,book_sources as sources,cast_index
from mip.color_compare import Gallery
from mip.knowledge import Knowledge
from mip.runtime import digest, fingerprint
from mip.studio_cards import work_key


def write(path,payload):
    path.write_text(json.dumps(payload),encoding='utf8')
    return digest(path)


def observe(page,**changes):
    out = dict(id='head'+page,page=page,group='alice',level='night',n=1200,l=52,a=16,b=10,mad=5)
    out.update(changes)
    return out


class Estimates(unittest.TestCase):
    def setUp(self):
        self.target = observe('a',a=2,b=4)
        self.votes = [observe(s) for s in 'bcd']

    def test_one_vote_per_other_page_and_cap(self):
        p = palette.estimate(self.target,self.votes)
        self.assertAlmostEqual(float(np.linalg.norm(p['delta'])),13,places=4)
        self.assertEqual(p['target'],[16.,10.])
        self.assertEqual(p['pages'],3)
        seen = self.votes+[observe('a',a=12),observe('z',group='bob')]
        self.assertEqual(p,palette.estimate(self.target,seen))
        copies = self.votes[:2]+[observe('b',id='zoom'+str(i)) for i in range(25)]
        self.assertIsNone(palette.estimate(self.target,copies))
        shifted = self.votes+[observe('b',a=20) for _ in range(10)]
        self.assertEqual(palette.estimate(self.target,shifted)['target'],p['target'])

    def test_abstain_without_a_reliable_match(self):
        for attr in [dict(n=100),dict(l=24),dict(mad=16),dict(level=None),dict(level='daylight'),
                     dict(level='unknown'),dict(a=14,b=10),dict(a=-20,b=-8),dict(group=None)]:
            with self.subTest(attr=attr):
                self.assertIsNone(palette.estimate(dict(self.target,**attr),self.votes))
        for changes in [[(-16,3),(10,-22),(24,17)],[(1,0)]*3,[(48,4)]*3]:
            votes = [dict(t,a=a,b=b) for t,(a,b) in zip(self.votes,changes)]
            self.assertIsNone(palette.estimate(self.target,votes))

    def test_light_gate(self):
        votes = [dict(t,level='daylight') for t in self.votes]
        self.assertIsNone(palette.estimate(self.target,votes+[observe('e',a=-2,b=-14)]))
        plan = palette.estimate(self.target,votes+[observe('e',a=10,b=7)])
        self.assertEqual(plan['similar_light'],1)
        self.assertTrue(10<plan['target'][0]<16)
        self.assertEqual(len(plan['support']),4)


class EndToEnd(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = Knowledge(self.root/'Logs/platform/knowledge.sqlite3')
        self.originals = self.root/'input/book'
        self.result = self.root/'Result/chapter'
        self.log = self.root/'Logs/job'
        self.cast = self.root/'Result/cast.json'
        self.originals.mkdir(parents=True)
        self.result.mkdir(parents=True)
        self.work = work_key(self.root/'input',self.originals)
        self.files = []
        self.pages = []
        self.portraits = []
        for i in range(1,6):
            self.make(i)
        self.data = dict(work=self.work,entity='source-only',version=cast_index.VERSION,
                         method=cast_index.book.VERSION,status='hypothesis',proof={},source_only=True,
                         pages=self.pages,portraits=self.portraits,
                         groups=[dict(id='cast-a',status='hypothesis',members=[r['id'] for r in self.portraits],block=1)])
        self.data['revision'] = self.db.append(self.work,cast_index.KIND,'source-only',
                                              self.data,dict(source='source-scans'))
        write(self.cast,self.data)

    def make(self,i):
        name = f'{i}.png'
        record = self.log/str(i)
        moss = record/'color-engine/moss'
        plus = moss/'plus'
        plus.mkdir(parents=True)
        scan = self.originals/name
        g = np.full((196,164),240,'uint8')
        g[16:170,24:144] = 123
        g[9+i,12:53] = 4
        g[40:45,74:80] = 0
        Image.fromarray(g).save(scan)
        page = digest(scan)
        self.files.append(scan)
        self.pages.append(dict(offset=i,block=1,file=name,page=page,size=[164,196]))
        entry = dict(id=f'head-{i}',status='hypothesis',offset=i,page=page,frame='p',
                     head=[24,16,144,170],face=[56,71,116,161])
        self.portraits.append(entry)
        output = self.result/name
        rgb = np.repeat(g[:,:,None],3,2)
        rgb[g==123] = [125,120,117] if i==3 else [151,104,89]
        Image.fromarray(rgb).save(output)
        def raster(dst,value):
            Image.fromarray(value).save(dst)
            return digest(dst)
        material = np.where(g==123,3,0).astype('uint8')
        material[25:36,30:54] = 1
        owners = np.ones_like(g)
        owners[35:60,30:52] = 2
        claims = np.ones_like(g,'uint16')
        claims[80:112,120:141] = 2
        checks = [dict(passed=True)]
        layout = dict(source=page,panels=[dict(id='p',rect=[0,0,164,196])])
        parent = dict(version='moss-light-1.1',status='hypothesis',source=page,checks=checks,
                      weights=dict(base='a'*64),layout=dict(sha256=write(moss/'layout.json',layout)),
                      portraits=[entry],claims=raster(moss/'claims.png',claims))
        base = write(moss/'report.json',parent)
        body = dict(version='moss-plus-1.3',status='hypothesis',source=page,checks=checks,parent=base,
                    detail=dict(before=0,after=0),light=dict(rows=[dict(panel='p',light='night')]),
                    model=dict(scan=raster(moss/'scan.png',g)),
                    maps=dict(materials=raster(plus/'materials.png',material),
                              owners=raster(plus/'owners.png',owners),
                              strength=raster(plus/'strength.png',np.full_like(g,225))))
        sha = write(plus/'report.json',body)
        cfg = dict(color_engine='moss_plus',fix_memory=False,personal_guidance=False,
                   character_studio=False,mode='chapter',format='PNG')
        cp = dict(moss=dict(parent,portraits=1,report_sha256=base,page=checks[0]),
                  moss_plus=dict(body,report_sha256=sha,page=checks[0]),version=body['version'],
                  requested_mode='moss_plus',mode='moss_plus',ink_errors=0,page=page)
        job = dict(source=str(scan),source_hash=page,output=str(output),output_hash=digest(output),
                   color_engine='moss_plus',config=cfg,chapter=dict(approved=False),independent=False,
                   personal_guidance=False,boxes=[[],[]],ink_errors=0,color_pass=cp)
        write(record/'run.json',job)

    def run_book(self,**kwargs):
        return book.publish(self.root,self.log,cast=self.cast,db=self.db,**kwargs)

    def test_publication_versions_and_protection(self):
        before = {p:digest(p) for p in self.root.rglob('*.png')}
        folder,info = self.run_book()
        self.assertEqual(info['changed'],1)
        for i,row in enumerate(info['pages'],1):
            self.assertEqual(row['name'],f'{i}.png')
            self.assertEqual(row['sha256'],digest(folder/row['name']))
            self.assertEqual(row['sha256']!=row['source']['output'],i==3)
        self.assertEqual(before,{p:digest(p) for p in before})
        old = np.array(Image.open(self.result/'3.png'))
        new = np.array(Image.open(folder/'3.png'))
        self.assertTrue(np.array_equal(cv2.cvtColor(old,cv2.COLOR_RGB2GRAY),cv2.cvtColor(new,cv2.COLOR_RGB2GRAY)))
        diff = np.any(new!=old,2)
        self.assertFalse(diff[40:45,74:80].any()) # ink
        self.assertFalse(diff[25:36,30:54].any()) # skin
        self.assertFalse(diff[35:60,30:52].any()) # conflicting owner
        self.assertFalse(diff[80:112,120:141].any()) # conflicting claim
        self.assertFalse(diff[105:140,70:102].any()) # central face
        self.assertTrue(diff[46:60,70:100].all())
        stored = self.db.get(self.work,book.KIND,info['entity'])
        self.assertEqual(stored.value,json.loads((folder/'report.json').read_bytes()))
        self.assertEqual(stored.status,'hypothesis')
        self.assertIsNone(self.db.get(self.work,book.KIND,info['entity'],confirmed_only=True))
        copied,again = self.run_book()
        self.assertNotEqual(copied,folder)
        self.assertEqual(again['pages'],info['pages'])
        self.assertEqual(again['revision'],2)


    def test_gallery_matches_order_and_checks_downloads(self):
        folder,info = self.run_book()
        gallery = Gallery(self.root)
        for record in book.records(self.root,self.log):
            gallery.add_run(record)
        original = gallery.pages[2]['variants']['result']
        with self.assertRaises(ValueError):
            gallery.add_book(folder,dict(info,pages=list(reversed(info['pages']))))
        self.assertNotIn('beforebook',gallery.pages[2]['variants'])
        gallery.add_book(folder,info)
        keys = gallery.pages[2]['variants']
        self.assertEqual(keys['beforebook'],original)
        self.assertEqual(gallery.read(keys['result'])[0],(folder/'3.png').read_bytes())
        (folder/'3.png').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            gallery.read(keys['result'])
        self.assertEqual(gallery.read(original)[0],(self.result/'3.png').read_bytes())

    def test_stale_outputs_or_layers_are_not_accepted(self):
        art = self.log/'2/color-engine/moss'
        for file in [self.originals/'3.png',self.result/'1.png',art/'scan.png',art/'claims.png',
                     art/'layout.json',art/'plus/materials.png',art/'plus/owners.png',art/'plus/strength.png']:
            with self.subTest(file=file):
                old = file.read_bytes()
                file.write_bytes(old+b'changed')
                with self.assertRaises(ValueError):
                    self.run_book()
                file.write_bytes(old)
        self.assertFalse((self.root/'Result/Books').exists())

    def test_cannot_mix_work_or_feed_back_manual_or_partial_runs(self):
        with self.assertRaises(ValueError):
            self.run_book(paths=list(reversed(self.files)))
        with self.assertRaises(ValueError):
            self.run_book(expected=list(reversed(book.records(self.root,self.log))))
        with self.assertRaises(ValueError):
            book.records(self.root,self.root/'input')
        path = self.log/'1/run.json'
        job = json.loads(path.read_bytes())
        for fields in [dict(independent=True),dict(personal_guidance=True),dict(review_skipped=True),
                       dict(config=dict(job['config'],fix_memory=True)),dict(config=dict(job['config'],seed=997)),
                       dict(config=dict(job['config'],format='JPG')),dict(chapter=dict(approved=True))]:
            write(path,dict(job,**fields))
            with self.assertRaises(ValueError):
                self.run_book()
        self.assertFalse((self.root/'Result/Books').exists())

    def test_original_only_roster_and_ambiguity(self):
        for changes in [dict(source_only=False),dict(work='other'),dict(pages=self.pages[:-1]),
                        dict(revision=123),dict(portraits=self.portraits[:-1])]:
            write(self.cast,dict(self.data,**changes))
            with self.assertRaises(ValueError):
                self.run_book()
        wrong = dict(self.data,groups=self.data['groups']+[dict(self.data['groups'][0],id='new')])
        with self.assertRaises(ValueError):
            sources._membership(wrong)

    def test_abort_no_evidence_and_no_incomplete_outputs(self):
        with self.assertRaises(InterruptedError):
            self.run_book(stop=lambda:True)
        with patch.object(palette,'estimate',return_value=None):
            folder,info = self.run_book()
        self.assertIsNone(folder)
        self.assertEqual(info['reason'],'no-evidence')
        with patch.object(palette,'apply',return_value=dict(mask=0,changed=0)):
            folder,info = self.run_book()
        self.assertIsNone(folder)
        self.assertFalse((self.root/'Result/Books').exists())

    def test_guide_completed_automatic_chapter(self):
        (self.root/'Config').mkdir()
        cfg = dict(format='PNG',mode='chapter',personal_guidance=False)
        write(self.root/'Config/settings.json',cfg)
        obj = guide.Session(self.root/'input',self.root/'Result',self.root/'tmp')
        obj.choose('book',[f.name for f in self.files])
        obj.request_book(True,'moss_plus',cfg)
        obj.color_options = dict(color_engine='moss_plus',color_generator='flux')
        def completed(*args,progress,**kwargs):
            self.assertEqual(kwargs['pages'],self.files)
            for i,path in enumerate(book.records(self.root,self.log),1):
                progress(record=path,done=i)
            return 0
        def roster(root,files,folder,**kwargs):
            folder.mkdir(parents=True)
            write(folder/'cast.json',self.data)
        with patch.object(guide,'ROOT',self.root), patch.object(guide.paint,'run',completed), \
                patch.object(cast_index,'build',roster):
            obj.automatic()
        self.assertIn('Уточнены оттенки',obj.status['message'])
        self.assertEqual(obj.status['phase'],'done')
        self.assertEqual(len(obj.records),5)
        self.assertIn('beforebook',obj.gallery.pages[2]['variants'])
        self.assertFalse((self.log/'active').exists())

    def test_guide_validates_and_does_not_change_default(self):
        obj = guide.Session(self.root/'input',self.root/'Result',self.root/'tmp')
        obj.personal = False
        obj.choose('book',[f.name for f in self.files])
        cfg = dict(format='PNG',mode='chapter')
        self.assertFalse(obj.book_requested)
        obj.request_book(True,'moss_plus',cfg)
        self.assertTrue(obj.book_requested)
        for choice in ['legacy','moss','context']:
            with self.assertRaises(ValueError):
                obj.request_book(True,choice,cfg)
            self.assertFalse(obj.book_requested)
        obj.choose('book',[f.name for f in self.files],mode='single')
        with self.assertRaises(ValueError):
            obj.request_book(True,'moss_plus',cfg)


if __name__=='__main__':
    unittest.main()
