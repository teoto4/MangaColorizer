"""Only an exact, clean page may furnish an optional colour hypothesis."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image,ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import atelier_color as tint,atelier_originals as scans,atelier_store as store,atelier_plan as plan
from mip import cast_index
from mip.knowledge import Knowledge
from mip.runtime import digest, fingerprint
from mip.studio_cards import work_key


class Colour(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = Knowledge(self.root/'Logs/platform/knowledge.sqlite3')
        self.img = self.root/'input/book/1.png'
        self.out = self.root/'Result/chapter/1.png'
        for f,c in [(self.img,(90,90,90)),(self.out,(134,76,37))]:
            f.parent.mkdir(parents=True)
            image = Image.new('RGB',(140,200),'white')
            ImageDraw.Draw(image).rectangle((31,20,76,105),fill=c)
            image.save(f)
        self.page = digest(self.img)
        self.groups = dict(book=[self.img.name])
        work = work_key(self.root/'input',self.img.parent)
        article = dict(work=work,entity='b',status='hypothesis',source_only=True,version=cast_index.VERSION,
                       pages=[dict(offset=1,file='1.png',page=self.page,size=[140,200])],
                       portraits=[dict(id='x',status='hypothesis',page=self.page,offset=1,
                                       face=[35,28,63,69],head=[26,17,76,88])],
                       groups=[dict(id='g',members=['x'])])
        self.db.append(work,cast_index.KIND,'b',article,dict(source='source-scans'),status='hypothesis')
        self.run = self.root/'Logs/work/01/run.json'
        folder = self.run.parent/'color-engine/moss'
        (folder/'plus').mkdir(parents=True)
        self.base = folder/'report.json'
        self.extra = folder/'plus/report.json'
        checks = [dict(passed=True)]
        light = dict(version='moss-light-1.1',status='hypothesis',source=self.page,
                     weights=dict(model='c'*64),checks=checks)
        store.write(self.base,light)
        plus = dict(version='moss-plus-1.3',status='hypothesis',source=self.page,
                    parent=digest(self.base),checks=checks)
        store.write(self.extra,plus)
        cfg = dict(color_engine='moss_plus',fix_memory=False,personal_guidance=False,character_studio=False)
        cp = dict(moss=dict(light,report_sha256=digest(self.base),page=checks[0]),
                  moss_plus=dict(plus,report_sha256=digest(self.extra),page=checks[0]),version=plus['version'],
                  requested_mode='moss_plus',mode='moss_plus',ink_errors=0,page=self.page)
        self.job = dict(source=str(self.img),source_hash=self.page,output=str(self.out),output_hash=digest(self.out),
                        config=cfg,chapter=dict(approved=False),personal_guidance=False,ink_errors=0,color_pass=cp)
        store.write(self.run,self.job)
        self.book = scans.catalogue(self.root,self.groups)
        self.a,self.b = self.book.keys()

    def register(self,token=''):
        return tint.register(self.root,self.groups,self.run,token=token)

    def test_registration_menu_identity_and_selection(self):
        self.assertEqual(len(self.register()),2)
        row, = self.register(self.a)
        self.assertEqual(self.register(self.a),[row])
        menu = tint.menu(self.root,self.groups,self.a)
        self.assertEqual([m['id'] for m in menu],[row['id']])
        self.assertNotIn(str(self.root),json.dumps(menu))
        self.assertEqual(menu[0]['status'],'hypothesis')
        self.assertTrue(tint.preview(self.root,self.groups,self.a,row['id']).startswith(bytes([255,216])))
        for with_tint,sample in [(False,(90,90,90)),(True,(134,76,37))]:
            request = plan.validate(dict(first=self.a,tint=row['id'] if with_tint else ''))
            out = self.root/str(with_tint)
            out.mkdir()
            evidence = store.store_sources(self.root,self.groups,request,out)['first']
            self.assertEqual(evidence['id'],self.a)
            self.assertEqual(evidence['original'],self.page)
            self.assertEqual(evidence.get('tint'),row if with_tint else None)
            with Image.open(out/'first.png') as pic:
                self.assertEqual(pic.getpixel((14,16)),sample)
        self.assertEqual(self.page,digest(self.img))

    def test_wrong_anchor_moved_page_and_changed_variant(self):
        row, = self.register(self.a)
        with self.assertRaises(ValueError):
            tint.preview(self.root,self.groups,self.b,row['id'])
        with self.assertRaises(ValueError):
            tint.menu(self.root,{},self.a,book=self.book)
        tint._cached(self.root,row).write_bytes(self.out.read_bytes())
        self.assertEqual(tint.menu(self.root,self.groups,self.a),[])
        with self.assertRaises(ValueError):
            tint.preview(self.root,self.groups,self.a,row['id'])
        with self.assertRaises(ValueError):
            self.register(self.a)

    def test_rejects_personal_fallback_and_ink_errors(self):
        for addr,key,value in [('','personal_guidance',True),('config','personal_guidance',True),
                               ('config','fix_memory',True),('config','character_studio',True),
                               ('chapter','approved',True),('color_pass','page','a'*64),
                               ('color_pass','mode','precise'),('color_pass','ink_errors',1),('','ink_errors',1),
                               ('','output_hash','c'*64),('','source_hash','a'*64)]:
            j = json.loads(json.dumps(self.job))
            (j[addr] if addr else j)[key] = value
            store.write(self.run,j)
            with self.subTest(key=key),self.assertRaises(ValueError):
                self.register()
        self.job['color_pass']['moss_plus']['page'] = dict(passed=False)
        store.write(self.run,self.job)
        with self.assertRaises(ValueError):
            self.register()
        self.assertFalse((self.root/tint.AREA).exists())

    def test_changed_reports_files_and_paths(self):
        with self.assertRaises(ValueError):
            tint.read_run(self.root,self.img)
        with self.assertRaises(ValueError):
            tint.register(self.root,self.groups,self.run,token='../bad')
        for field in ('source','output'):
            store.write(self.run,dict(self.job,**{field:str(self.root/'place.png')}))
            with self.assertRaises(ValueError):
                self.register()
        store.write(self.run,self.job)
        for file in (self.base,self.extra,self.img,self.out):
            old = file.read_bytes()
            file.write_bytes(old+b'!')
            with self.assertRaises(ValueError):
                self.register()
            file.write_bytes(old)

    def test_recovery_identity_and_immutable_backups(self):
        row, = self.register(self.a)
        copy = tint.backup(self.root,row)
        new = Knowledge(self.root/'Logs/new.sqlite3')
        self.assertEqual(row,tint.restore(self.root,copy,db=new))
        self.assertEqual(row,tint.restore(self.root,copy,db=new))
        # The source catalogue has not yet been restored in this database.
        with self.assertRaises(ValueError):
            tint.menu(self.root,self.groups,self.a,db=new)
        self.assertEqual(tint.menu(self.root,self.groups,self.a,book=self.book,db=new)[0]['id'],row['id'])
        file = copy/'proof.json'
        store.write(file,dict(row,engine='moss-plus-4.1'))
        with self.assertRaises(ValueError):
            tint.restore(self.root,copy)
        with self.assertRaises(ValueError):
            tint.backup(self.root,row)

    def test_exact_matte_and_reject_wrong_alpha(self):
        run = tint.read_run(self.root,self.run)
        mask = self.root/'Logs/proof.f32'
        rect = [20,10,90,112]
        area = np.full((102,70,1),.638,dtype='<f4')
        area.tofile(mask)
        im = tint._cut(run[0],rect,(56,75),area)
        info = dict(id='learn-'+'5'*64,adult=True,page=self.page,sha256=fingerprint('ex'),rect=rect)
        row = tint._pair(self.root,im,info,run,self.db,mask)
        self.assertEqual(row['matte'],digest(mask))
        self.assertEqual(tint.choose(self.root,info,row['id'])[0].tobytes(),
                         tint._cut(run[1],rect,(56,75),area).tobytes())
        for wrong in [np.nan,1.3,-1.2,.8]:
            np.full(area.shape,wrong,dtype='<f4').tofile(mask)
            with self.assertRaises(ValueError):
                tint._pair(self.root,im,info,run,self.db,mask)
        with self.assertRaises(ValueError):
            tint._pair(self.root,im,info,run,self.db,None)
        mask.write_bytes(b'wrong size')
        with self.assertRaises(ValueError):
            tint._pair(self.root,im,info,run,self.db,mask)

    def test_no_injection_or_auto_promotion(self):
        self.assertEqual(plan.validate(dict(first=self.a))['tint'],'')
        for token in ['../sample','../../','',None,42,[],{},'card-'+'e'*64]:
            if token!='':
                with self.assertRaises(ValueError):
                    plan.validate(dict(first=self.a,tint=token))
        for first in ['','card-4','any.png']:
            with self.assertRaises(ValueError):
                plan.validate(dict(first=first,tint='tint-'+'5'*64))
        with self.assertRaises(ValueError):
            plan.validate(dict(first=self.a,second=self.b,cast='women',tint='tint-'+'5'*64))


if __name__=='__main__':
    unittest.main()
