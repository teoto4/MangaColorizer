"""Only verified, explicitly selected original fragments may enter a study."""
import json
from io import BytesIO
from pathlib import Path
import tempfile
import sys
import unittest

from PIL import Image,ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import atelier_originals as ao, atelier_store as store, atelier_profiles, cast_index
from mip.runtime import digest, fingerprint
from mip.knowledge import Knowledge
from mip.studio_cards import work_key


class ScanPortraits(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = Knowledge(self.root/'Logs/platform/knowledge.sqlite3')
        self.folder = self.root/'input/Book/Chapter 1'
        self.folder.mkdir(parents=True)
        self.img = self.folder/'001.png'
        image = Image.new('RGBA',(192,144),(0,0,0,0))
        ImageDraw.Draw(image).rectangle((27,20,65,57),fill=(156,58,18,255))
        image.save(self.img)
        self.groups = {str(self.folder.relative_to(self.root/'input')):[self.img.name]}
        self.work = work_key(self.root/'input',self.folder)
        self.page = digest(self.img)
        self.head = [25,18,68,61]

    def insert(self,*,name='001.png',head=None,status='hypothesis',real=True,group='guess',
               work=None,signature=None,offset=1):
        work = work or self.work
        page = signature or self.page
        entity = fingerprint([name,page,group,head or self.head])
        article = dict(work=work,entity=entity,status='hypothesis',source_only=real,version=cast_index.VERSION,
                       pages=[dict(offset=1,file=name,page=page,size=[192,144])],
                       portraits=[dict(id='actor',status='hypothesis',page=page,offset=offset,
                                       face=[27,26,63,54],head=head or self.head)],
                       groups=[dict(id=group,members=['actor'])])
        self.db.append(work,cast_index.KIND,entity,article,dict(source='source-scans'),status=status)

    def options(self):
        return ao.catalogue(self.root,self.groups)

    def test_paper_transparency_color_and_no_paths(self):
        self.insert()
        book = self.options()
        items = ao.menu(book)
        self.assertEqual(len(items),1)
        self.assertEqual(len(book),2)
        self.assertNotIn(str(self.root),json.dumps(items))
        self.assertNotIn(self.page,json.dumps(items))
        item = items[0]
        self.assertNotEqual(item['id'],item['wide'])
        cut,proof = ao.choose(self.root,self.groups,item['id'])
        broad,_ = ao.choose(self.root,self.groups,item['wide'])
        self.assertEqual(cut.size,(43,43))
        self.assertEqual(cut.getpixel((0,0)),(255,255,255))
        self.assertEqual(cut.getpixel((5,5)),(156,58,18))
        self.assertGreater(broad.width,cut.width)
        self.assertGreater(broad.height,cut.height)
        self.assertEqual(proof['original'],self.page)
        self.assertEqual(proof['status'],'hypothesis')
        self.assertEqual(proof['kind'],'scan')
        img = Image.open(BytesIO(ao.preview(self.root,self.groups,item['id'],book)))
        self.assertEqual(img.size,cut.size)
        self.assertEqual(img.format,'JPEG')

    def test_only_on_explicit_selection(self):
        self.insert()
        entry = ao.menu(self.options())[0]
        out = self.root/'Logs/batch'
        out.mkdir()
        self.assertEqual(store.store_sources(self.root,self.groups,{},out),{})
        request = dict(first=entry['id'],adult=False)
        proof = store.store_sources(self.root,self.groups,request,out)['first']
        self.assertEqual(proof['copy_sha256'],digest(out/'first.png'))
        self.assertEqual(proof['rect'],self.head)
        self.assertEqual(atelier_profiles.menu(self.root,self.groups,request['first']),[])
        with self.assertRaises(ValueError):
            store.store_sources(self.root,self.groups,dict(gesture=entry['wide'],adult=False),out)
        self.assertEqual(digest(self.img),self.page)

    def test_missing_empty_rejected_without_new_database(self):
        blank = self.root/'other'
        blank.mkdir()
        self.assertEqual(ao.catalogue(blank,{}),{})
        self.assertFalse((blank/'Logs').exists())
        self.insert(real=False)
        self.insert(offset=2,group='bad')
        self.insert(name='../001.png')
        self.insert(status='measured',group='old')
        self.assertEqual(self.options(),{})

    def test_identical_portrait_across_two_indices_stays_one(self):
        self.insert()
        token = ao.menu(self.options())[0]['id']
        self.insert(group='a different group')
        items = ao.menu(self.options())
        self.assertEqual(len(items),1)
        self.assertEqual(items[0]['id'],token)

    def test_original_changed_after_preview(self):
        self.insert()
        book = self.options()
        original = ao.menu(book)[0]['id']
        with self.img.open('ab') as stream:
            stream.write(b'changed source')
        with self.assertRaises(ValueError):
            ao.preview(self.root,self.groups,original,book)
        self.assertFalse(self.options())
        with self.assertRaises(ValueError):
            store.source(self.root,self.groups,original)

    def test_cannot_inject_path_or_stale_token(self):
        self.insert()
        item = ao.menu(self.options())[0]
        with self.assertRaises(ValueError):
            ao.choose(self.root,{},item['id'],book=self.options())
        for forged in ['scan-../001.png','scan-'+'a'*40,'scan-','scan-'+str(self.img)]:
            with self.assertRaises(ValueError):
                ao.choose(self.root,self.groups,forged)
        with self.assertRaises(ValueError):
            ao.catalogue(self.root,{'../Logs':['001.png']})

    def test_study_and_sibling_with_same_filename(self):
        self.insert()
        sibling = self.folder.parent/'Chapter 2'
        sibling.mkdir()
        Image.new('RGB',(192,144)).save(sibling/'001.png')
        forbidden = self.root/'input/Study'
        forbidden.mkdir()
        (forbidden/'001.png').write_bytes(self.img.read_bytes())
        self.groups = {'Study':['001.png'],str(sibling.relative_to(self.root/'input')):['001.png']}
        self.insert(work=work_key(self.root/'input',forbidden))
        self.assertFalse(self.options())

    def test_bad_coordinates_cannot_expose_another_image(self):
        self.insert(head=[-3,1,16,24])
        with self.assertRaises(ValueError):
            self.options()
        self.assertEqual(ao.crop([0,5,45,95],[47,96],True),[0,0,47,96])


if __name__=='__main__':
    unittest.main()
