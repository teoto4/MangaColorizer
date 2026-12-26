"""Panel exports are masked, reproducible, offline, and strictly read-only."""

from pathlib import Path
import json
import sys
import tempfile
import unittest

from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'tools'),str(ROOT/'engine')]
from study_panels import METHODS, build, read_run, records
from mip.runtime import digest, fingerprint


class Panels(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root/'Logs/1700/1'
        self.folder.mkdir(parents=True)
        self.scan = self.root/'input/private/secret-pages.png'
        self.out = self.root/'Result/previews/secret-result.png'
        self.run = self.folder/'run.json'
        sources = {}
        for i,k in enumerate(['scan','legacy','precise','context','result']):
            path = {'scan':self.scan,'result':self.out}.get(k,self.folder/'color-engine'/(
                'context-2.1.png' if k=='context' else k+'.png'))
            path.parent.mkdir(parents=True,exist_ok=True)
            pic = Image.new('RGB',(90,60),(i*25,130,80))
            meta = PngImagePlugin.PngInfo()
            meta.add_text('seed','private caption')
            pic.save(path,pnginfo=meta)
            sources[k] = digest(path)
        fields = {k+'_sha256':sources[k] for k in ('legacy','precise','context')}
        self.job = dict(source=str(self.scan),output=str(self.out),source_hash=sources['scan'],
                        output_hash=sources['result'],personal_guidance=False,chapter={},
                        config=dict(fix_memory=False,character_studio=False,format='PNG'),
                        color_panels=[dict(rect=[2,4,50,45]),dict(rect=[48,4,85,59])],
                        color_pass=dict(**fields,mode='moss_plus',moss=dict(base='context'),
                                        moss_plus=dict(version='moss-plus-1.4')))
        self.write()

    def write(self):
        self.run.write_text(json.dumps(self.job),encoding='utf8')

    def make(self,name,**kwargs):
        return build(self.root,[self.folder.parent],suffix=name,seed=134,**kwargs)

    def test_masked_repeatable_clean_crops(self):
        first = self.make('first')
        again = self.make('again')
        self.assertEqual(digest(first),digest(again))
        text = first.read_text('utf8')
        self.assertNotIn('secret-',text)
        self.assertNotIn(str(self.root),text)
        self.assertIn("default-src 'none'",text)
        raw = json.loads((first.parent/'protocol.json').read_bytes())
        key = raw.pop('study')
        self.assertEqual(key,fingerprint(raw))
        self.assertEqual(len(raw['cards']),2)
        for card in raw['cards']:
            self.assertCountEqual(card['order'],METHODS)
            self.assertEqual(len(card['images']),5)
            for tag,item in zip(['scan',*card['order']],card['images']):
                p = first.parent/item['url']
                self.assertEqual(digest(p),item['sha'])
                with Image.open(p) as im:
                    x,y,a,b = card['rect']
                    self.assertEqual(im.size,(a-x,b-y))
                    self.assertNotIn('seed',im.info)
                    self.assertEqual(im.getpixel((1,1))[0],['scan',*METHODS].index(tag)*25)
        with self.assertRaises(FileExistsError):
            self.make('first')
        self.assertEqual(digest(first),digest(again))

    def test_exact_regions_fallback_and_duplicate_pixel_identity(self):
        report = self.job['color_pass']
        report['context_fallback'] = 'Rejected'
        report['moss']['base'] = 'precise'
        del report['context_sha256']
        self.write()
        dest = self.make('fallback',regions=[dict(page=digest(self.scan),rect=[15,5,45,36])])
        data = json.loads((dest.parent/'protocol.json').read_bytes())
        self.assertTrue(data['pages'][0]['context_fallback'])
        card, = data['cards']
        hashes = dict(zip(card['order'],[r['sha'] for r in card['images'][1:]]))
        self.assertEqual(hashes['precise'],hashes['context'])
        self.assertEqual(card['rect'],[15,5,45,36])

    def test_bad_bounds_hash_and_personal_rejected(self):
        for i,box in enumerate(([-1,0,20,20],[0,0,91,60],[1,1,1,2],[True,1,2,2])):
            with self.assertRaises(ValueError):
                self.make('bad-'+str(i),regions=[dict(page=digest(self.scan),rect=box)])
        self.job['config']['fix_memory'] = True
        self.write()
        with self.assertRaises(ValueError):
            read_run(self.root,self.folder)
        self.job['config']['fix_memory'] = False
        self.job['source_hash'] = '0'*64
        self.write()
        with self.assertRaises(ValueError):
            read_run(self.root,self.folder)

    def test_unrelated_original_or_path_is_rejected(self):
        with self.assertRaises(ValueError):
            self.make('different',regions=[dict(page='e'*64,rect=[0,0,30,30])])
        with self.assertRaises(ValueError):
            records(self.root,[self.root/'input'])
        with self.assertRaises(ValueError):
            self.make('../other')
        self.job.update(output=str(self.scan),output_hash=digest(self.scan))
        self.write()
        with self.assertRaises(ValueError):
            read_run(self.root,self.folder)


if __name__=='__main__':
    unittest.main()
