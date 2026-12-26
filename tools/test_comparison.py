"""Read-only local comparison boundaries and honest display of fallbacks."""
import json
from pathlib import Path
import tempfile
import sys
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip.color_compare import Gallery
from mip.runtime import digest


class Comparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.record = self.root/'Logs/2601/1'
        self.work = self.record/'color-engine'
        self.src = self.root/'input/test/line.jpg'
        self.dst = self.root/'Result/test/page.png'
        self.ctx = self.work/'context-2.1.png'
        self.raw = self.work/'moss/raw.png'
        for i,path in enumerate((self.src,self.dst,self.ctx,self.raw)):
            path.parent.mkdir(parents=True,exist_ok=True)
            Image.new('RGB',(50,60),(17,6+i*20,23)).save(path)
        self.template = self.root/'engine/comparison.html'
        self.template.parent.mkdir()
        self.template.write_bytes((ROOT/'engine/comparison.html').read_bytes())
        self.job = dict(source=str(self.src),source_hash=digest(self.src),
                        output=str(self.dst),output_hash=digest(self.dst),
                        color_engine='moss',color_pass=dict(mode='moss',context_sha256=digest(self.ctx),
                        moss=dict(draft=dict(sha256=digest(self.raw)),portraits=3)))
        self.view = Gallery(self.root)

    def visit(self):
        (self.record/'run.json').write_text(json.dumps(self.job),encoding='utf8')
        self.view.add_run(self.record)

    def test_hands_before_after(self):
        before = self.work/'moss/plus/hands/prior.png'
        before.parent.mkdir(parents=True)
        before.write_bytes(self.ctx.read_bytes())
        hands = dict(status='applied',prior=digest(before),proposals=[
            dict(status='applied',rect=[1,4,9,16],changed=53),dict(status='weak')])
        plus = dict(version='moss-plus-1.3',detail=dict(before=15,after=7),hands=hands)
        self.job['color_pass'].update(mode='moss_plus',moss_plus=plus)
        self.visit()
        page = self.view.pages[0]
        self.assertEqual(self.view.read(page['variants']['beforehands'])[0],before.read_bytes())
        self.assertTrue(any('(5, 10)' in v and '53' in v for v in page['notes']))
        hands.update(status='abstained')
        self.visit()
        self.assertNotIn('beforehands',self.view.pages[-1]['variants'])

    def test_second_proof_and_older_label(self):
        second = self.work/'moss/plus/second'
        second.mkdir(parents=True)
        preview,prior = second/'raw.png',second/'prior.png'
        preview.write_bytes(self.raw.read_bytes())
        prior.write_bytes(self.ctx.read_bytes())
        receipt = second/'raw.json'
        receipt.write_text(json.dumps(dict(source='abc',adapter='def',sha256=digest(preview))),encoding='utf8')
        audit = dict(status='applied',secondary=digest(receipt),source='abc',adapter='def',
                     prior=digest(prior),transfer=dict(changed=424))
        plus = dict(version='moss-plus-1.3',detail=dict(before=15,after=7),second=audit)
        self.job['color_pass'].update(mode='moss_plus',moss_plus=plus)
        self.job['color_engine'] = 'moss_plus'
        self.visit()
        page = self.view.pages[-1]
        self.assertEqual(page['mode'],'MOSS+ 1.3')
        self.assertEqual(self.view.read(page['variants']['prior'])[0],prior.read_bytes())
        self.assertEqual(self.view.read(page['variants']['second'])[0],preview.read_bytes())
        self.assertTrue(any('424' in v for v in page['notes']))
        receipt.write_bytes(b'{}')
        self.visit()
        self.assertNotIn('second',self.view.pages[-1]['variants'])
        plus.update(version='moss-plus-1.2',second={})
        self.visit()
        self.assertEqual(self.view.pages[-1]['mode'],'MOSS+ 1.2')
        self.assertNotIn('prior',self.view.pages[-1]['variants'])

    def test_assets_and_local_paths(self):
        self.visit()
        page = self.view.pages[0]
        self.assertEqual(list(page['variants']),['scan','context','raw','result'])
        proof = self.view.render().decode()
        self.assertIn('proof-image/',proof)
        self.assertNotIn(str(self.root),proof)
        self.assertNotIn('/*DATA*/null',proof)
        self.assertNotIn('/input/test/',proof)
        offline = self.view.render(destination=self.root/'Result/compare.html').decode()
        self.assertIn('../input/test/line.jpg',offline)
        self.assertIn('test/page.png',offline)
        self.assertFalse(page['warning'])
        self.assertEqual(self.view.read(page['variants']['scan']),(self.src.read_bytes(),'image/jpeg'))
        self.raw.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.view.read(page['variants']['raw'])

    def test_escape_and_stale(self):
        self.visit()
        with self.assertRaises(ValueError):
            self.view.read('../Config/settings.json')
        with self.assertRaises(ValueError):
            Gallery(self.root).read(self.view.pages[0]['variants']['result'])
        self.view.pages[0]['title'] = '</script><img src=x>'
        self.assertNotIn('</script><img src=x>',self.view.render().decode())
        self.job['output'] = str(self.root/'Config/page.png')
        with self.assertRaises(ValueError):
            self.visit()

    def test_fallback(self):
        self.job['color_pass'] = dict(mode='precise',moss_fallback='Unavailable')
        self.visit()
        self.assertEqual(self.view.pages[0]['mode'],'Precise')
        self.assertTrue(self.view.pages[0]['warning'])
        self.assertNotIn('raw',self.view.pages[0]['variants'])
        self.job.update(review_skipped='stop')
        self.visit()
        self.assertEqual(self.view.pages[1]['mode'],'Черновик')


if __name__=='__main__':
    unittest.main()
