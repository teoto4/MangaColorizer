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

    def test_consensus_in_context_with_each_actual_before_image(self):
        image = Image.new('RGB',(480,250),(80,70,100))
        plus = dict(version='moss-plus-1.4.1',detail=dict(before=15,after=7))
        for i,k in enumerate(('hands','consensus','seams','eyes')):
            path = self.work/'moss/plus'/k/'prior.png'
            path.parent.mkdir(parents=True)
            image.save(path)
            plus[k] = dict(changed=3600,prior=digest(path),status='applied')
            image.paste((50,96,116),(10+i*80,10,70+i*80,70))
        image.save(self.dst)
        self.job.update(output_hash=digest(self.dst),color_engine='moss_plus')
        self.job['color_pass'].update(mode='moss_plus',moss_plus=plus)
        self.visit()
        entry = self.view.pages[-1]
        self.assertEqual(entry['mode'],'MOSS+ 1.4.1')
        keys = ['beforehands','beforeconsensus','beforeseams','beforeeyes','result']
        self.assertEqual([(r['start'],r['end']) for r in entry['changes']],list(zip(keys,keys[1:])))
        plus['consensus']['prior'] = 'f'*64
        self.visit()
        self.assertEqual([r['start'] for r in self.view.pages[-1]['changes']],keys[2:4])

    def test_select_only_verified_adjacent_pixel_differences(self):
        image = Image.new('RGB',(480,250),(60,110,120))
        paths = {k:self.work/'moss/plus'/k/'prior.png' for k in ('eyes','seams')}
        for p in paths.values():
            p.parent.mkdir(parents=True)
        image.save(paths['seams'])
        image.paste((50,96,116),(10,10,40,40))
        image.save(paths['eyes'])
        image.paste((74,96,116),(174,79,197,99))
        image.paste((80,91,117),(335,80,349,94))
        image.save(self.dst)
        self.job.update(output_hash=digest(self.dst),color_engine='moss_plus')
        plus = dict(version='moss-plus-1.4',detail=dict(before=15,after=7),
                    seams=dict(changed=900,prior=digest(paths['seams'])),
                    eyes=dict(pixels=656,prior=digest(paths['eyes'])))
        self.job['color_pass'].update(mode='moss_plus',moss_plus=plus)
        self.visit()
        a,b = self.view.pages[-1]['changes']
        self.assertEqual((a['start'],a['end']),('beforeseams','beforeeyes'))
        self.assertEqual((b['start'],b['end']),('beforeeyes','result'))
        self.assertEqual(a['areas'][0]['pixels'],900)
        self.assertEqual([it['pixels'] for it in b['areas']],[460,196])
        self.assertEqual(a['areas'][0]['rect'][:2],[0,0])
        self.assertEqual(b['areas'][0]['center'],[185,89])
        plus['eyes']['pixels'] += 1
        self.visit()
        self.assertEqual(self.view.pages[-1]['changes'],[a])
        paths['eyes'].write_bytes(paths['seams'].read_bytes())
        self.visit()
        self.assertFalse(self.view.pages[-1]['changes'])

    def test_page_lighting_not_reported_as_an_eye_change(self):
        a,b = (self.work/'moss/plus'/s/'prior.png' for s in ('eyes','press'))
        for p in (a,b):
            p.parent.mkdir(parents=True)
        img = Image.new('RGB',(480,250),(60,110,120))
        img.save(a)
        img.paste((50,96,116),(10,10,40,40))
        img.save(b)
        img.paste((80,91,117),(160,0,480,250))
        img.save(self.dst)
        self.job.update(output_hash=digest(self.dst),color_engine='moss_plus')
        plus = dict(version='moss-plus-1.5',detail=dict(before=15,after=7),
                    eyes=dict(pixels=900,prior=digest(a)),
                    press=dict(status='hypothesis',changed=80000,prior=digest(b)))
        self.job['color_pass'].update(mode='moss_plus',moss_plus=plus)
        self.visit()
        entry = self.view.pages[-1]
        self.assertEqual(entry['mode'],'MOSS+ 1.5')
        change, = entry['changes']
        self.assertEqual((change['start'],change['end']),('beforeeyes','beforepress'))
        self.assertEqual(change['areas'][0]['pixels'],900)
        b.write_bytes(a.read_bytes())
        self.visit()
        self.assertFalse(self.view.pages[-1]['changes'])
        self.assertNotIn('beforepress',self.view.pages[-1]['variants'])

    def test_book_does_not_change_preceding_focus_link(self):
        before = self.work/'moss/plus/hands/prior.png'
        before.parent.mkdir(parents=True)
        image = Image.new('RGB',(200,150),(30,45,79))
        image.save(before)
        image.paste((60,65,56),(10,10,40,40))
        image.save(self.dst)
        self.job.update(output_hash=digest(self.dst),color_engine='moss_plus')
        plus = dict(version='moss-plus-1.3',detail=dict(before=15,after=7),
                    hands=dict(status='applied',changed=900,prior=digest(before)))
        self.job['color_pass'].update(mode='moss_plus',moss_plus=plus)
        self.visit()
        book = self.root/'Result/Books/2601'
        book.mkdir(parents=True)
        image.paste((50,59,68),(70,75,90,95))
        image.save(book/self.dst.name)
        page = dict(name=self.dst.name,ink_errors=0,luma_errors=0,changed=400,
                    sha256=digest(book/self.dst.name),
                    source=dict(page=self.job['source_hash'],output=self.job['output_hash']))
        self.view.add_book(book,dict(status='hypothesis',pages=[page],count=1))
        a,b = self.view.pages[0]['changes']
        self.assertEqual((a['start'],a['end']),('beforebook','result'))
        self.assertEqual((b['start'],b['end']),('beforehands','beforebook'))
        self.assertEqual(a['areas'][0]['pixels'],400)
        self.assertEqual(b['areas'][0]['pixels'],900)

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

    def test_verify_each_optional_image_on_14(self):
        paths = {}
        plus = dict(version='moss-plus-1.4',detail=dict(before=15,after=7))
        for key,src in (('eyes',self.ctx),('seams',self.raw)):
            path = self.work/'moss/plus'/key/'prior.png'
            path.parent.mkdir(parents=True)
            path.write_bytes(src.read_bytes())
            paths[key] = path
            plus[key] = dict(prior=digest(path),**({'changed':123} if key=='seams' else {'pixels':47}))
        self.job['color_pass'].update(mode='moss_plus',moss_plus=plus)
        self.job['color_engine'] = 'moss_plus'
        self.visit()
        entry = self.view.pages[-1]
        self.assertEqual(entry['mode'],'MOSS+ 1.4')
        for key,path in paths.items():
            self.assertEqual(self.view.read(entry['variants']['before'+key])[0],path.read_bytes())
        self.assertTrue(any('123' in n for n in entry['notes']))
        self.assertTrue(any('47' in n for n in entry['notes']))
        paths['eyes'].write_bytes(self.raw.read_bytes())
        self.visit()
        last = self.view.pages[-1]['variants']
        self.assertNotIn('beforeeyes',last)
        self.assertIn('beforeseams',last)
        self.assertIn('result',last)
        plus['eyes'] = dict(status='no-profile')
        self.visit()
        self.assertTrue(any('Проверка глаз пропущена' in n for n in self.view.pages[-1]['notes']))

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
        with self.assertRaises(ValueError):
            self.view.render(destination=self.root/'Result/compare.html')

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
