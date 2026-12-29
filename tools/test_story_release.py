from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import story_release as sr


class BookTests(unittest.TestCase):
    def setUp(self):
        tree = tempfile.TemporaryDirectory()
        self.addCleanup(tree.cleanup)
        self.root = Path(tree.name).resolve()
        self.work = self.root/'Logs/review'
        self.job = self.work/'jobs/checked'
        self.job.mkdir(parents=True)
        for obj in [patch.object(sr, 'ROOT', self.root), patch.object(sr, 'code', return_value={'config':'v1'}),
                    patch.object(sr, 'worker', side_effect=AssertionError('unexpected render')),
                    redirect_stdout(io.StringIO())]:
            obj.__enter__()
            self.addCleanup(obj.__exit__, None, None, None)
        self.a = self.page('input/book/cover.png', (0,128,255), 'keep')
        self.b = self.page('Logs/review/zip/book/2.png', (222,222,222), 'color')

    def page(self, name, pixel, action):
        file = self.root/name
        file.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (333,451), pixel).save(file)
        return dict(book='one', source=name, sha256=sr.digest(file), language='ru', action=action,
                    prompt='comic. The left earring is gold. Slate wall, cream floor.' if action=='color' else '')

    def test_prepare_idempotent_only_makes_monochrome_color_scans(self):
        plan = sr.prepare(self.work,self.job,[self.a,self.b])
        self.assertEqual(plan, sr.prepare(self.work,self.job,[self.a,self.b]))
        self.assertFalse((self.job/'scans/001.png').exists())
        with Image.open(self.job/'scans/002.png') as im:
            self.assertEqual((im.size,im.mode), ((333,451),'L'))
        self.assertEqual(sr.read(self.job/'plan.json')['pages'][0]['size'], [333,451])
        self.assertFalse(sr.execute(self.work,self.job,False))
        self.assertFalse((self.job/'Raw').exists())

    def test_paths_stay_local_to_the_review(self):
        for name in ['Logs/other/a.png', 'Logs/review/else/2.png', 'Result/2.png',
                     'input/book/../book/cover.png', str(self.root/self.a['source'])]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                sr.path_for(self.root,self.work,name)

    def test_no_singles_duplicates_unresolved_or_mixed(self):
        for rows in [[self.a],[self.b,self.b],[self.a,dict(self.b,book='two')],
                     [self.a,dict(self.b,action='hold')],[self.a,dict(self.b,language='')],
                     [dict(self.a,prompt='no'),self.b]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                sr.check_order(self.root,self.work,rows)

    def test_no_freeform_worker_or_token_markers(self):
        for msg in ['', 'comic. too short', 'x'*1200, self.b['prompt']+' <|im_end|>', None]:
            with self.subTest(msg=msg), self.assertRaises(ValueError):
                sr.check_order(self.root,self.work,[self.a,dict(self.b,prompt=msg)])

    def test_color_original_cannot_be_regenerated_by_mistake(self):
        item = dict(self.a,action='color',prompt=self.b['prompt'])
        with self.assertRaisesRegex(ValueError,'color original'):
            sr.prepare(self.work,self.job,[item,self.b])
        self.assertFalse((self.job/'plan.json').exists())

    def test_wrong_hash(self):
        with self.assertRaisesRegex(ValueError, 'Original changed'):
            sr.prepare(self.work,self.job,[self.a,dict(self.b,sha256='0'*64)])

    def test_reject_transparent_animated_or_oversize_scans(self):
        for mode in ('transparent','animated','too_large'):
            dest = self.root/'input/book/second.png'
            if mode=='transparent':
                Image.new('RGBA',(440,540)).save(dest)
            elif mode=='animated':
                Image.new('L',(440,540)).save(dest,save_all=True,append_images=[Image.new('L',(440,540),135)])
            else:
                Image.new('L',(2496,512)).save(dest)
            item = dict(self.b,source='input/book/second.png',sha256=sr.digest(dest))
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                sr.prepare(self.work,self.job,[self.a,item])

    def test_stop_resume_keeps_exact_bytes_and_no_worker(self):
        sr.prepare(self.work,self.job,[self.a,dict(self.b,action='keep',prompt='')])
        flag = self.work/'STOP'
        flag.touch()
        self.assertFalse(sr.execute(self.work,self.job,True))
        self.assertFalse((self.job/'edition.json').exists())
        flag.unlink()
        self.assertTrue(sr.execute(self.work,self.job,True))
        manifest = self.job/'edition.json'
        old = manifest.read_bytes()
        self.assertEqual((self.root/self.a['source']).read_bytes(),(self.job/'Raw/001.png').read_bytes())
        self.assertTrue(sr.execute(self.work,self.job,True))
        self.assertTrue(sr.execute(self.work,self.job,False))
        self.assertEqual(old, manifest.read_bytes())
        (self.job/'Raw/001.png').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            sr.execute(self.work,self.job,False)
        with self.assertRaises(FileExistsError):
            sr.execute(self.work,self.job,True)

    def test_stale_recipe_or_original(self):
        sr.prepare(self.work,self.job,[self.a,self.b])
        with patch.object(sr,'code',return_value={'config':'v2'}),self.assertRaisesRegex(ValueError,'Edition mismatch'):
            sr.execute(self.work,self.job,True)
        (self.root/self.a['source']).write_bytes(b'new')
        with self.assertRaisesRegex(ValueError, 'Changed original'):
            sr.execute(self.work,self.job,True)

    def test_log_cannot_trigger_retry_unless_reviewed(self):
        sr.prepare(self.work,self.job,[self.a,self.b])
        log = self.job/'002.log'
        for incomplete in ['','noise\n',('SCENE_PROBE '+'a'*64+'\n')*2]:
            log.write_text(incomplete,encoding='utf8')
            with self.subTest(log=incomplete),self.assertRaisesRegex(ValueError,'Unfinished log'):
                sr.execute(self.work,self.job,True)
            self.assertFalse((self.job/'edition.json').exists())

    def test_recovers_verified_raw_from_completed_log(self):
        sr.prepare(self.work,self.job,[self.a,self.b])
        tag = 'b'*64
        (self.job/'002.log').write_text('SCENE_PROBE '+tag+'\n',encoding='utf8')
        asset = self.root/self.b['source']
        with patch.object(sr,'verify',return_value=(asset,dict(sha256=sr.digest(asset)))) as proof:
            self.assertTrue(sr.execute(self.work,self.job,True))
            self.assertTrue(sr.execute(self.work,self.job,False))
            self.assertEqual(proof.call_count,2)
            self.assertEqual(proof.call_args.args[-1],tag)
        self.assertTrue((self.job/'proof/002.json').exists())
        self.assertEqual(sr.digest(asset),sr.digest(self.job/'Raw/002.png'))

    def test_native_receipt_and_source_scan(self):
        plan=sr.prepare(self.work,self.job,[self.a,self.b])
        row=plan['pages'][1]
        for name in ['Config/moss-probe.json','engine/moss_worker.py']:
            file = self.root/name
            file.parent.mkdir(exist_ok=True)
            file.write_bytes(b'fixture')
        raw = self.job/'raw.png'
        note = dict(version='moss-native-full-2',padded=[336,464],receipt={'layers':252},
                    weights=dict(model=sr.digest(file),worker=sr.digest(file)))
        with patch.object(sr,'trial',return_value=(raw,{})):
            sr.write(self.job/'native.json',note)
            self.assertEqual(sr.verify(self.job,row,'tag'),(raw,{}))
            (self.job/'native.json').write_text('{"version":"other"}',encoding='utf8')
            with self.assertRaisesRegex(ValueError,'Native recipe changed'):
                sr.verify(self.job,row,'tag')
            (self.job/'scans/002.png').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Changed input'):
                sr.verify(self.job,row,'tag')


if __name__ == '__main__':
    unittest.main()
