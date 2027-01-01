"""Synthetic Manga Sync export tests. No real library, model, server or device."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image, PngImagePlugin

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sync_export as sync
import sync_shelf
import book_pairs as bp
import book_quality as quality
from mip.runtime import digest, fingerprint


def page(action='', *, cover=False, location='garden', timeline='now', overview=''):
    frame = dict(action=action, timeline=timeline, location=location, place_evidence='Мостик')
    return dict(cover=cover, context=dict(synopsis=action, overview=overview,
                                         analysis=dict(status='ok', frames=[frame])))


class Profile(unittest.TestCase):
    def test_story_arcs_and_neighbours(self):
        slow, fast, still = page('Разговор'), page('Стремительная погоня'), page('Тишина')
        gentle = sync.page_profile([slow, slow, slow])
        rising = sync.page_profile([slow, slow, fast])
        self.assertGreater(rising[1]['speed'], gentle[1]['speed'])
        self.assertGreater(rising[2]['speed'], rising[1]['speed'])
        steady = sync.page_profile([fast, fast, fast])
        separate = sync.page_profile([fast, page('Стремительная погоня', timeline='past'), still])
        self.assertLess(separate[1]['speed'], steady[1]['speed'])
        self.assertIn(separate[2]['speed'], (2,3))
        change = sync.page_profile([fast, page('Стремительная погоня', location='library')])
        self.assertIn('Смена', change[1]['note'])
        self.assertGreater(sync.page_profile([page('Бежит', overview='Погоня')])[0]['speed'],
                           sync.page_profile([page('Бежит')])[0]['speed'])
        coloured = page('Погоня', cover=True)
        sequence = sync.page_profile([coloured, page(), coloured, page('Послесловие')])
        self.assertEqual([r['speed'] for r in sequence], [0, 0, 5, 0])

    def test_manual_speed_and_neutral_notes(self):
        pages = [page('Погоня'), page('Пауза'), page('Погоня')]
        beats = sync.page_profile(pages, {1:0, '2':dict(speed=20, note='private'), 3:7})
        self.assertEqual([r['speed'] for r in beats], [0, 20, 7])
        self.assertNotIn('private', str(beats))
        for invalid in ({1:False}, {1:-1}, {1:21}, {0:0}, {4:1}, {1:0, '1':1},
                        {True:1}, {'01':0}, {1:3.0}, {1:{}}, {'2':{'speed':'3'}}, []):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                sync.page_profile(pages, invalid)


class Export(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = self.root = Path(temp.name).resolve()
        self.enterContext(patch.object(bp, 'ROOT', root))
        self.enterContext(patch.object(bp, 'detector', return_value=None))
        self.enterContext(patch.object(bp.layout, 'layout', return_value=([], [])))
        self.enterContext(patch.object(bp.ink_color, 'transfer',
            side_effect=lambda gray, donor, guard: (donor.copy(), np.zeros_like(guard), {})))
        self.enterContext(patch.object(quality.ai, 'ask', side_effect=AssertionError('online')))
        self.enterContext(patch.object(quality, 'recover_print', side_effect=self.correct))
        self.library = root/'Library'
        self.archives = root/'ZIP'
        self.src = root/'input/Scans/Test'
        self.src.mkdir(parents=True)
        (root/'Logs').mkdir()
        size = (260, 250)
        for i in [1, 10, 2]:
            Image.new('L', size, 150+i).save(self.src/f'test{i}.png')
        self.rows = bp.collection_inventory('Scans', 'Test')
        self.base = bp.edition_folder('Test', 'Проверка')
        for i, row in enumerate(self.rows):
            raw = root/f'Logs/{i}.png'
            meta = PngImagePlugin.PngInfo()
            if i == 2:
                meta.add_text('Comment', 'private-generation-prompt')
            Image.new('RGB', size, (50+i, 60+i, 70+i)).save(raw, pnginfo=meta)
            ctx = page(['Разговор', 'Погоня', 'Пауза'][i])['context']
            ctx['prompt'] = 'private-colour-prompt'
            bp.publish(row['scan'], dict(file=f'Logs/{i}.png', sha256=digest(raw)),
                       context=ctx, edition='Проверка')
        self.run_id = quality.review(self.base, [0, 1, 2])['run']
        self.dest = self.base/'Quality'/self.run_id

    @staticmethod
    def correct(item, gray, views, guard, locked):
        out = views['Original'].copy()
        out[0, 0] = 123
        mask = np.zeros_like(guard)
        mask[0, 0] = True
        return out, mask, dict(changed=1, regions=[])

    def export(self, **kwargs):
        args = dict(base=self.base, run=self.run_id, library_dir=self.library,
                    zip_dir=self.archives, title='Книга', rows=self.rows, ratings={2:8})
        return sync.export_book(**{**args, **kwargs})

    def send(self):
        with patch.object(sync_shelf,'library_path',return_value=self.library):
            return sync_shelf.send(self.base,self.rows)

    def test_desktop_partial_checks_accumulate_without_recolouring(self):
        (self.base/'Quality/latest.json').unlink()
        quality.review(self.base,[0])
        quality.review(self.base,[2])
        self.assertEqual(self.send()['adjusted'],2)
        self.assertFalse(self.archives.exists())
        self.assertTrue(self.send()['unchanged'])
        folder=self.library/(self.base.name+' · Original')
        self.assertEqual(digest(folder/'0001.png'), digest(self.dest/'Original/test1.png'))
        self.assertEqual(digest(folder/'0002.png'), digest(self.base/'Original/test2.png'))
        self.assertEqual(digest(folder/'0003.png'), digest(self.dest/'Original/test10.png'))
        path=folder/sync.PROFILE
        profile=json.loads(path.read_bytes())
        profile['pages'][folder.name+'/0002.png']['speed']=19
        path.write_bytes(bp.serialize(profile))
        quality.review(self.base,[1])
        result=self.send()
        self.assertFalse(result['unchanged'])
        self.assertEqual(result['preserved'],1)
        self.assertEqual(digest(folder/'0002.png'),digest(self.dest/'Original/test2.png'))
        self.assertEqual(json.loads(path.read_bytes()),profile)

    def test_desktop_conflicts_leave_user_files_and_other_edition_untouched(self):
        self.send()
        original=self.library/(self.base.name+' · Original')/'0001.png'
        other=self.library/(self.base.name+' · Remake')/'0001.png'
        before=digest(original)
        other.write_bytes(b'changed manually')
        with self.assertRaises(ValueError):
            self.send()
        self.assertEqual(other.read_bytes(),b'changed manually')
        self.assertEqual(digest(original),before)

    def test_desktop_prefers_saved_fix_and_undo_restores_checked_copy(self):
        item=bp.catalog(self.base)[0]
        view='Original'
        name=item['name']
        fix=self.base/'Fixed'/view/(name+'.png')
        fix.parent.mkdir(parents=True)
        history=self.base/'.history'/view/name
        history.mkdir(parents=True)
        Image.new('RGB',tuple(item['scan']['size']),'white').save(fix)
        key=digest(fix)
        with self.assertRaises(FileNotFoundError):
            self.send()
        (history/(key+'.png')).write_bytes(fix.read_bytes())
        (history/(key+'.json')).write_bytes(bp.serialize(dict(
            base=item[view],after=key,page=name,view=view)))
        self.send()
        output=self.library/(self.base.name+' · Original')/'0001.png'
        self.assertEqual(digest(output),key)
        fix.write_bytes((self.base/view/(name+'.png')).read_bytes())
        self.send()
        self.assertEqual(digest(output),digest(self.dest/view/(name+'.png')))

    def test_audited_pages_only_order_keys_metadata_and_replay(self):
        before = {p:digest(p) for p in self.root.rglob('*') if p.is_file()}
        result = self.export()
        self.assertFalse(result['reused'])
        self.assertEqual(result['pages'], 3)
        self.assertEqual(result['speeds'][1:], [8, 3])
        self.assertEqual(result['sanitized_images'], 1)
        self.assertEqual(result['preserved_profiles'], [])
        self.assertEqual(len(list(self.library.iterdir())), 2)
        self.assertEqual(len(list(self.archives.iterdir())), 1)
        self.assertEqual(result['sha256'], digest(Path(result['zip'])))
        self.assertEqual(result['bytes'], Path(result['zip']).stat().st_size)
        self.assertNotIn(b'private', Path(result['zip']).read_bytes())
        with ZipFile(result['zip']) as archive:
            self.assertIsNone(archive.testzip())
            keys = [f'{view}/{n:04}.png' for view in bp.VIEWS for n in range(1, 4)]
            self.assertEqual(archive.namelist(), keys)
            for view in bp.VIEWS:
                folder = Path(result['folders'][view])
                self.assertEqual(folder.name, 'Книга · '+view)
                self.assertEqual(len(list(folder.iterdir())), 4)
                profile = json.loads((folder/sync.PROFILE).read_bytes())
                self.assertEqual(profile['version'], 2)
                self.assertEqual(profile['book'], dict(title=folder.name, pageCount=3))
                self.assertNotIn('private', str(profile))
                self.assertEqual(list(profile['pages']), [f'{folder.name}/{n:04}.png' for n in range(1, 4)])
                self.assertEqual([x['depth'] for x in profile['pages'].values()][1:], [40,15])
                for n, stem in enumerate(('test1', 'test2', 'test10'), 1):
                    image = folder/f'{n:04}.png'
                    self.assertEqual(image.read_bytes(), archive.read(f'{view}/{image.name}'))
                    checked = self.dest/view/(stem+'.png')
                    if n < 3 or view == 'Original':
                        self.assertEqual(digest(image), digest(checked))
                    with Image.open(image) as actual, Image.open(checked) as expected:
                        self.assertEqual(actual.tobytes(), expected.tobytes())
                        self.assertNotIn('Comment', actual.info)
                    if view == 'Original':
                        self.assertNotEqual(digest(image), digest(self.base/view/(stem+'.png')))
        self.assertEqual({p:digest(p) for p in before}, before)
        times = {p:p.stat().st_mtime_ns for p in self.root.rglob('*') if p.is_file()}
        self.assertEqual(self.export(rows=None), dict(result, reused=True))
        self.assertEqual(times, {p:p.stat().st_mtime_ns for p in self.root.rglob('*') if p.is_file()})

    def test_preserve_edit_and_avoid_extra_book(self):
        first = self.export()
        profile = Path(first['folders']['Original'])/sync.PROFILE
        data = json.loads(profile.read_bytes())
        data['pages'][profile.parent.name+'/0002.png'] = dict(speed=11, note='личная запись')
        profile.write_bytes(bp.serialize(data))
        before = profile.read_bytes()
        result = self.export()
        self.assertTrue(result['reused'])
        self.assertEqual(result['preserved_profiles'], ['Original'])
        self.assertEqual(result['speeds_by_view']['Original'][1], 11)
        self.assertEqual(result['speeds_by_view']['Remake'][1], 8)
        self.assertEqual(profile.read_bytes(), before)
        self.assertEqual(len(list(self.library.iterdir())), 2)
        self.assertEqual(first['sha256'], result['sha256'])

    def test_plain_inventory_and_recovery_of_one_missing_edition(self):
        source = self.root/'input/Sample'
        source.mkdir()
        Image.new('RGB', (250, 260), (235, 137, 65)).save(source/'a.png')
        row, = bp.inventory(self.root/'input', 'Sample')
        bp.publish(row['scan'], None, cover=True)
        base = bp.folder('Sample')
        run = quality.review(base, [0])['run']
        args = dict(base=base, run=run, rows=None, title=None, ratings=None)
        first = self.export(**args)
        self.assertEqual(first['title'], 'Sample')
        self.assertEqual(first['speeds'], [0])
        original = Path(first['folders']['Original'])
        before = (original/sync.PROFILE).stat().st_mtime_ns
        remake = Path(first['folders']['Remake'])
        remake.rename(self.root/'hidden-copy')
        again = self.export(**args)
        self.assertEqual(again, first)
        self.assertEqual((original/sync.PROFILE).stat().st_mtime_ns, before)
        self.assertEqual(digest(remake/'0001.png'), digest(self.root/'hidden-copy/0001.png'))

    def test_refusal_recorded_during_staging(self):
        check = sync._check_zip
        def late(path, hashes):
            check(path, hashes)
            bp.note_refusal(self.base, self.rows, 2)
        with patch.object(sync, '_check_zip', side_effect=late), self.assertRaises(ValueError):
            self.export()
        self.assertFalse(list(self.library.iterdir()) or list(self.archives.iterdir()))

    def test_conflicts_keep_every_file(self):
        result = self.export()
        for f in (Path(result['folders']['Original'])/'0002.png',
                  Path(result['folders']['Remake'])/sync.PROFILE, Path(result['zip'])):
            previous = f.read_bytes()
            f.write_bytes(b'personal')
            with self.subTest(path=f), self.assertRaises(FileExistsError):
                self.export()
            self.assertEqual(f.read_bytes(), b'personal')
            f.write_bytes(previous)
        extra = Path(result['folders']['Remake'])/'subdir'
        extra.mkdir()
        (extra/'private.jpg').write_bytes(b'no')
        with self.assertRaises(FileExistsError):
            self.export()
        self.assertEqual((extra/'private.jpg').read_bytes(), b'no')
        self.assertEqual(len(list(self.library.iterdir())), 2)
        self.assertEqual(len(list(self.archives.iterdir())), 1)

    def test_foreign_zip_prevents_publication(self):
        self.archives.mkdir()
        (self.archives/'Книга.zip').write_bytes(b'personal')
        with self.assertRaises(FileExistsError):
            self.export()
        self.assertEqual((self.archives/'Книга.zip').read_bytes(), b'personal')
        self.assertFalse(list(self.library.glob('*')))

    def test_partial_run_missing_pairs_and_attention(self):
        partial = quality.review(self.base, [0, 2])['run']
        with self.assertRaises(ValueError):
            self.export(run=partial)
        with self.assertRaises(ValueError):
            self.export(rows=self.rows[:2])
        bp.note_refusal(self.base, self.rows, 1)
        with self.assertRaises(ValueError):
            self.export()
        (self.base/'Attention.json').unlink()
        (self.base/'.pages/test2.json').unlink()
        with self.assertRaises(ValueError):
            self.export()
        self.assertFalse(self.library.exists() or self.archives.exists())

    def test_corruption_stops_export_before_publish(self):
        for f in (self.base/'Remake/test1.png', self.base/'.pages/test1.png',
                  self.dest/'Original/test2.png', self.dest/'Masks/Remake/test2.png',
                  self.dest/'Cases/test10.json', self.dest/'run.json'):
            previous = f.read_bytes()
            f.write_bytes(b'{}')
            with self.subTest(path=f), self.assertRaises(ValueError):
                self.export()
            f.write_bytes(previous)
        Image.new('L', (260, 250), 180).save(self.src/'test1.png')
        with self.assertRaises(ValueError):
            self.export(rows=None)
        self.assertFalse(self.library.exists() or self.archives.exists())

    def test_refused_blocks_and_uncertain_is_reported(self):
        case = self.dest/'Cases/test2.json'
        row = json.loads(case.read_bytes())['value']
        for status in ('refused', 'uncertain'):
            row['vision']['status'] = status
            case.write_bytes(bp.serialize(dict(value=row, sha256=fingerprint(row))))
            if status == 'refused':
                with self.assertRaises(ValueError):
                    self.export()
                self.assertFalse(self.library.exists() or self.archives.exists())
            else:
                self.assertEqual(self.export()['review_pages'], [2])

    def test_no_path_traversal_or_private_destination(self):
        for args in (dict(title='../Other'), dict(title='CON'), dict(title='.hidden'),
                     dict(run='../Other'), dict(library_dir=self.src), dict(zip_dir=self.library),
                     dict(zip_dir=self.dest/'out')):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.export(**args)
        self.assertFalse(self.library.exists() or self.archives.exists())


if __name__ == '__main__':
    unittest.main()
