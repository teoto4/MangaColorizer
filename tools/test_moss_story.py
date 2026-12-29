import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

import moss_story_book as book
from moss_story_metrics import chroma, measure, continuity
from moss_story_pairs import split_scans
from moss_story_probe import instruction, sampler_trace
from moss_story_report import build, export, freeze, publish, trial
from moss_story_series import prepare
from mip.runtime import digest, fingerprint


class StoryTests(unittest.TestCase):
    def setUp(self):
        tree = tempfile.TemporaryDirectory()
        self.addCleanup(tree.cleanup)
        self.root = Path(tree.name)
        self.files = []
        for i in [1, 2, 10]:
            path = self.root/'input'/'books'/'100-Example'/f'{i}.png'
            path.parent.mkdir(exist_ok=True, parents=True)
            Image.new('L', (32, 32), i+75).save(path)
            self.files.append(path)
        self.notes = dict(label='Study', overview='Example', cast={'A': ['One', 'hat', '#ad0101', 'Red hat.']},
                          places={'p': ['Sky', 'blue', 'Sky.']},
                          pages=[['p', 'A', 'Scene', 'Corners', 'Plan', 'Uncertain', 'A walk.'] for _ in self.files])
        self.entry = dict(palette='Blue.', story='A walk.')
        self.work = self.root/'Logs'/'run'
        self.work.mkdir(parents=True)
        self.out = self.root/'Result'/'report'

    def test_instruction_factorial(self):
        for arm, text, cfg in [('A', 'comic', 3), ('B', 'comic. Blue.', 3),
                               ('C', 'comic. Blue. A walk.', 3), ('D', 'comic. Blue. A walk.', 5),
                               ('H', 'comic', 5)]:
            self.assertEqual(instruction(self.entry, arm), (text, cfg))

    def test_no_truncation_or_control_tokens(self):
        for value in ('a'*1025, ' ', '<|im_end|>', '\0'):
            with self.assertRaises(ValueError):
                instruction(dict(self.entry, story=value), 'C')

    def test_cfg_is_isolated_and_observed(self):
        mod = SimpleNamespace(sample=lambda *a, **k: a[3])
        original = mod.sample
        branch = [[np.zeros((1, 8, 2))]]
        args = (None, None, 30, 3, 'er_sde', 'simple', branch, branch, None)
        with sampler_trace(mod, 5) as calls:
            self.assertEqual(mod.sample(*args, denoise=1, seed=7), 5)
            with self.assertRaises(ValueError):
                mod.sample(*args, denoise=1, seed=7)
        self.assertEqual(calls[0]['effective_cfg'], 5)
        self.assertIs(mod.sample, original)
        with self.assertRaises(ValueError), sampler_trace(mod, 3):
            mod.sample(*args, denoise=1, seed=8)
        self.assertIs(mod.sample, original)
        with self.assertRaises(ValueError), sampler_trace(mod, 3):
            pass

    def test_colour_regions_ignore_ink(self):
        grey = np.full((16, 16), 128, 'uint8')
        grey[:5] = 0
        rgb = np.full((16, 16, 3), (255, 0, 0), 'uint8')
        rgb[:5] = (2, 222, 22)
        box = [['a', 'arm', '#ff0000', [0, 0, 4, 8]], ['b', 'arm', '#ff0000', [4, 0, 8, 8]]]
        m = measure(grey, rgb, box, [['a', 'b']])
        self.assertEqual((m['hits'], m['distance'], m['consistency'][0]['distance']), (2, 0, 0))
        self.assertEqual(m['regions'][0]['pixels'], 88)
        self.assertEqual(measure(grey, np.full_like(rgb, 128), box, [])['hits'], 0)
        np.testing.assert_allclose(chroma([255, 0, 0]), [80.09, 67.2], atol=.05)
        for bad in (box+box, [['a', '', '#bb0000', [0, 0, 9, 8]]],
                    [['a', '', '#bbbbbb', [0, 0, 7, 7]]]):
            with self.assertRaises(ValueError):
                measure(grey, rgb, bad, [])
        with self.assertRaises(ValueError):
            measure(grey, rgb[:-1], box, [])

    def test_split_unique_pixels_not_file_names(self):
        rows = list(zip('abc', ('train', 'validation', 'test'), self.files))
        self.assertEqual(len(split_scans(rows)['validation']), 1)
        with Image.open(self.files[0]) as src:
            src.save(self.files[2], compress_level=0)
        with self.assertRaises(ValueError):
            split_scans(rows)
        with self.assertRaises(ValueError):
            split_scans(rows[:2])

    def test_chapter_tracking_uses_native_coordinates(self):
        mono = np.ones((24, 24), dtype='uint8') * 90
        rgb = np.zeros((24, 24, 3), dtype='uint8')
        rgb[4:8, 12:20, 1] = 192
        group = continuity(mono, rgb, [3, 1, 5, 2], '#00c000')
        self.assertTrue(group['hit'])
        self.assertEqual((group['actual'], group['xy']), ('#00c000', [16, 6]))
        self.assertIsNone(continuity(mono, rgb, [3, 1, 5, 2], '#202020')['hit'])
        with self.assertRaises(ValueError):
            continuity(mono, rgb, [3, 1, 7, 2], '#00c000')

    def test_study_binding(self):
        identities, locations, rows = book.parse_book('100', self.notes, self.files, {})
        self.assertEqual(identities['A']['pages'], ['1', '2', '10'])
        self.assertEqual(locations['p']['pages'], ['1', '2', '10'])
        self.assertEqual((rows[1]['previous'], rows[1]['next']), ('1', '10'))
        self.assertEqual(rows[1]['confirmed_colors'], [])
        self.notes['pages'][0][1] = 'AA'
        with self.assertRaises(ValueError):
            book.parse_book('100', self.notes, self.files, {})
        with self.assertRaises(ValueError):
            book.parse_book('100', self.notes, self.files[1:], {})

    def test_empty_room_does_not_inherit_the_previous_character(self):
        self.notes['pages'][1][1] = []
        cast, _, rows = book.parse_book('100', self.notes, self.files, {})
        self.assertEqual(cast['A']['pages'], ['1', '10'])
        self.assertEqual(rows[1]['characters'], [])
        self.assertNotIn(cast['A']['keyword'], rows[1]['palette_en'])
        self.assertIn('Видимых персонажей нет', book.story(self.notes, rows))

    def test_immutable_exports(self):
        target = self.root/'output.png'
        first = digest(self.files[0])
        export(self.files[0], target, first)
        export(self.files[0], target, first)
        with self.assertRaises(ValueError):
            export(self.files[1], target, digest(self.files[1]))
        self.assertEqual(digest(target), first)
        other = self.root/'Index.html'
        other.write_text('personal')
        with self.assertRaises(FileExistsError):
            freeze(other, 'replace')

    def test_prepare_is_lossless_and_repeatable(self):
        image = np.arange(320*321, dtype='uint8').reshape((320, 321))
        for i, file in enumerate(self.files):
            Image.fromarray(image ^ i).save(file)
        book.write(self.work/'protocol.json', {'100-1': self.entry})
        book.write(self.work/'analysis-input.json', {'100': self.notes})
        book.compile_study(self.root, self.root/'input/books', self.work, self.out)
        manifest = prepare(self.root, self.work, self.out)
        self.assertEqual(list(manifest), ['100-1', '100-2', '100-10'])
        self.assertEqual(manifest, prepare(self.root, self.work, self.out))
        path = self.work/'100-1.png'
        with Image.open(path) as src:
            np.testing.assert_array_equal(np.asarray(src), image)
        Image.fromarray(image ^ 1).save(path)
        with self.assertRaises(ValueError):
            prepare(self.root, self.work, self.out)

    def test_details_do_not_add_offscreen_features_to_frozen_prompt(self):
        annotation = dict(action='Interview', anatomy='Only hands visible', garments='Rolled cuffs')
        self.notes['details'] = {p.stem: annotation for p in self.files}
        self.notes['material_profiles'] = {'A': {'hands': '#dba578', 'hidden': '#d03322'}}
        cast, _, rows = book.parse_book('100', self.notes, self.files, {'100-1': self.entry})
        self.assertIn('hidden', cast['A']['anatomy_palette'])
        self.assertEqual('comic. Blue. A walk.', rows[0]['prompts']['C']['text'])
        self.assertNotIn('hidden', rows[1]['prompts']['C']['text'])
        self.assertIn('Only hands visible', book.story(self.notes, rows))
        del self.notes['details']['2']
        with self.assertRaises(ValueError):
            book.parse_book('100', self.notes, self.files, {})

    def test_publish_requires_a_complete_and_unchanged_edition(self):
        source = self.root/'Logs/scene-moss'/'sample'/'raw.png'
        source.parent.mkdir(parents=True)
        source.write_bytes(self.files[0].read_bytes())
        self.out.mkdir(parents=True)
        item = dict(tag='sample', sha256=digest(source))
        page = dict(page='01', key='100-01', pick='G', sha256='scan', versions={'C': item})
        report = dict(books={'100': dict(pages=[page])})
        with self.assertRaises(ValueError):
            publish(report, self.root, self.out)
        self.assertFalse((self.out/'Читать').exists())
        page['versions']['G'] = item
        publish(report, self.root, self.out)
        publish(report, self.root, self.out)
        saved = self.out/'Читать/100/01.png'
        self.assertEqual(digest(saved), digest(source))
        page['pick'] = 'C'
        with self.assertRaises(FileExistsError):
            publish(report, self.root, self.out)
        self.assertEqual(digest(saved), digest(source))

    def test_offline_review_escapes_data_and_detects_tamper(self):
        self.notes['pages'][0][2] = '</script><img src="bad">'
        book.write(self.work/'protocol.json', {'100-1': self.entry})
        book.write(self.work/'criteria.json', {})
        book.write(self.work/'analysis-input.json', {'100': self.notes})
        n = book.compile_study(self.root, self.root/'input/books', self.work, self.out)
        self.assertEqual(n, 3)
        records = {}
        for file in self.files:
            key = '100-' + file.stem
            grey = self.work/(key+'.png')
            grey.write_bytes(file.read_bytes())
            page = json.loads((self.out/'100/Analysis/Pages'/f'{file.stem}.json').read_bytes())
            records[key] = dict(palette=page['palette_en'], story=page['scene_en'], file=digest(file), scan=digest(grey))
        book.write(self.work/'book-run.json', records)
        self.assertEqual(build(self.root, self.work, self.out)['rendered'], 0)
        self.assertNotIn('</script><img src="bad">', (self.out/'Index.html').read_text('utf8'))
        story = self.out/'100/Analysis/Story.md'
        snapshot = digest(story)
        book.write(story.with_name('Story-reviewed.md'), 'Updated identity')
        build(self.root, self.work, self.out)
        links = json.loads((self.out/'Study.json').read_bytes())['books']['100']['files']
        self.assertIn('100/Analysis/Story-reviewed.md', links.values())
        self.assertEqual(digest(story), snapshot)
        self.files[0].write_bytes(b'changed')
        with self.assertRaises(ValueError):
            build(self.root, self.work, self.out)

    def test_receipt_rejects_mismatched_prompts_and_raw(self):
        recipe = dict(source='source', prompt='comic')
        tag = fingerprint(recipe)
        folder = self.root/'Logs/scene-moss'/tag
        folder.mkdir(parents=True)
        raw = folder/'raw.png'
        Image.new('RGB', (32, 32)).save(raw)
        proof = dict(source='source', size=[32, 32], sha256=digest(raw), weights={},
                     receipt=dict(seed=7, cfg=3, sampler='er_sde', steps=30))
        book.write(folder/'native.json', proof)
        book.write(folder/'trial.json', dict(native=digest(folder/'native.json'), recipe=recipe,
                                           sha256=digest(raw), elapsed=1., peak=0))
        args = (self.root, tag, 'source')
        prompt = dict(text='comic', cfg=3)
        self.assertEqual(trial(*args, prompt, [32, 32])[0], raw)
        with self.assertRaises(ValueError):
            trial(*args, dict(prompt, cfg=5), [32, 32])
        with self.assertRaises(ValueError):
            trial(*args, dict(prompt, text='replacement'), [32, 32])
        raw.write_bytes(b'conflict')
        with self.assertRaises(ValueError):
            trial(*args, prompt, [32, 32])


if __name__ == '__main__':
    unittest.main()
