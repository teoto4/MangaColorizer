"""CPU-only synthetic scans. Use the actual worker command, verifier and pair writer."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import book_pairs as bp
import large_native as large
import story_release as release
from mip.cloth_book import inventory
from mip.moss_native import full_geometry
from mip.runtime import digest, fingerprint


def tint(gray):
    return np.stack((gray, gray // 2, 255-gray), axis=-1)


class LargeNative(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.job = self.root/'Logs'/'job'
        self.job.mkdir(parents=True)
        self.src = self.root/'input'/'Sample'/'01.png'
        self.src.parent.mkdir(parents=True)
        self.ctx = dict(prompt='comic. Preserve ink and text. Copper and teal. '.ljust(1024, 'x'))
        self.calls = []
        self.paint = lambda i, gray: tint(gray)
        for path in release.code():
            release.exclusive(self.root/path, path.encode())
        self.enterContext(patch.object(bp, 'ROOT', self.root))
        self.enterContext(patch.object(release, 'ROOT', self.root))
        self.enterContext(patch.object(release.subprocess, 'run', side_effect=self.fake_moss))

    def page(self, w=344, h=2355):
        y, x = np.ogrid[:h, :w]
        self.gray = (30 + (x//7 + 7*(y//8)) % 175).astype('uint8')
        self.gray[h//2+72:h//2+94] = 255
        Image.fromarray(self.gray).save(self.src)
        self.row, = inventory(self.root/'input', 'Sample')
        self.assertEqual(self.row['mode'], 'oversize')

    def fake_moss(self, command, *, check, cwd, stdout, stderr, env):
        """Only replace subprocess.run. Supply a complete synthetic scene receipt."""
        self.assertEqual(cwd, self.root)
        self.assertTrue(check and env['HF_HUB_OFFLINE'] == '1')
        path = self.root/'Logs'/command[command.index('--scan')+1]
        prompt = command[command.index('--prompt')+1]
        index = int(path.stem)
        self.calls.append((index, prompt))
        with Image.open(path) as im:
            self.assertEqual(im.mode, 'L')
            size = list(im.size)
            rgb = self.paint(index, np.asarray(im))
        recipe = dict(source=digest(path), prompt=prompt, fan=0, hint=None,
                      script=digest(self.root/'tools/moss_scene_probe.py'))
        key = fingerprint(recipe)
        base = self.root/'Logs/scene-moss'/key
        release.exclusive(base/'raw.png', bp._png(rgb))
        rec = dict(cfg=3, seed=7, sampler='er_sde', steps=30, layers=252, text=dict(key=key))
        weights = dict(model=digest(self.root/'Config/moss-probe.json'),
                       worker=digest(self.root/'engine/moss_worker.py'), vae='synthetic')
        sha = digest(base/'raw.png')
        release.write(base/'native.json', dict(version='moss-native-full-2', source=recipe['source'],
                      size=size, padded=list(full_geometry(*size)), weights=weights, receipt=rec, sha256=sha))
        release.write(base/'trial.json', dict(recipe=recipe, native=digest(base/'native.json'),
                      sha256=sha, elapsed=0, peak=0))
        stdout.write(('SCENE_PROBE '+key+'\n').encode())

    def render(self):
        return large.render(self.job, self.row, self.ctx)

    def test_native_size_exact_coordinates_common_instruction_and_gutter(self):
        import ai_color
        self.page(1700, 2500)
        self.assertTrue(ai_color.supported(self.row))
        result = ai_color.render_planned(self.job,self.row,self.ctx)
        self.assertEqual(self.calls, [(1, self.ctx['prompt']), (2, self.ctx['prompt'])])
        receipt = self.ctx['render']
        self.assertEqual(receipt['version'], large.VERSION)
        self.assertFalse(receipt['review'])
        self.assertTrue(result['file'].startswith('Logs/'))
        self.assertEqual(result['sha256'], receipt['raw'])
        self.assertTrue(np.array_equal(bp.pixels(bp.read_ref(result), 'RGB'), tint(self.gray)))
        report = release.read(self.root/receipt['proof']['file'])
        self.assertEqual(report['raw'], result)
        self.assertEqual(fingerprint(report['plan']), receipt['recipe'])
        self.assertEqual(report['seams'][0]['mae'], 0)
        first, second = report['tiles']
        cut = (first['box'][3]+second['box'][1]) // 2
        self.assertTrue(1322 <= cut < 1344)
        self.assertEqual(first['box'][3]-second['box'][1], 128)
        self.assertEqual(digest(self.src), self.row['scan']['sha256'])

    def test_partial_resume_then_audit_and_publish(self):
        self.page()

        def interrupt(i, gray):
            if i == 2:
                raise InterruptedError
            return tint(gray)

        self.paint = interrupt
        with self.assertRaises(InterruptedError):
            self.render()
        self.assertNotIn('render', self.ctx)
        self.assertFalse(list(self.job.rglob('proof.json')))
        self.paint = lambda i, gray: tint(gray)
        raw = self.render()
        self.assertEqual([i for i, _ in self.calls], [1, 2, 2])
        self.assertEqual(self.render(), raw)
        self.assertEqual(large.verify(self.job, self.row, self.ctx), raw)
        self.assertEqual(len(self.calls), 3)
        with patch.object(bp, 'detector', return_value=None), \
                patch.object(bp.layout, 'layout', return_value=[[], [(8, 10, 52, 34)]]):
            item = bp.publish(self.row['scan'], raw, context=self.ctx)
        self.assertEqual(item['raw_size'], self.row['scan']['size'])
        self.assertEqual(item['Remake'], raw['sha256'])
        self.assertEqual(item['context'], self.ctx)
        with Image.open(bp.folder('Sample')/'Original/01.png') as im:
            self.assertEqual(im.size, tuple(item['raw_size']))
            self.assertTrue(np.all(np.asarray(im)[12:30, 12:45] == self.gray[12:30, 12:45, None]))

    def test_resume_from_completed_worker_log(self):
        self.page()
        with patch.object(release, 'verify', side_effect=InterruptedError), self.assertRaises(InterruptedError):
            self.render()
        self.render()
        self.assertEqual([i for i, _ in self.calls], [1, 2])

    def test_bad_prepared_fragment_fails_actual_native_verifier(self):
        self.page()
        self.paint = lambda i, gray: tint(gray[:-1])
        with self.assertRaisesRegex(ValueError, 'resolution'):
            self.render()
        self.assertNotIn('render', self.ctx)
        self.assertFalse(list(self.job.rglob('proof.json')))

    def test_change_during_inference_blocks_assembly(self):
        self.page()

        def change(i, gray):
            if i == 2:
                self.src.write_bytes(b'changed')
            return tint(gray)

        self.paint = change
        with self.assertRaisesRegex(ValueError, 'Во время сборки'):
            self.render()
        self.assertNotIn('render', self.ctx)
        self.assertFalse(list(self.job.rglob('raw.png')))

    def test_overlap_review_and_feathering(self):
        self.page(2355, 344)
        self.paint = lambda i, gray: np.full((*gray.shape, 3), 20 if i == 1 else 220, 'u1')
        line = bp.pixels(bp.read_ref(self.render()), 'RGB')[0, :, 0].astype(int)
        self.assertTrue(self.ctx['render']['review'])
        self.assertEqual((line[0], line[-1]), (20, 220))
        self.assertTrue(np.all((np.diff(line) >= 0) & (np.diff(line) <= 3)))
        proof = release.read(self.root/self.ctx['render']['proof']['file'])
        self.assertEqual(proof['seams'][0]['mae'], 200)
        self.assertEqual(proof['seams'][0]['high'], 1)

    def test_tampering_is_never_repaired_by_verify_or_rerender(self):
        self.page()
        raw = self.render()
        work = (self.root/raw['file']).parent
        base = self.root/'Logs/scene-moss'/release.read(work/'001.json')['tag']
        for file in (self.src, work/'raw.png', work/'proof.json', work/'scans/001.png',
                     work/'001.json', base/'raw.png', base/'native.json', base/'trial.json'):
            original = file.read_bytes()
            with self.subTest(file=file):
                file.write_bytes(original+b' ')
                for fn in (large.verify, large.render):
                    with self.assertRaises(ValueError):
                        fn(self.job, self.row, self.ctx)
                self.assertEqual(file.read_bytes(), original+b' ')
                file.write_bytes(original)
        self.ctx['render']['review'] = True
        with self.assertRaises(ValueError):
            large.verify(self.job, self.row, self.ctx)
        self.assertEqual(len(self.calls), 2)

    def test_read_only_audit_and_changed_plan(self):
        self.page()
        with self.assertRaises(ValueError):
            large.verify(self.job, self.row, self.ctx)
        self.assertFalse(list(self.job.iterdir()))
        raw = self.render()
        self.ctx['prompt'] = 'comic. Copper trim, amber jacket and olive walls.'
        with self.assertRaises(ValueError):
            large.verify(self.job, self.row, self.ctx)
        other = self.render()
        self.assertNotEqual(other['file'], raw['file'])
        self.assertEqual(len(self.calls), 4)
        bp.read_ref(raw)

    def test_refuse_unsafe_inputs_before_worker(self):
        self.page()
        for text in ('', ' ', None, 'x'*1025, '<|', '|>', 'x\0y'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                large.render(self.job, self.row, {'prompt': text})
        with self.assertRaises(ValueError):
            large.render(self.root/'Result', self.row, self.ctx)
        for mode, color in [('RGB', 'red'), ('RGBA', (88, 88, 88, 90))]:
            Image.new(mode, tuple(self.row['scan']['size']), color).save(self.src)
            self.row['scan']['sha256'] = digest(self.src)
            with self.assertRaises(ValueError):
                self.render()
        self.assertEqual(self.calls, [])
        self.assertFalse(list(self.job.iterdir()))

    def test_limits_four_way_corner_and_narrower_overlap(self):
        for size in ([1360, 1920], [8192, 8192], [320, 8193], [319, 2500]):
            self.assertFalse(large.supported(size))
        for w, h in ((1824, 2784), (2501, 2503), (320, 8192), (8192, 320)):
            self.assertTrue(large.supported([w, h]))
            gray = np.full((h, w), 190, 'u1')
            rects, overlap = large.partition(gray)
            if w == 1824:
                self.assertEqual(overlap, 64)
            for x, y, r, b in rects:
                full_geometry(r-x, b-y)
            if w == 2501:
                self.assertEqual(len(rects), 4)
                rgb = tint(gray)
                crops = [rgb[y:b, x:r] for x, y, r, b in rects]
                result, seams = large._assemble([w, h], rects, crops, overlap)
                self.assertTrue(np.array_equal(result, rgb))
                self.assertEqual(len(seams), 4)
                with self.assertRaises(ValueError):
                    large._assemble([w, h], rects[:-1], crops[:-1], overlap)


if __name__ == '__main__':
    unittest.main()
