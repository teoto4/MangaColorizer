"""CPU-only synthetic tests for isolated, native-scale print studies."""
from importlib.util import find_spec
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
VISION = find_spec('cv2') is not None
if VISION:
    import moss_print_pairs as prints
    import moss_author_set as author
    import moss_author_scores as scores
    from mip.runtime import digest


def sheet(seed):
    # Coloured paper, two non-overlapping rows of ink lines and a blank margin.
    rgb = np.full((1344, 1120, 3), 255, np.uint8)
    rgb[:, :560] = (120+seed, 171, 210)
    rgb[seed::23, :560] = 15
    rgb[::3, 10:540:37] = 80
    return rgb


@unittest.skipUnless(VISION, 'Main interpreter')
class PrintTests(unittest.TestCase):
    def setUp(self):
        logs = ROOT/'Logs'
        logs.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=logs)
        self.addCleanup(tmp.cleanup)
        self.job = Path(tmp.name)

    def manifest(self, duplicate=False):
        rows = []
        split = {}
        for n, part in enumerate(prints.PARTS):
            folder = self.job/'pages'/f'volume{n}'
            folder.mkdir(parents=True)
            split[part] = []
            for i in range(2):
                path = folder/f'{i}.png'
                seed = 2*n+i
                rgb = sheet(0 if duplicate and seed == 5 else seed)
                Image.fromarray(rgb).save(path, compress_level=1+i)
                src = author.entry(path)
                split[part].append(src)
                rows.append(dict(source=src, size=[1120, 1344], split=part, group=f'work{n}',
                                 archive=dict(sha256=str(n)*64)))
        audit = dict(method=prints.overlap.VERSION, checked=12, matches=[],
                     code=author.entry(Path(prints.overlap.__file__)))
        return dict(pages=rows, split=split, overlap=audit)

    def test_native_targets_and_score_reader(self):
        manifest = self.manifest()
        author.write(self.job/'manifest.json', manifest)
        study = prints.prepare(self.job)
        self.assertEqual(study, author.read(self.job/'set.json'))
        self.assertEqual(study['split']['evaluation'], [])
        pairs = study['pairs']
        self.assertEqual([r['group'] for r in pairs], ['train']*4 + ['validation']*2 + ['test']*2)
        self.assertCountEqual([r['mode'] for r in pairs[:4]], prints.MODES)
        self.assertEqual([r['mode'] for r in pairs[4:]], ['gray']*4)
        for row in pairs:
            src = row['source']
            self.assertEqual(study['split'][row['group']][row['page']], src)
            x, y, w, h = row['crop']
            self.assertEqual((w, h), (560, 672))
            original = scores.pixels(author.checked(src, self.job), 'RGB')
            rgb = scores.pixels(author.checked(row['target'], self.job), 'RGB')
            gray = scores.pixels(author.checked(row['scan'], self.job), 'L')
            np.testing.assert_array_equal(rgb, original[y:y+h, x:x+w])
            np.testing.assert_array_equal(gray, author.grayscale(rgb, row['mode']))
        # Exercise the unchanged paired scoring interface with identical synthetic outputs.
        for name, proof in [('base', None), ('trial', dict(step=1))]:
            folder = self.job/'render'/name
            folder.mkdir(parents=True)
            setup = folder/'setup.json'
            author.write(setup, dict(group='test', data=digest(self.job/'set.json'), proof=proof, indices=[6, 7]))
            for i in [6, 7]:
                dest = folder/str(i)
                dest.mkdir()
                (dest/'raw.png').write_bytes(author.checked(pairs[i]['target'], self.job).read_bytes())
                author.write(dest/'accepted.json', dict(index=i, setup=digest(setup), scan=pairs[i]['scan']['sha256'],
                                                        raw=digest(dest/'raw.png'), elapsed=0, peak=0))
        rows = scores.score(self.job, Path('trial'), Path('base'))
        self.assertEqual([r['after']['ab_error'] for r in rows], [0., 0.])
        with self.assertRaisesRegex(ValueError, 'already exists'):
            prints.prepare(self.job)

    def test_native_disjoint_windows_and_blank_rejection(self):
        rgb = sheet(2)
        self.assertEqual(prints.windows(rgb, True), [[0, 0, 560, 672], [0, 672, 560, 672]])
        self.assertEqual(prints.windows(rgb, False)[0][0], 0)
        with self.assertRaisesRegex(ValueError, 'two disjoint'):
            prints.windows(rgb[:800, :560], True)
        with self.assertRaisesRegex(ValueError, 'Undersized'):
            prints.windows(rgb[:650], False)
        with self.assertRaisesRegex(ValueError, 'No detailed'):
            prints.windows(np.full_like(rgb, 180), True)
        # With the same luma, removing all chroma cannot change a held-out crop.
        mono = np.repeat(author.grayscale(rgb, 'gray')[:, :, None], 3, axis=2)
        self.assertEqual(prints.windows(rgb, False), prints.windows(mono, False))
        with self.assertRaisesRegex(ValueError, 'No detailed'):
            prints.windows(mono, True)

    def test_explicit_subset_and_ownership(self):
        data = self.manifest()
        extra = dict(data['pages'][0])
        extra['source'] = dict(file=extra['source']['file'].replace('/0.png', '/2.png'), sha256='9'*64)
        data['pages'].append(extra)
        data['split']['train'].append(extra['source'])
        data['overlap']['checked'] += 4
        selected = {part: [f'volume{i}/1.png', f'volume{i}/0.png'] for i, part in enumerate(prints.PARTS)}
        picked = prints.select(self.job, data, selected)
        self.assertEqual(picked['train'], data['pages'][:2])
        for bad in ['volume0/1.png', 'volume1/0.png', '../other.png']:
            with self.assertRaisesRegex(ValueError, 'Unknown'):
                prints.select(self.job, data, dict(selected, train=['volume0/1.png', bad]))
        data['pages'][-1]['group'] = data['pages'][2]['group']
        with self.assertRaisesRegex(ValueError, 'Cross-split work'):
            prints.select(self.job, data)
        data['pages'][-1]['group'] = 'another'
        data['pages'][-1]['archive'] = data['pages'][2]['archive']
        with self.assertRaisesRegex(ValueError, 'Cross-split archive'):
            prints.select(self.job, data)

    def test_reject_missing_or_positive_panel_audit(self):
        data = self.manifest()
        for change in [dict(matches=[dict(inliers=50)]), dict(checked=11), dict(code={})]:
            with self.assertRaisesRegex(ValueError, 'overlap audit'):
                prints.select(self.job, dict(data, overlap=dict(data['overlap'], **change)))

    def test_reject_changed_file_and_outside_input(self):
        data = self.manifest()
        author.write(self.job/'manifest.json', data)
        src = data['pages'][0]['source']
        (ROOT/src['file']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Unverified'):
            prints.prepare(self.job)
        src['file'] = 'Logs/not-a-study/page.png'
        with self.assertRaisesRegex(ValueError, 'Outside'):
            prints.select(self.job, data)
        self.assertFalse((self.job/'set.json').exists())

    def test_reject_reencoded_pixels_without_publishing(self):
        author.write(self.job/'manifest.json', self.manifest(duplicate=True))
        with self.assertRaisesRegex(ValueError, 'Duplicate RGB'):
            prints.prepare(self.job)
        self.assertFalse((self.job/'set.json').exists())
        self.assertFalse((self.job/'pairs').exists())


if __name__ == '__main__':
    unittest.main()
