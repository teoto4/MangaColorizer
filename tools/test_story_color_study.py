from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import story_color_study as study
import story_fan_probe as fan
import story_ink as ink
import story_ink_check as review
from mip import ink_color
from mip.runtime import digest, fingerprint
from test_story_ink import pair


def shaded():
    s = np.tile(np.linspace(245, 220, 180).astype('uint8')[:, None], (1, 200))
    d = np.full((180, 200, 3), 255, 'uint8')
    d[100:] = [143, 87, 67]
    return s, d, np.zeros_like(s, dtype=bool)


class Transfer(unittest.TestCase):
    def test_native_odd_immutable_and_preserves_a_missing_line(self):
        s, r, mask = pair()
        mask[35:48, 62:91] = True
        for array in (s, r, mask):
            array.setflags(write=False)
        out, ext, fit = ink_color.transfer(s, r, mask)
        self.assertEqual(out.shape, r.shape)
        self.assertEqual(out.dtype, r.dtype)
        self.assertGreater(fit['before'], .25)
        self.assertFalse(ext.any())
        self.assertTrue(np.all(out[mask] == s[mask, None]))
        self.assertLess(out[78:102, 72:74].mean(), out[78:102, 76:82].mean()-60)
        np.testing.assert_array_equal(out, ink_color.transfer(s, r, mask)[0])

    def test_reject_other_page_or_grid(self):
        s, r, mask = pair()
        for bad in ((s[1:], r, mask), (s, r[:, 2:], mask), (s, r, mask[:, :-1]),
                    (s, r, mask.astype('uint8')), (s, r[:, :, :2], mask),
                    (s, r.astype('f'), mask), (s, np.zeros_like(r), mask)):
            with self.assertRaises(ValueError):
                ink_color.transfer(*bad)

    def test_exact_luma_control_and_saturated_hue(self):
        s, r, mask = pair(3)
        p, ext, _ = ink_color.transfer(s, r, mask, light=False)
        self.assertLessEqual(cv2.absdiff(cv2.cvtColor(p, cv2.COLOR_RGB2GRAY), s).max(), 1)
        self.assertFalse(ext.any())
        self.assertGreater(p[83, 55, 0], p[83, 55, 2])

    def test_gradient_fill_stops_at_ink(self):
        s, d, block = shaded()
        s[:, 148:155] = 0
        d[:, 153:] = 254
        block[13:49, 40:93] = True
        out, m = ink_color._continue_color(s, d, block)
        self.assertTrue(m[42, 105])
        self.assertGreater(np.ptp(out[42, 105]), 30)
        self.assertFalse(m[block].any())
        self.assertFalse(m[:, 155:].any())

    def test_no_extension_for_mixed_colors_or_empty_paper(self):
        s, d, block = shaded()
        d[100:, 100:] = [67, 87, 143]
        for scan, donor in [(s, d), (s, np.full_like(d, 251)), (np.full_like(s, 241), d)]:
            out, mask = ink_color._continue_color(scan, donor, block)
            self.assertFalse(mask.any())
            np.testing.assert_array_equal(donor, out)


def native():
    return dict(version='v1', size=[225, 199], source='scan', padded=[240, 208],
                padding='edge', model='frozen', cache=dict(hot=4), weights={}, code='frozen',
                receipt=dict(seed=7, steps=30, cfg=3, sampler='er_sde', manifest='model', layers=252,
                             text=dict(key='scene', sha256='text'), memory=dict(loader='worker')))


class Proof(unittest.TestCase):
    def test_reject_wrong_sampling_conditioning_adapter_or_geometry(self):
        prev = native()
        trial = deepcopy(prev)
        trial['receipt']['memory'].update(author_layers=68, author_scale=1.3)
        trial['receipt']['text']['key'] = 'trial'
        fan.compare(prev, trial, 'trial', 1.3, 68)
        for path, key, value in [((), 'padded', [224, 192]), ((), 'source', 'another'),
                                 (('receipt',), 'seed', 8), (('receipt', 'text'), 'sha256', 'other'),
                                 (('receipt', 'memory'), 'author_layers', 64),
                                 (('receipt', 'memory'), 'author_scale', 1.0)]:
            changed = deepcopy(trial)
            dest = changed
            for part in path:
                dest = dest[part]
            dest[key] = value
            with self.assertRaises(ValueError):
                fan.compare(prev, changed, 'trial', 1.3, 68)

    def test_invalid_coefficient_before_loading_gpu(self):
        for v in (0, 1.51, float('nan'), -1):
            with self.assertRaises(ValueError):
                fan.experiment(None, 1, None, None, v, None)

    def test_study_checks_provenance_and_refuses_published_edits(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            job, guards, earlier, root, tests = (home / k for k in ('job', 'qa', 'earlier', 'new', 'probes'))
            s, r, _ = pair(1)
            file, raw = job/'scans/001.png', job/'Raw/001.png'
            for path, pixels in ((file, s), (raw, r)):
                path.parent.mkdir(parents=True)
                Image.fromarray(pixels).save(path)
            row = dict(index=1, action='color', size=[225, 199])
            source = dict(row, sha256='0'*64, scan=digest(file), prompt='private')
            recipe = dict(prompt='private', source=source['scan'], hint=None, fan=0, adapter=None)
            tag = fingerprint(recipe)
            proof = dict(row, file='001.png', source=source['sha256'], sha256=digest(raw), details=dict(tag=tag))
            write = ink.release.write
            write(job/'plan.json', dict(version='reading-release/1', pages=[source]))
            write(job/'proof/001.json', proof)
            write(job/'edition.json', dict(plan=digest(job/'plan.json'), pages=[proof]))
            guard = guards/'001.json'
            write(guard, dict(source=proof['source'], raw=proof['sha256'], n=1, lines=[], bars=[]))
            prev = earlier/'001'
            ink.experiment(job, 1, guard, prev)
            review.check(job, prev, prev/'checked')
            spec = dict(number=1, title='sheet', note='</script><script>unexpected()',
                        focus=0, areas=[['line', [35, 40, 100, 133]]])
            entry = study.prepare(job, guards, earlier, root, spec)
            self.assertEqual(entry['raw'], digest(raw))
            self.assertEqual(entry['ink'], digest(prev/'checked/page.png'))
            folder = home/'Logs/scene-moss'/tag
            prior = native()
            prior.update(source=digest(file), sha256=digest(raw))
            prior['receipt']['text']['key'] = tag
            write(folder/'native.json', prior)
            write(folder/'trial.json', dict(native=digest(folder/'native.json'), recipe=recipe, sha256=digest(raw)))
            current = deepcopy(prior)
            args = dict(version='story-fan/1', scene=tag, reference=digest(raw), number=1, strength=1.3,
                        proof=dict(step=85, sha256='test'))
            current['receipt']['text']['key'] = fingerprint(args)
            current['receipt']['memory'].update(author_scale=1.3, author_layers=68)
            write(tests/'001/native.json', current)
            ink.release.exclusive(tests/'001/raw.png', raw.read_bytes())
            write(tests/'001/probe.json', dict(native=digest(tests/'001/native.json'),
                                               params=args, image=digest(raw)))
            with patch.object(fan, 'ROOT', home):
                table = study.finish(job, guards, tests, root, [spec])
                self.assertEqual(table[0]['adapterStudy']['gain'], '1,3')
                html = (root/'Index.html').read_text('utf8')
                self.assertNotIn('</script><script>unexpected()', html)
                self.assertNotIn('private', html)
                (root/'001/color.png').write_bytes(b'changed')
                with self.assertRaises(ValueError):
                    study.finish(job, guards, tests, root, [spec])
                with self.assertRaises(FileExistsError):
                    study.prepare(job, guards, earlier, root, spec)
                self.assertEqual(digest(raw), proof['sha256'])
