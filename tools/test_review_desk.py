"""Small offline fixtures for the review compiler, independent of the private selection."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_desk as rv


class ReviewDesk(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        src = self.root / 'input'
        src.mkdir()
        (self.root / 'Logs').mkdir()
        for name in ['автор #1.png', 'b.png']:
            Image.new('RGB', (12, 14), (26, 19, 17)).save(src / name)
        self.raw = 'Первая строка\r\n</script><script>отрывок</script>\n'
        (self.root / 'Logs' / 'a.txt').write_bytes(self.raw.encode('utf8'))
        a = dict(name='A', path='input/автор #1.png')
        b = dict(name='B', path='input/b.png')
        common = dict(area='art', title='Лист', tag='Глава', ask='Вариант?',
                      note='Проверить', options=['A', 'B'])
        self.first = dict(common, id='cup', media=[a, b], private=False,
                          aligned=True, pair=[1, 0])
        self.transcript = dict(common, id='text', media=[a], private=True,
                               texts=[dict(name='Ответ', path='Logs/a.txt')])
        self.selection = dict(edition='test', date='01.01', route=['text', 'cup'],
                              areas=[dict(id='art', title='Раздел', lead='Листы', status='Тест')],
                              cards=[self.first, self.transcript], library=[],
                              hero=dict(a, card='cup'), strip=[['cup', 0], ['cup', 1]],
                              plan=[[i, 'Модуль', 'Состояние', 'Детали'] for i in range(1, 11)])

    def build(self):
        return rv.build(self.root, self.selection, 'Review-test')

    def test_roundtrip_shared_origin_and_verbatim_utf8(self):
        before = json.dumps(self.selection)
        out = self.build()
        html = (out/'Index.html').read_text('utf8')
        raw = html.split('<script id="data" type="application/json">')[1].split('</script>')[0]
        self.assertNotIn('<script>', raw)
        data = json.loads(raw)
        self.assertEqual(self.raw, data['cards'][1]['texts'][0]['body'])
        self.assertEqual(data['cards'][0]['media'][0], data['cards'][1]['media'][0])
        self.assertIn('%20%231.png', data['hero']['url'])
        self.assertEqual(data['stats'], dict(answers=1, files=3))
        self.assertEqual(before, json.dumps(self.selection))
        self.assertEqual(3, rv.verify(self.root, 'Review-test'))

    def test_no_replace(self):
        result = self.build()/'Index.html'
        prior = result.read_bytes()
        with self.assertRaises(ValueError):
            self.build()
        self.assertEqual(prior, result.read_bytes())

    def test_reject_broken_routes_and_reserved_ids(self):
        for route in [[], ['missing'], ['cup', 'cup']]:
            self.selection['route'] = route
            with self.assertRaises(ValueError):
                self.build()
        self.selection['route'] = ['cup']
        self.transcript['id'] = 'constructor'
        with self.assertRaises(ValueError):
            self.build()

    def test_incomplete_pairs(self):
        for pair in [[0, 3], [0, 0], [-1, 1], [True, 0]]:
            self.first['pair'] = pair
            with self.assertRaises(ValueError):
                self.build()
        del self.first['pair']
        self.first['media'].pop()
        with self.assertRaises(ValueError):
            self.build()

    def test_hide_private_covers_and_exclude_missing_portraits(self):
        for ref in [['text', 0], ['cup', 9], ['missing', 0]]:
            self.selection['strip'][0] = ref
            with self.assertRaises(ValueError):
                self.build()
        self.selection['strip'][0] = ['cup', 1]
        self.first['private'] = True
        with self.assertRaises(ValueError):
            self.build()

    def test_no_overlay_different_sizes(self):
        Image.new('RGB', (5, 2)).save(self.root / 'input' / 'b.png')
        with self.assertRaises(ValueError):
            self.build()
        self.first['aligned'] = False
        self.build()

    def test_local_files_only(self):
        for name in ['../input/b.png', 'https://example.org/a.png', 'file:///a.png',
                     'C:/test.png', str(self.root / 'input' / 'b.png'), 'Logs/a.txt']:
            self.first['media'][0]['path'] = name
            with self.assertRaises(ValueError):
                self.build()
        self.assertFalse((self.root / 'Result').exists())

    def test_hash_before_write(self):
        self.first['media'][0]['sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'Hash mismatch'):
            self.build()
        self.assertFalse((self.root / 'Result').exists())

    def test_tampering(self):
        listing = self.build() / 'Index.html'
        (self.root/'Logs'/'a.txt').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Changed source'):
            rv.verify(self.root, 'Review-test')
        listing.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Changed viewer'):
            rv.verify(self.root, 'Review-test')


if __name__ == '__main__':
    unittest.main()
