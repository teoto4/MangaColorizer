"""The local ZIP audit must preserve RGB, reject reuse and never extract member paths."""
from contextlib import ExitStack
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import moss_author_set as author
import moss_print_source as source


def encode(image):
    data = BytesIO()
    image.save(data, format='PNG')
    return data.getvalue()


class PrintSource(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.inputs = root / 'input'
        self.folder = root / 'Logs' / 'test'
        self.inputs.mkdir()
        self.folder.mkdir(parents=True)
        for mod in (source, author):
            stack.enter_context(patch.object(mod, 'ROOT', root))
        for mod in (source, source.panels):
            path = root / Path(mod.__file__).name
            path.write_bytes(b'local test worker')
            stack.enter_context(patch.object(mod, '__file__', str(path)))
        self.originals = {}
        rng = np.random.default_rng(42)
        for i in range(3):
            with zipfile.ZipFile(self.inputs / f'{i}.zip', 'x') as book:
                book.writestr('meta.json', json.dumps({'tags': [{'type':'language', 'name':'test'}]}))
                for n in (10, 2):
                    name = f'../../{n}.png'
                    array = rng.integers(0, 256, (136, 120, 3), dtype=np.uint8)
                    self.originals[(f'volume{i:02}', name)] = array
                    book.writestr(name, encode(Image.fromarray(array)))
        self.catalog = source.inventory(self.inputs)
        self.review = dict(approved=True, volumes={
            key: dict(sha256=book['archive']['sha256'], split=part, group=key, pages=[1, 2])
            for (key, book), part in zip(self.catalog['volumes'].items(), source.PARTS)})
        self.path = self.folder / 'selection.json'
        author.write(self.path, self.review)

    def test_roundtrip_audit_and_no_overwrite(self):
        source.run(self.inputs, self.folder, self.path)
        receipt = author.read(self.folder / 'manifest.json')
        self.assertEqual(receipt['overlap']['checked'], 12)
        self.assertFalse(receipt['overlap']['matches'])
        self.assertEqual(receipt['pages'][0]['member'], '../../2.png')
        self.assertEqual(receipt['pages'][0]['source']['file'], 'Logs/test/pages/volume00/001.png')
        self.assertFalse((self.folder / '2.png').exists())
        for row in receipt['pages']:
            self.assertIn(row['source'], receipt['split'][row['split']])
            with Image.open(author.checked(row['source'], self.folder / 'pages')) as image:
                self.assertEqual(image.mode, 'RGB')
                np.testing.assert_array_equal(np.asarray(image), self.originals[(row['volume'], row['member'])])
        with self.assertRaisesRegex(ValueError, 'fresh'):
            source.run(self.inputs, self.folder, self.path)

    def test_inventory_only_by_default(self):
        source.run(self.inputs, self.folder)
        report = author.read(self.folder / 'inventory.json')
        self.assertEqual(report['volumes']['volume00']['metadata']['language'], ['test'])
        self.assertFalse((self.folder / 'pages').exists())
        self.assertFalse((self.folder / 'contact.jpg').exists())

    def test_work_and_hash_validation(self):
        choice = self.review['volumes']['volume01']
        for field, value, reason in [('group', ' VOLUME00 ', 'crosses'), ('sha256', 'x', 'changed'),
                                     ('pages', [0], 'number'), ('pages', [True], 'number'),
                                     ('pages', [1, 1], 'Identical'), ('pages', [1], 'two or more')]:
            with self.subTest(field=field, value=value), patch.dict(choice, {field:value}):
                with self.assertRaisesRegex(ValueError, reason):
                    source.selected(self.catalog, self.review)
        self.review['approved'] = False
        with self.assertRaisesRegex(ValueError, 'review'):
            source.selected(self.catalog, self.review)

    def test_edited_lettering_and_colour_gate(self):
        gray = np.arange(120, dtype=np.uint8)[None, :].repeat(136, axis=0)
        first = Image.fromarray(gray).convert('RGB')
        first_info, a = source.describe(first)
        self.assertEqual(first_info['colour_share'], 0)
        first.paste((255, 255, 255), (40, 30, 50, 40))
        _, b = source.describe(first)
        self.catalog['similar'] = source.similar([a, b], ['volume00/001', 'volume02/002'])
        with self.assertRaisesRegex(ValueError, 'Similar'):
            source.selected(self.catalog, self.review)
        self.catalog['volumes']['volume00']['pages'][0].update(first_info)
        with self.assertRaisesRegex(ValueError, 'colour'):
            source.selected(self.catalog, self.review)

    def test_reject_panel_before_export(self):
        with patch.object(source.panels, 'overlap', return_value={'aligned': 1200}):
            with self.assertRaisesRegex(ValueError, 'Reused'):
                source.run(self.inputs, self.folder, self.path)
        self.assertEqual(len(author.read(self.folder / 'rejected.json')['matches']), 12)
        self.assertFalse((self.folder / 'pages').exists())
        self.assertFalse((self.folder / 'manifest.json').exists())

    def test_modified_input_and_transparency(self):
        pages = source.selected(self.catalog, self.review)
        with zipfile.ZipFile(self.inputs / '0.zip', 'a') as book:
            book.writestr('changed.txt', b'changed')
        with self.assertRaisesRegex(ValueError, 'Unverified'):
            next(source.originals(pages))
        with self.assertRaisesRegex(ValueError, 'Transparent'):
            source.decode(encode(Image.new('RGBA', (120, 136))))


if __name__ == '__main__':
    unittest.main()
