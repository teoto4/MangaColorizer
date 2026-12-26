"""Source-only cast, work boundaries, and offline viewer invariants."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys
import json

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import cast_index as cast
from mip.runtime import digest
from mip.knowledge import Knowledge


class Library(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.inp = self.root/'input'
        self.paths = []
        for name,value in [('Book/ch 1/One & One.png',125),('Book/ch 1/Copy.png',125),
                           ('Book/ch 1/Other.png',160),('Book/ch 2/Test.png',125),('Study/Book/S.png',140)]:
            p = self.inp/name
            p.parent.mkdir(parents=True,exist_ok=True)
            Image.new('L',(96,114),value).save(p)
            self.paths.append(p)
        for file in ('models/identity.onnx','models/distance.onnx','Config/portrait-weights.json'):
            path = self.root/file
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(b'fake')
        self.out = self.root/'Result'/'Cast'
        self.pages = self.paths[:3]
        self.db = Knowledge(self.root/'Logs/db.db')

    def test_only_one_chapter(self):
        self.assertEqual(cast.validate_files(self.root,self.pages)[1],'input/book')
        for selection in ([], self.paths[:4], self.pages*2, self.paths[-1:], [self.root/'Output.png']):
            with self.assertRaises(ValueError):
                cast.validate_files(self.root,selection)
        with self.assertRaises(ValueError):
            cast.build(self.root,self.pages,self.inp/'Book/output')
        with self.assertRaises(InterruptedError):
            cast.build(self.root,self.pages,self.out,stop=lambda:True)
        self.assertFalse(self.out.exists())

    def run_index(self,folder,empty=False,mutate=None,build=cast.build):
        def fake_heads(root,gray,panels,page,cache):
            if mutate is not None:
                mutate()
            return [] if empty else [dict(id=page,head=[10,4,91,100],
                                             frame=None,face_score=.74,head_score=.8)]
        with patch.object(cast.vision,'Reader') as reader, patch.object(cast.pc,'portraits',fake_heads), \
                patch.object(cast.pc,'describe',lambda g,rows:np.ones((len(rows),4,6),'f')), \
                patch.object(cast.pc,'affinity',lambda a,b:np.ones((4,len(b),len(b)),'f')*.023):
            reader.return_value.proof={'code':'test'}
            reader.return_value.head.return_value={}
            return build(self.root,self.pages,folder,db=self.db)

    def test_record_and_render_without_repainting(self):
        before = list(map(digest,self.pages))
        first = self.run_index(self.out)
        self.assertEqual(first['revision'],1)
        self.assertEqual(first['pages'][1]['duplicate_of'],1)
        self.assertEqual(len(first['portraits']),2)
        self.assertEqual(len(first['groups']),1)
        for r in first['portraits']:
            self.assertEqual(digest(self.out/r['crop']),r['thumbnail'])
            with Image.open(self.out/r['crop']) as thumb:
                self.assertEqual(thumb.mode,'L')
        html = (self.out/'index.html').read_text(encoding='utf-8')
        self.assertIn('One &amp; One.png',html)
        self.assertNotIn('<script',html)
        self.assertNotIn(str(self.root),html)
        self.assertIn("default-src 'none'",html)
        self.assertEqual(json.loads((self.out/'cast.json').read_text(encoding='utf-8')),first)
        with self.assertRaises(FileExistsError):
            self.run_index(self.out)
        second = self.run_index(self.out/'second')
        self.assertEqual(second['revision'],2)
        self.assertEqual(second['entity'],first['entity'])
        entries = self.db.history(first['work'],cast.KIND,first['entity'])
        self.assertEqual([r['status'] for r in entries],['hypothesis']*2)
        self.assertEqual(list(map(digest,self.pages)),before)

    def test_missed_and_duplicates_disclosed(self):
        index = self.run_index(self.out,True)
        self.assertEqual(index['groups'],[])
        html = (self.out/'index.html').read_text(encoding='utf-8')
        self.assertIn('Без уверенных портретов',html)
        self.assertIn('Пропущены повторные',html)

    def test_mutation_blocks_publication(self):
        with self.assertRaises(ValueError):
            self.run_index(self.out,mutate=lambda:self.paths[0].write_bytes(self.paths[2].read_bytes()))
        self.assertFalse((self.out/'index.html').exists())
        self.assertEqual(self.db.latest('input/book',cast.KIND),[])

    def test_browser_only_sees_created_assets(self):
        import guide
        from threading import Lock
        session=guide.Session.__new__(guide.Session)
        session.cast_files={}
        session.status={'phase':'scan'}
        session.files=self.pages
        session.dest=self.root/'Result'
        session.lock=Lock()
        with patch.object(cast,'build',lambda r,p,folder,**kwargs:self.run_index(folder)):
            session.cast_index()
        stamp=session.status['cast']
        self.assertEqual(session.status['phase'],'done')
        self.assertIsNone(session.cast_file(stamp+'/cast.json'))
        self.assertIsNone(session.cast_file(stamp+'/../index.html'))
        raw,mime=session.cast_file(stamp+'/index.html')
        self.assertIn('text/html',mime)
        self.assertIn(b'0001-01.png',raw)
        self.assertEqual(session.cast_file(stamp+'/0001-01.png')[1],'image/png')
        (self.out/stamp/'0001-01.png').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            session.cast_file(stamp+'/0001-01.png')

    def test_blocks_and_incomplete_descriptors(self):
        def row(n):
            return n,list(range(n)),[0]*n,[0]*n
        def count(rows,*other):
            return len(rows)
        parts = list(cast.segment((row(48),row(48),row(8)),count))
        self.assertEqual([x[-1] for x in parts],[96,8])
        for bad in (row(97),(1,[1],[],[1])):
            with self.assertRaises(ValueError):
                list(cast.segment([bad],count))


if __name__=='__main__':
    unittest.main()
