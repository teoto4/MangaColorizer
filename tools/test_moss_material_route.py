"""Verify the reversible guide and controller receipts with synthetic images only."""
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
import moss_book_second as book
from moss_author_set import entry,write,read
from mip.runtime import digest


class MaterialGuide(unittest.TestCase):
    def setUp(self):
        cache=tempfile.TemporaryDirectory(dir=ROOT/'Logs')
        self.addCleanup(cache.cleanup)
        home=Path(cache.name)
        paths=[home/name for name in ('model','detail','body','bounded','out','box')]
        for p in paths:
            p.mkdir()
        model,views,source,control,out,box=paths
        write(model/'frozen.json',{})
        write(views/'0000.json',{})
        for f in (source,control,out,box):
            write(f/'setup.json',dict(example=f.name))
        case=source/'0'
        target=control/'0'
        case.mkdir()
        target.mkdir()
        gray=np.full((258,313),205,'u1')
        gray[38:141,53:123]=0
        gray[44:136,59:118]=161
        hints=np.zeros_like(gray)
        hints[45:135,60:117]=3
        marked=(hints==3).astype('u1')
        art=np.repeat(gray[...,None],3,2)
        art[hints==3]=[60,90,120]
        def store(dst,pic):
            Image.fromarray(pic).save(dst)
            return entry(dst)
        rec=dict(index=0,source=dict(sha256='verified'),setup=digest(source/'setup.json'),
                 scan=store(case/'scan.png',gray),hint=store(case/'hint.png',art),
                 mask=store(case/'labels.png',hints))
        write(case/'guide.json',rec)
        rspec=dict(index=0,spec=digest(control/'setup.json'),input=digest(case/'guide.json'),
                   targets=[dict(key=1,pixels=int(marked.sum()))],regions=store(target/'regions.png',marked))
        write(target/'regions.json',rspec)
        self.flow=SimpleNamespace(job=home,rows=[{'scan':dict(rec['source'],name='synthetic')}])
        self.params=[self.flow,model,0,views,source,control,out,box]
        self.gray=gray
        self.mark=marked
        self.source=art

    def check(self,first,second):
        with patch.object(book,'load_observation',return_value=(first,second)):
            return book.review_page(*self.params)

    def test_changed_route_roundtrip_and_tamper(self):
        first=np.zeros((25,32,4),dtype='f')
        first[...,3]=.14
        second=np.zeros_like(first)
        second[...,1]=.8
        self.assertTrue(self.check(first,second))
        out,box=self.params[-2:]
        doc=read(out/'0/guide.json')
        self.assertEqual(doc['material_review']['total'],int(self.mark.sum()))
        self.assertEqual(read(box/'0/regions.json')['targets'],[])
        self.assertTrue(self.check(first,second))
        new=np.array(Image.open(out/'0/hint.png'))
        np.testing.assert_array_equal(new[self.mark==0],self.source[self.mark==0])
        np.testing.assert_array_equal(new[...,0],self.gray)
        np.testing.assert_array_equal(new[...,1],self.gray)
        np.testing.assert_array_equal(new[...,2],self.gray)
        with (box/'0/regions.png').open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaises(ValueError):
            self.check(first,second)

    def test_no_op_needs_no_duplicate_image(self):
        first=np.zeros((20,30,4),dtype='f')
        first[...,3]=.5
        self.assertFalse(self.check(first,first))
        self.assertFalse((self.params[-1]/'0').exists())
        self.assertFalse((self.params[-2]/'0').exists())


if __name__=='__main__':
    unittest.main()
