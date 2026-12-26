"""Replaying the local normal equations must never substitute a different profile."""
from pathlib import Path
import hashlib
import sys
import os
import tempfile
import unittest

if __name__=='__main__':
    os.environ['OPENBLAS_NUM_THREADS'] = '2'

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import iris_rebuild as ib, iris_projection as ip
from mip.runtime import digest,encode


class Rebuild(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.identity = np.eye(ib.DEPTH,dtype='f')[None,:,:]
        self.vector = np.zeros((1,ib.DEPTH),'f')

    def test_exact_ridge(self):
        self.vector[0,11] = 4
        out = ib.fit(self.identity,self.vector,1.)
        self.assertEqual(out[0,11],2.)
        self.assertEqual(self.identity[0,11,11],1.)

    def test_invalid_or_asymmetric(self):
        for value in (np.nan,2.0):
            self.identity[0,0,1] = value
            with self.assertRaises(ValueError):
                ib.fit(self.identity,self.vector,.5)

    def test_transfer_is_size_and_digest_bound(self):
        f = self.root/'block.f32'
        fields = np.concatenate([self.identity,self.vector[:,:,None]],-1)
        fields.tofile(f)
        a,b = ib.read_block(f,1,digest(f))
        self.assertTrue(np.array_equal(a,self.identity))
        self.assertTrue(np.array_equal(b,self.vector))
        with self.assertRaises(ValueError):
            ib.read_block(f,2,digest(f))
        with self.assertRaises(ValueError):
            ib.read_block(f,1,'c'*64)
        fields[0,0,0] = np.inf
        fields.tofile(f)
        with self.assertRaises(ValueError):
            ib.read_block(f,1,digest(f))

    def test_exact_content_required(self):
        enc = 'e'*64
        corpus = 'a'*64
        weights = {k:np.zeros((n,ib.DEPTH),'f') for k,n in ip.BLOCKS.items()}
        blob = ip.serialize(weights,corpus,enc)
        revision = hashlib.sha256(blob).hexdigest()
        target = self.root/'Result/Recovery/Eyes'/(revision+'-training')
        target.mkdir(parents=True)
        parts = {}
        for key,n in ip.BLOCKS.items():
            f = target/(key+'.f32')
            with f.open('wb') as stream:
                stream.truncate(n*ib.DEPTH*(ib.DEPTH+1)*4)
            parts[key] = digest(f)
        data = dict(schema=ib.SCHEMA,revision=revision,corpus=corpus,encoders=enc,
                    regularization=ib.REG,parts=parts)
        recipe = target/'fit.json'
        recipe.write_text(encode(data),'utf8')
        self.assertEqual(ib.recover(self.root,revision,enc),blob)
        self.assertFalse(ip.version_path(self.root,revision).exists())
        with self.assertRaises(ValueError):
            ib.recover(self.root,revision,'d'*64)
        data['corpus'] = '8'*64
        recipe.write_text(encode(data),'utf8')
        with self.assertRaises(ValueError):
            ib.recover(self.root,revision,enc)
        with self.assertRaises(ValueError):
            ib.recover(self.root,'../unknown',enc)


if __name__=='__main__':
    unittest.main()
