"""Only dummy payloads, no GPU imports, scans or user files."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import Mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from mip import training_replay as stable


class Replay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.meta = {'seed':'227','alpha':'это пример','steps':'4'}

    def sample(self,key,metadata):
        target = self.root/(key+'.partial')
        obj = {'__metadata__':metadata,'t':{'dtype':'I8','shape':[8],'data_offsets':[0,8]}}
        data = json.dumps(obj,ensure_ascii=False,separators=(',',':')).encode('utf-8')
        size = len(data)+(-len(data))%8
        target.write_bytes(size.to_bytes(8,'little')+data.ljust(size,b' ')+b'12345678')
        return target

    def test_exact_metadata_order_and_payload(self):
        a,b = self.sample('a',self.meta),self.sample('b',dict(reversed(list(self.meta.items()))))
        original = a.read_bytes()
        self.assertNotEqual(original,b.read_bytes())
        for p in (a,b):
            stable.order_header(p,self.meta)
        self.assertEqual(a.read_bytes(),b.read_bytes())
        self.assertEqual(a.read_bytes()[:8],original[:8])
        self.assertEqual(a.read_bytes()[-8:],b'12345678')
        self.assertEqual(json.loads(a.read_bytes()[8:-8])['__metadata__'],self.meta)

    def test_bad_header_unchanged(self):
        for i,raw in enumerate([b'',b'0'*12,b'\x08'+b'\0'*7+b'{}      '+b'payload',
                                b'\x0d'+b'\0'*7+b'{"a":1,"a":2}'+b'payload']):
            p = self.root/(str(i)+'.partial')
            p.write_bytes(raw)
            with self.assertRaises(ValueError):
                stable.order_header(p,self.meta)
            self.assertEqual(p.read_bytes(),raw)

    def test_exclude_published_files(self):
        p = self.sample('a',self.meta)
        name = p.rename(p.with_suffix('.safetensors'))
        with self.assertRaises(ValueError):
            stable.order_header(name,self.meta)

    def test_changed_metadata_and_non_strings(self):
        for i,m in enumerate([{'other':'1'},{'seed':227}]):
            p = self.sample(str(i),m)
            original = p.read_bytes()
            with self.assertRaises(ValueError):
                stable.order_header(p,m if i else self.meta)
            self.assertEqual(original,p.read_bytes())

    def test_determinism_is_mandatory(self):
        torch = Mock()
        torch.are_deterministic_algorithms_enabled.return_value = False
        with self.assertRaises(RuntimeError):
            stable.configure(torch)
        torch.use_deterministic_algorithms.assert_called_once_with(True,warn_only=False)
        self.assertTrue(torch.backends.cudnn.deterministic)
        self.assertFalse(torch.backends.cudnn.benchmark)


if __name__=='__main__':
    unittest.main()
