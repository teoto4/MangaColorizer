"""Run using the Studio environment. No weights or GPU jobs needed."""
from pathlib import Path
import tempfile
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import moss_prompts as prompts

try:
    import torch
    import safetensors.torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None,'Needs the Studio Python')
class TextCache(unittest.TestCase):
    def branches(self):
        return tuple([[torch.ones((1,n,128),dtype=torch.bfloat16),
                       dict(pooled_output=None,attention_mask=torch.ones((1,n),dtype=torch.long))]]
                     for n in (33,32))

    def test_roundtrip(self):
        data = self.branches()
        encoded = prompts.pack(data,torch)
        a,b = prompts.unpack(encoded,torch)
        for source,target in zip(data,(a,b)):
            self.assertTrue(torch.equal(source[0][0],target[0][0]))
            self.assertIsNone(target[0][1]['pooled_output'])
            self.assertTrue(torch.equal(source[0][1]['attention_mask'],target[0][1]['attention_mask']))

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            ok = prompts.store(folder,'a',self.branches(),torch)
            self.assertEqual(prompts.read_cache(folder,'a',torch)[1]['sha256'],ok['sha256'])
            self.assertIsNone(prompts.read_cache(folder,'b',torch))
            (folder/'a.safetensors').write_bytes(b'damaged')
            self.assertIsNone(prompts.read_cache(folder,'a',torch))

    def test_shape_or_metadata(self):
        data = self.branches()
        data[0][0][1]['text'] = 'personal'
        with self.assertRaises(ValueError):
            prompts.pack(data,torch)
        data = self.branches()
        data[0][0][0][0,0,0] = float('nan')
        with self.assertRaises(ValueError):
            prompts.unpack(prompts.pack(data,torch),torch)

    def test_job_version(self):
        for text in prompts.WORDS:
            self.assertEqual(prompts.TEMPLATE.format(text), (
                '<|im_start|>user\n'+text+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nSure,'))


if __name__=='__main__':
    unittest.main()
