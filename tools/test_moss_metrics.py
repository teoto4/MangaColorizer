"""Synthetic fixtures for immutable, native-grid paired audits."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parent))
import moss_metrics as metrics


class TestAudit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.gray = np.full((81,60),189,'uint8')
        self.gray[:,28:31] = 15
        self.rgb = np.stack([self.gray]*3,-1)
        self.mask = np.ones_like(self.gray)
        self.mask[:,31:] = 10
        self.box = [0,0,60,81]
        pair = [[14,28,1],[46,28,10]]
        original = self.add('old',np.ones_like(self.mask))
        updated = self.add('new',self.mask)
        self.data = dict(id='one',split='held',scan=self.add('gray',self.gray),
                         before=self.add('before',self.rgb),after=self.add('after',self.rgb),
                         protect=self.add('lock',np.uint8(self.gray<=32)*255),
                         old=dict(panels=[self.box,self.box],mask=original),
                         new=dict(panels=[self.box],mask=updated),
                         samples=pair,pairs=[pair],seams=[pair],panels=[self.box])

    def add(self,name,img):
        path = self.root/(name+'.png')
        Image.fromarray(img).save(path)
        return dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def run_audit(self,n=1):
        path = self.root/'audit.json'
        path.write_text(json.dumps([self.data]*n),encoding='utf8')
        return metrics.measure(path)

    def test_pair_and_duplicates(self):
        audit = self.run_audit()
        counts = audit['totals']['held']
        self.assertEqual(counts['old_hits'],1)
        self.assertEqual(counts['old_strict'],0)
        self.assertEqual(counts['new_strict'],1)
        self.assertEqual(counts['new_boundary'],1)
        self.assertEqual(counts['old_proposals'],2)
        self.assertEqual(counts['old_iou50'],1)
        self.assertTrue(audit['protected_intact'])
        with self.assertRaises(ValueError):
            self.run_audit(2)

    def test_modified_input(self):
        self.data['before']['sha256'] = 'a'*64
        with self.assertRaises(ValueError):
            self.run_audit()

    def test_protection(self):
        self.rgb[7,29] = [180,90,35]
        self.data['after'] = self.add('changed',self.rgb)
        audit = self.run_audit()
        self.assertFalse(audit['protected_intact'])
        self.assertEqual(audit['totals']['held']['protected_errors'],1)
        self.data['protect'] = self.add('unsafe',np.zeros_like(self.gray))
        with self.assertRaises(ValueError):
            self.run_audit()

    def test_invalid_labels(self):
        self.data['pairs'] = [[[14,28,1],[14,28,10]]]
        with self.assertRaises(ValueError):
            self.run_audit()

    def test_bounds(self):
        self.data['panels'] = [[0,0,61,81]]
        with self.assertRaises(ValueError):
            self.run_audit()


if __name__=='__main__':
    unittest.main()
