"""Verify the second author study without loading any personal print or model."""
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip import moss_light
from moss_author_set import entry,write,read
import moss_print_transfer as transfer
import moss_print_report as report
from test_moss_pigment import drawing,library


class PrintTransferTests(unittest.TestCase):
    def setUp(self):
        (ROOT/'Logs').mkdir(exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'Logs')
        self.addCleanup(self.tmp.cleanup)
        self.job=Path(self.tmp.name)

    def test_transfer_never_moves_ink_or_luma(self):
        image,t,s=drawing()
        image[:]=[189,172,140]
        gray=np.full(image.shape[:2],169,'u1')
        gray[45:47]=5
        gray[103:127]=250
        for mode in ('print','match','balanced'):
            result=transfer.transfer(gray,image,t,s,library(),mode)
            np.testing.assert_array_equal(moss_light.luma(image),moss_light.luma(result))
            np.testing.assert_array_equal(image[gray!=169],result[gray!=169])
            self.assertGreater((image!=result).sum(),0)
        with self.assertRaises(ValueError):
            transfer.transfer(gray,image,t,s,library(),'other')

    def test_cross_split_rejected_before_loading_target(self):
        fake=dict(sha256='a'*64)
        spec=dict(schema='moss-print-pairs-1',split=dict(train=[fake],validation=[],test=[fake]),pairs=[])
        with self.assertRaises(ValueError):
            transfer.library(self.job,spec)

    def test_lock_rejects_exposed_test_or_weak_validation(self):
        source=self.job/'set.json'
        write(source,{})
        root=self.job/'render'
        with patch.object(report,'write',wraps=write)as action:
            (root/'base-test').mkdir(parents=True)
            with self.assertRaises(ValueError):
                report.freeze(self.job)
            (root/'base-test').rmdir()
            run=self.job/'training/chroma'
            run.mkdir(parents=True)
            write(run/'selection.json',dict(smoke=False,winner=dict(proof={})))
            place=root/'chroma-val'
            for folder in ('pilot-val','chroma-val/print','chroma-val/match','chroma-val/balanced'):
                (root/folder).mkdir(parents=True)
                if not folder.endswith('balanced'):
                    write(root/folder/'scores.json',{})
            write(place/'scores.json',dict(means=dict(ab_error=[20,16],stroke_pct=[63,80],missed_pct=[19,18])))
            write(place/'setup.json',dict(proof={},strength=1.,group='validation',data=entry(source)['sha256']))
            score=place/'balanced/scores.json'
            write(score,dict(means=dict(ab_error=18,stroke_pct=80,missed_pct=22)))
            with self.assertRaises(ValueError):
                report.freeze(self.job)
            action.assert_not_called()
            score.rename(score.with_suffix('.previous'))
            write(score,dict(means=dict(ab_error=18,stroke_pct=80,missed_pct=12)))
            report.freeze(self.job)
            self.assertEqual(read(self.job/'locked-pilot.json')['correction'],'balanced')
            with self.assertRaises(FileExistsError):
                report.freeze(self.job)


if __name__=='__main__':
    unittest.main()
