"""Prevent repeated panels from turning a validation page into a spurious success."""
from pathlib import Path
import sys
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import moss_print_overlap as audit


def pen(seed):
    sheet=np.full((592,466),233,np.uint8)
    rng=np.random.default_rng(seed)
    for _ in range(87):
        x,y,a,b=rng.integers([40,40,5,4],[425,550,33,22])
        cv2.ellipse(sheet,(int(x),int(y)),(int(a),int(b)),float(rng.uniform(-50,50)),
                    0,235,int(rng.integers(10,150)),2,cv2.LINE_AA)
    return sheet


class PanelCheck(unittest.TestCase):
    def test_partial_panel_with_new_content(self):
        a,b=pen(4),pen(54)
        b[4:309,40:440]=a[192:497,14:414]
        match=audit.overlap(a,b)
        self.assertGreater(match['aligned'],1000)
        self.assertAlmostEqual(match['transform'][1][2],-188,delta=2)
        self.assertIsNone(audit.overlap(a,pen(3)))

    def test_blank_and_no_ink(self):
        a=np.full((590,418),247,np.uint8)
        self.assertIsNone(audit.overlap(a,pen(1)))
        self.assertIsNone(audit.overlap(a,a))

    def test_landmarks_alone_do_not_count(self):
        coords=audit.landmarks(pen(3))
        self.assertIsNone(audit.overlap(pen(1),pen(2),coords,coords))

    def test_repeated_control_does_not_count(self):
        s=dict(sha256='s')
        rec=dict(query=s,reused=[dict(source=dict(sha256='a'))])
        self.assertEqual(audit.assess([dict(source=s)],[rec]),dict(remaining=0,scores=None))
        with self.assertRaises(ValueError):
            audit.assess([dict(source=s),dict(source=s)],[rec,rec])
        with self.assertRaises(ValueError):
            audit.assess([dict(source=dict(sha256='b'))],[rec])


if __name__=='__main__':
    unittest.main()
