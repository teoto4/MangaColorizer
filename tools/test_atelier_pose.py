"""Production geometry and recovery. No weights needed."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from mip import atelier_pose as geometry
import pose


def detected(n,c=.8):
    pts = np.zeros((17,3),'f')
    pts[5:5+n,2] = c
    return 0,pts


class Orientation(unittest.TestCase):
    def test_strong_first_view_skips_survey(self):
        def unused():
            self.fail('unexpected survey')
            yield None
        first = detected(11)
        self.assertIs(geometry._more_visible(first,unused()),first)

    def test_abstain_low_visibility(self):
        for old,new in ((0,8),(9,9),(10,9),(11,12)):
            first = detected(old)
            self.assertIs(geometry._more_visible(first,[detected(new)]),first)

    def test_recover(self):
        first = detected(0)
        better = -112,detected(12)[1]
        self.assertIs(geometry._more_visible(first,[detected(8),better]),better)

    def test_one_skeleton_no_joint_cherry_picking(self):
        x = detected(10,.76)
        y = 90,detected(10,.78)[1]
        self.assertIs(geometry._more_visible(detected(7),[x,y]),x)

    def test_inverse_transform(self):
        class Fake:
            iterations = 0

            def run(self,_,data):
                u = np.zeros((1,17,384),'f')
                v = np.zeros((1,17,512),'f')
                u[...,190 if self.iterations%2 else 192] = .8
                v[...,256] = .8
                self.iterations += 1
                return u,v

        im = np.zeros((410,235,3),'uint8')
        for angle in (0,-68,112,180):
            p = geometry._estimate(im,Fake(),pose.FLIP,angle,.88,True)
            np.testing.assert_allclose(p[:,:2],np.tile([117.5,205.],(17,1)),atol=.001)
            self.assertTrue(np.all(p[:,2]>.5))

    def test_bad_output(self):
        class Fake:
            def run(self,_,data):
                return np.full((1,17,384),np.nan),np.zeros((1,17,512),'f')

        with self.assertRaises(ValueError):
            geometry._estimate(np.zeros((40,90,3),'uint8'),Fake(),pose.FLIP,0,1.15,False)

    def test_assessment_is_blind_to_target(self):
        frame = Image.new('RGB',(800,800))
        row = detected(11)
        with patch.object(geometry,'direct',return_value=row),patch.object(geometry,'_survey',return_value=[]):
            a,b = [geometry.measure(frame,geometry.validate(dict(source=key))) for key in ('rise','step')]
            self.assertEqual(a['points'],b['points'])
            self.assertEqual(a['visible'],11)
            self.assertEqual(a['version'],'limb12-085-v2')


if __name__=='__main__':
    unittest.main()
