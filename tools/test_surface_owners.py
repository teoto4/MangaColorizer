"""Silhouette, portrait and nested panel invariants. No checkpoints required."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from mip import instance_person as fig, surface_owners as so


def proposal(x=0, r=128, score=.91, value=6.):
    m = np.full(fig.GRID,-5.,dtype='f')
    m[:,x*3:r*3] = value
    return ([x,0,r,128],score,m)


def portrait(x, ident, frame='front', overlay=False):
    return dict(id=ident,face=[x+5,9,x+19,23],head=[x,5,x+24,26],frame=frame,overlay=overlay)


class Attribution(unittest.TestCase):
    def setUp(self):
        self.parts = np.ones((128,128),'uint8')
        self.parts[7:12] = 3
        self.parts[55:99] = 10
        self.parts[99:] = 12
        self.left = portrait(14,'left')
        self.right = portrait(84,'right')
        self.layout = dict(bodies=[],panels=[dict(rect=[0,0,128,128],id='front')])

    def attr(self, rows, proposals):
        return so.attribute(self.parts,self.layout,rows,proposals)

    def test_silhouette_extends_to_fabric(self):
        x,s,report = self.attr([self.left],[proposal(6,72)])
        self.assertEqual(1,x[72,56])
        self.assertGreaterEqual(s[72,56],153)
        self.assertFalse(x[:,100:].any())
        self.assertFalse(x[99:].any())
        self.assertFalse(s[99:].any())
        self.assertEqual('hypothesis',report['status'])
        self.assertEqual(0,report['rows'][0]['figure'])

    def test_no_owner_without_face(self):
        x,s,_ = self.attr([],[proposal()])
        self.assertFalse(x.any() or s.any())

    def test_reject_two_heads_in_one_mask(self):
        x,s,d = self.attr([self.left,self.right],[proposal()])
        self.assertIsNone(d['rows'][0]['figure'])
        self.assertFalse(s.any())
        self.assertFalse(x[70:].any())

    def test_order_and_occlusion(self):
        a,b = proposal(5,79),proposal(58,125)
        x,s,_ = self.attr([self.left,self.right],[a,b])
        self.assertEqual(1,x[74,26])
        self.assertEqual(2,x[74,86])
        self.assertEqual(0,x[74,66])
        self.assertEqual(0,s[74,66])
        y,w,_ = self.attr([self.right,self.left],[b,a])
        self.assertTrue(np.array_equal(x,np.where(y,3-y,0)))
        self.assertTrue(np.array_equal(s,w))

    def test_panel_veto(self):
        self.layout['panels'].insert(0,dict(id='inset',rect=[10,40,65,90]))
        m,s,_ = self.attr([self.left],[proposal()])
        self.assertEqual(0,m[67,27])
        self.assertEqual(0,s[67,27])
        self.assertEqual(1,m[67,95])

    def test_verified_overlay_can_cross(self):
        self.layout['panels'].append(dict(id='inset',rect=[10,40,65,90]))
        m,_,_ = self.attr([portrait(14,'x',None,True)],[proposal()])
        self.assertEqual(1,m[67,27])

    def test_fabric_needs_more_support(self):
        x,s,_ = self.attr([self.left],[proposal(score=.48)])
        self.assertEqual(1,x[48,30])
        self.assertLess(s[48,30],153)
        self.assertFalse(x[70:].any())

    def test_same_frame_body_does_not_override_neighbour(self):
        self.layout['bodies'] = [dict(rect=[0,0,120,128],score=.88)]
        m,s,_ = self.attr([self.left,self.right],[])
        self.assertFalse(m[44:].any())
        self.assertFalse(s.any())

    def test_rect_fallback_not_sufficient_for_transfer(self):
        self.layout['bodies'] = [dict(rect=[0,0,120,128],score=.88)]
        m,s,_ = self.attr([self.left],[])
        self.assertEqual(1,m[42,16])
        self.assertFalse(m[70:].any())
        self.assertFalse(s.any())

    def test_bad_evidence(self):
        with self.assertRaises(ValueError):
            self.attr([self.left,self.left],[])
        with self.assertRaises(ValueError):
            self.attr([portrait(-6,'bad')],[])
        with self.assertRaises(ValueError):
            self.attr([self.left],[proposal(value=float('nan'))])

    def test_raw_only(self):
        x,meta = fig._input(self.parts)
        self.assertEqual((1,3,640,640),x.shape)
        self.assertEqual((0,0,640,640,5.),meta)
        with self.assertRaises(ValueError):
            fig._input(x)
        with self.assertRaises(ValueError):
            fig._input(x[0,0])

    def test_decode(self):
        data = {'mask_proto':np.zeros((1,8,80,80),'f')}
        for scale in (8,16,32):
            n = 640//scale
            data['scores.stride'+str(scale)] = np.full((1,1,n,n),-10.,'f')
            data['bboxes.stride'+str(scale)] = np.full((1,4,n,n),50.,'f')
            data['coeffs.stride'+str(scale)] = np.zeros((1,169,n,n),'f')
        data['scores.stride8'][0,0,40,40] = 2.
        data['coeffs.stride8'][0,-1,40,40] = 3.
        shape,params = (128,128),(0,0,640,640,5.)
        rows = fig.decode(shape,params,data)
        self.assertEqual(1,len(rows))
        self.assertEqual([54,54,74,74],rows[0][0])
        self.assertTrue((rows[0][2]==3).all())
        data['scores.stride8'][0,0,40,40] = -9.
        self.assertEqual([],fig.decode(shape,params,data))
        data['mask_proto'][0,0,0,0] = np.inf
        with self.assertRaises(ValueError):
            fig.decode(shape,params,data)


if __name__=='__main__':
    unittest.main()
