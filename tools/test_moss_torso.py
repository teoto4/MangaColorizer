from pathlib import Path
import sys
import unittest
import numpy as np
import cv2

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip import cloth_torso as t
from moss_torso_plan import arrange


def observations():
    frames=np.zeros((len(t.views.PADS)*2,17,3),'f')
    frames[:,5:7]=[(102,70,3),(198,70,3)]
    frames[:,11:13]=[(118,220,3),(182,220,3)]
    frames[:,13:15]=[(118,303,3),(182,303,3)]
    return frames


class TestInside(unittest.TestCase):
    def setUp(self):
        self.frames=observations()
        self.bounds=[62,12,226,340]
        self.gray=np.full((361,310),255,'uint8')
        self.reg=np.zeros_like(self.gray,bool)
        self.swatches=dict(cloth=dict(ab=[1,-15]),lining=dict(ab=[2,-2]))
        self.axis=t.axis(self.bounds,self.frames)

    def shape(self,x,y,w,h,tone):
        self.gray[y-2:y+h+2,x-2:x+w+2]=0
        self.gray[y:y+h,x:x+w]=tone
        self.reg[y:y+h,x:x+w]=True

    def test_strong_bilateral_geometry_only(self):
        self.assertEqual(self.axis['legs'],2)
        for k in (5,6,11,12):
            other=self.frames.copy()
            other[:4,k,2]=.12
            self.assertIsNone(t.axis(self.bounds,other))
        wrong=self.frames.copy()
        wrong[:,11:13,1]=421
        self.assertIsNone(t.axis(self.bounds,wrong))
        with self.assertRaises(ValueError):
            t.axis(self.bounds,self.frames[:-1])
        self.frames[0,7,2]=np.nan
        with self.assertRaises(ValueError):
            t.axis(self.bounds,self.frames)

    def test_never_cut_continuous_long_coat(self):
        self.shape(80,48,140,270,120)
        veto,record=t.restrict(self.gray,self.reg,self.axis)
        self.assertFalse(veto.any())
        self.assertIn('reason',record)

    def test_two_visible_legs_and_an_untouched_jacket(self):
        self.shape(79,70,134,148,104)
        self.shape(93,243,50,73,239)
        self.shape(151,243,50,73,240)
        veto,_=t.restrict(self.gray,self.reg,self.axis)
        self.assertFalse(veto[:240].any())
        self.assertGreater(veto.sum(),6300)
        self.assertFalse((veto&~self.reg).any())
        self.assertFalse(t.restrict(self.gray,self.reg,None)[0].any())
        # If both knees are outside the crop, do not infer unfamiliar lower objects.
        self.assertFalse(t.restrict(self.gray,self.reg,dict(self.axis,legs=0))[0].any())

    def test_trousers_need_a_pair_and_separate_torso(self):
        self.shape(82,70,134,124,122)
        self.shape(85,201,56,48,146)
        area=dict(self.axis,legs=0)
        self.assertFalse(t.restrict(self.gray,self.reg,area)[0].any())
        self.shape(158,201,55,48,142)
        self.shape(145,207,9,30,125)
        veto,description=t.restrict(self.gray,self.reg,area)
        self.assertEqual(len(description['paired']),2)
        self.assertTrue(veto[225,149])
        self.assertTrue(veto[224,180])
        self.assertFalse(veto[144,182])

    def test_rotated_body_relative_to_scan(self):
        self.shape(79,70,134,148,104)
        self.shape(93,243,50,73,239)
        angles=self.frames.copy()
        angles[:,:,0]=self.frames[:,:,1]
        angles[:,:,1]=self.gray.shape[1]-1-self.frames[:,:,0]
        axis=t.axis([12,83,340,247],angles)
        first=t.restrict(self.gray,self.reg,self.axis)[0]
        other=t.restrict(np.rot90(self.gray),np.rot90(self.reg),axis)[0]
        self.assertTrue(first.any())
        self.assertTrue(np.array_equal(first,np.rot90(other,-1)))

    def test_lining_cannot_be_a_single_bright_sleeve(self):
        self.shape(79,70,40,130,74)
        self.shape(130,100,35,111,181)
        self.assertFalse(t.lining(self.gray,self.reg,self.axis,self.swatches).any())
        self.shape(181,70,39,130,78)
        centre=t.lining(self.gray,self.reg,self.axis,self.swatches)
        self.assertTrue(centre[121,145])
        self.assertFalse(centre[:,181:].any())
        self.assertFalse(t.lining(self.gray,self.reg,self.axis,{}).any())
        self.assertFalse(t.lining(self.gray,self.reg,None,self.swatches).any())

    def test_actual_plan_preserves_other_owner_and_correction_never_grows(self):
        self.shape(79,70,40,130,70)
        self.shape(130,100,35,111,182)
        self.shape(181,70,39,130,79)
        self.shape(93,243,50,73,230)
        self.shape(153,243,50,73,231)
        gray=self.gray
        own=np.uint16(self.reg)
        own[:,:55]=2
        lab=np.uint8(self.reg)*3
        lab[:,:55]=1
        hint=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
        hint[self.reg]=[102,141,193]
        hint[12:72,9:41]=[233,122,56]
        records=[dict(person=1,key=1,material='cloth',pixels=int(self.reg.sum()),ab=[1,-15])]
        painted,kinds,mask,targets,veto,inner,_=arrange(
            gray,hint,lab,own,[dict(rect=self.bounds)],self.reg.astype('uint8'),records,
            dict(tones=self.swatches),lambda p,rect:self.frames)
        self.assertEqual([r['material'] for r in targets],['cloth','lining'])
        self.assertTrue(inner[121,145])
        self.assertTrue(veto[281,117])
        self.assertEqual(kinds[281,117],0)
        self.assertTrue(np.all(painted[281,117]==gray[281,117]))
        self.assertFalse((mask.astype(bool)&~self.reg).any())
        self.assertTrue(np.array_equal(hint[:,:55],painted[:,:55]))
        with self.assertRaises(ValueError):
            t.filter_hints(gray,hint,lab,veto|(own==2))

    def test_record_must_belong_to_that_person(self):
        self.shape(100,50,81,161,153)
        rec=dict(person=1,key=1,pixels=int(self.reg.sum()))
        with self.assertRaises(ValueError):
            arrange(self.gray,cv2.cvtColor(self.gray,cv2.COLOR_GRAY2RGB),self.reg.astype('uint8')*3,
                    np.zeros_like(self.gray),[dict(rect=self.bounds)],self.reg.astype('uint8'),
                    [rec],None,lambda p,rect:self.frames)


if __name__=='__main__':
    unittest.main()
