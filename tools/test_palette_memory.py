"""One-way colour memory, boundaries and exact luminance. No model files."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from mip import palette_memory as pm, surface_tint as st, moss_light as ml


def row(i, **overrides):
    record = dict(id=str(i), page='p', offset=5, frame='panel-'+str(i), head=[15,14,54,49],
                  face=[20,25,48,45], head_score=.9,face_score=.87,pixels=1300,tone=126,
                  light='day',scatter=3.,pigment=[18,0,-13],
                  observed={'hair':dict(tint=[2,2,-1],tone=124,pixels=460)})
    return {**record,**overrides}


def cloth(n):
    return {'cloth':dict(tint=[16,0,-9] if n>1000 else [-4,0,9],tone=184,pixels=n,
                         scatter=4.,strength=197)}


def decisions(rows,split=0,signals=None):
    return list(pm.plan(rows,len(rows)-1,list(range(len(rows))),split,signals or [{} for _ in rows]))


class Rules(unittest.TestCase):
    def test_requires_two_separate_raw_measurements(self):
        self.assertFalse(decisions([row(0),row(1)]))
        kind,ids,c,_ = decisions([row(i) for i in range(3)])[0]
        self.assertEqual((kind,ids),('hair',[0,1]))
        np.testing.assert_array_equal(c,[18,0,-13])

    def test_limits(self):
        for invalid in [dict(tone=179),dict(scatter=25.),dict(pigment=None),dict(light='night'),
                        dict(pixels=980),dict(face_score=.12),dict(offset=-25),
                        dict(pigment=[90,-31,30])]:
            self.assertFalse(decisions([row(0,**invalid),row(1),row(2)]),invalid)

    def test_same_unknown_light_only_on_one_page(self):
        base = [row(i,light=None) for i in range(3)]
        self.assertTrue(decisions(base))
        base[0]['page'] = 'q'
        self.assertFalse(decisions(base,1))

    def test_no_outfit_change_across_pages(self):
        rows = [row(i,observed=cloth(n)) for i,n in enumerate([1900,400,700])]
        traits = [dict(shirt=.8)]*3
        self.assertEqual(decisions(rows,0,traits)[0][0],'cloth')
        self.assertFalse(decisions(rows,1,traits))
        self.assertFalse(decisions(rows,0,traits[:2]+[dict(dress=.9)]))
        rows[0]['observed']['cloth']['strength'] = 164
        self.assertFalse(decisions(rows,0,traits))

    def test_duplicate_and_foreign(self):
        with self.assertRaises(ValueError):
            pm._records(pm.Memory(),'p',[row(0)]*2,[0]*2,[{}]*2)
        with self.assertRaises(ValueError):
            pm._records(pm.Memory(),'q',[row(0)],[0],[{}])

    def test_evict_complete_page(self):
        history = pm.Memory(5,tuple((row(i,offset=1 if i<9 else 2,page='q'),None,{}) for i in range(96)))
        samples,n = pm._records(history,'p',[row(120)],[None],[{}])
        self.assertEqual((len(samples),n),(88,87))
        self.assertTrue(all(r['offset']>1 for r,v,t in samples))

    def test_no_reentry_or_feedback(self):
        history = pm.Memory(5,((row(0),None,{}),))
        samples,n = pm._records(history,'p',[row(1)],[None],[{}])
        new = pm._publish(history,samples)
        self.assertEqual((n,len(new.samples)),(0,1))
        self.assertNotIn('observed',new.samples[0][0])
        self.assertEqual(new.samples[0][0]['pigment'],row(1)['pigment'])


class Chroma(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((154,204),153,'uint8')
        self.original = cv2.cvtColor(self.gray,cv2.COLOR_GRAY2RGB)
        self.mask = np.zeros_like(self.gray,bool)
        self.mask[20:77,9:91] = True
        self.none = np.zeros_like(self.gray,bool)
        self.center = np.float32([26,0,-13])

    def test_luma_gamut_and_overflow(self):
        rng = np.random.default_rng(42)
        image = rng.integers(0,256,self.original.shape,'uint8')
        initial = image.copy()
        y = ml.luma(image)
        changed = st.transport(image,y,self.mask,rng.normal(0,240,(self.mask.sum(),3)).astype('f'))
        self.assertGreater(changed,3000)
        np.testing.assert_array_equal(image[~self.mask],initial[~self.mask])
        np.testing.assert_array_equal(ml.luma(image),y)

    def test_face_and_protected_lines(self):
        a = self.original.copy()
        protect,shield = self.none.copy(),self.none.astype('f')
        protect[:,12:26] = True
        shield[31:46] = 1.
        saved = self.mask & (shield.astype(bool)|protect)
        result = st.apply(self.gray,a.copy(),a,ml.luma(a),self.mask,protect,shield,
                          'hair',self.center,np.zeros(3,'f'),.95,39)
        self.assertGreater(result['changed'],60)
        np.testing.assert_array_equal(a[saved],self.original[saved])
        np.testing.assert_array_equal(ml.luma(a),self.gray)

    def test_ownership_veto(self):
        parts = np.full_like(self.gray,3)
        owners = np.full_like(parts,2)
        claims = np.ones_like(parts)
        masks = st.masks(self.gray,parts,claims,owners,owners,row(1),1)
        self.assertFalse(any(m.any() for m in masks.values()))
        parts[:] = 10
        owners[:] = 1
        self.assertFalse(st.masks(self.gray,parts,claims,owners,owners,row(1),1)['cloth'].any())
        safe = st.masks(self.gray,parts,claims,owners,owners*153,row(1),1)['cloth']
        self.assertTrue(safe[50,32])
        self.assertFalse(safe[15,32])
        self.assertFalse(safe[50,172])

    def test_flat_background(self):
        thin = self.none.copy()
        thin[44:49,15:139] = True
        flat = st.veto(self.gray,self.original,thin,64)
        self.assertGreater(float(flat[thin].mean()),.7)
        self.assertEqual(np.count_nonzero(st.veto(self.gray,self.original,self.none,64)),0)
        with self.assertRaises(InterruptedError):
            st.veto(self.gray,self.original,thin,64,lambda:True)

    def test_transfer_is_immutable(self):
        tags = [row(0,head=[91,14,130,49],pixels=9000),
                row(1,head=[142,14,181,49],pixels=9000),row(2)]
        for t in tags:
            t.pop('observed')
        m = self.mask.astype('uint8')*3
        owners = self.mask.astype('uint8')*3
        expected = self.original.copy()
        with patch.object(pm.pc,'affinity',return_value=np.zeros((4,3,3),'f')):
            image,report,mem = pm.transfer(self.gray,self.original,self.original,self.none,'p',tags,
                    owners,m,owners,owners*70,np.ones((3,4,8),'f'),[{}]*3,pm.Memory())
        self.assertEqual(len(report['events']),1)
        self.assertEqual(report['events'][0]['index'],3)
        self.assertEqual(mem.offset,1)
        self.assertGreater(np.count_nonzero(image!=expected),100)
        self.assertFalse(any('observed' in t for t in tags))
        np.testing.assert_array_equal(self.original,expected)
        np.testing.assert_array_equal(ml.luma(image),self.gray)


if __name__=='__main__':
    unittest.main()
