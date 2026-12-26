"""Synthetic tests. Do not load manga, torch or personal data."""
from pathlib import Path
import tempfile
import unittest
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import surface_learning as sl, surface_maps as sm
from mip.runtime import digest


class Learning(unittest.TestCase):
    def setUp(self):
        y = np.array(sl.CLASSES)
        self.x = {k:np.eye(4,w,dtype='f') for k,w,_ in sl.streams()}
        self.head = sl.fit(self.x,y,np.int32([0,0,1,2]))
        self.blob = sl.serialize(self.head,y,'a'*64,'b'*64)

    def test_pixel_centers_and_clamped_edges(self):
        v = sl.sample(np.eye(4,dtype='f').reshape(2,2,4),[[0,0],[1,1],[2,2]],3,3)
        np.testing.assert_allclose(v,[[1,0,0,0],[.5]*4,[0,0,0,1]],atol=1e-6)

    def test_exact_classes(self):
        response = sum(self.x[k]@v for k,v in self.head.items())
        np.testing.assert_array_equal(response.argmax(1),np.arange(4))
        self.assertGreater(response[0,0],response[2,2])
        self.assertGreater(response[2,2],response[3,3])

    def test_invalid_labels(self):
        for marks in ([[0,0,0,0],[2,0,0,0]],[[1,1,2,0]],[[0,1,1,-1]],[[False,0,0,0]],[]):
            with self.assertRaises(ValueError):
                sl.check_marks(marks,2,2)
        with self.assertRaises(ValueError):
            sl.fit(self.x,[0,1,0,3],np.zeros(4,dtype=int))
        with self.assertRaises(ValueError):
            sl.fit(self.x,[0]*5000,np.zeros(5000,dtype=int))

    def test_immutable_versions(self):
        with tempfile.TemporaryDirectory() as t:
            r = Path(t)
            old = sl.install(r,self.blob,'b'*64,activate=True)
            blob = sl.serialize(self.head,sl.CLASSES,'c'*64,'b'*64)
            new = sl.install(r,blob,'b'*64)
            self.assertNotEqual(old,new)
            self.assertEqual(sl.active(r),old)
            sl.install(r,blob,'b'*64,activate=True)
            self.assertEqual(sl.active(r),new)
            sl.install(r,self.blob,'b'*64,activate=True)
            self.assertEqual(sl.active(r),old)
            self.assertEqual(sl.version_path(r,new).read_bytes(),blob)
            with self.assertRaises(ValueError):
                sl.version_path(r,'../old')
            with self.assertRaises(ValueError):
                sl.read_version(r,new,'c'*64)

    def test_invalid_profiles(self):
        for b in (self.blob[:-2],self.blob+b'x',b'PKxx',self.blob[:8]+b'xxxx'+self.blob[12:]):
            with self.assertRaises(ValueError):
                sl.deserialize(b,'b'*64)
        with self.assertRaises(ValueError):
            sl.deserialize(self.blob,'d'*64)

    def test_local_profiles_no_filenames(self):
        self.assertNotIn(b'input',self.blob)
        self.assertNotIn(b'Logs',self.blob)
        self.assertLess(len(self.blob),100000)

    def test_verify_field_and_source(self):
        with tempfile.TemporaryDirectory() as t:
            r = Path(t)
            file = r/'0.f32'
            raw = np.ones(4*(8*56+12*84),dtype='<f4')
            file.write_bytes(raw.tobytes())
            info = {'outputs':[dict(shapes=[[8,56],[12,84]],source='expected',sha256=digest(file))]}
            actual = sm.read_field(r,0,info,'expected')
            self.assertEqual(actual.shape,(12,84,4))
            np.testing.assert_allclose(actual,2.25)
            with self.assertRaises(ValueError):
                sm.read_field(r,0,info,'other')
            file.write_bytes(raw.tobytes()[:-1])
            with self.assertRaises(ValueError):
                sm.read_field(r,0,info,'expected')


class Gating(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((120,120),255,np.uint8)
        self.gray[12:110,12:110] = 155
        self.mask = np.zeros_like(self.gray)
        self.mask[30:50,30:50] = 12
        self.art = np.full((80,80,3),145,np.uint8)
        self.job = {'boxes':[[],[[58,64,78,91]]]}
        self.layout = dict(bodies=[dict(score=.85,rect=[0,0,95,115])],texts=[dict(rect=[10,20,20,50])])
        self.logits = np.zeros((12,12,4),dtype='f')
        self.logits[:,:,1] = 1

    def test_masks_and_locks(self):
        out,info = sm.revise(self.gray,self.mask,self.logits,self.layout,self.job,self.art)
        self.assertEqual(out[40,40],12)
        self.assertEqual(out[79,64],0)
        self.assertEqual(out[80,45],1)
        self.assertEqual(out[32,16],0)
        self.assertEqual(out[83,100],0)
        self.assertFalse(out[:11].any())
        self.assertGreater(info['added'],1000)
        self.assertEqual(info['added'],info['changed'])
        self.assertEqual(np.count_nonzero(self.mask),400)

    def test_weak_no_data(self):
        self.art.fill(255)
        self.gray.fill(248)
        out,info = sm.revise(self.gray,self.mask,self.logits,self.layout,self.job,self.art)
        self.assertEqual(info['changed'],0)
        np.testing.assert_array_equal(out,self.mask)

    def test_speckle(self):
        a = np.zeros_like(self.mask)
        b = a.copy()
        b[:8,:8] = 1
        b[20:40,20:40] = 3
        out = sm.graft(a,b,np.ones_like(a,dtype=bool))
        self.assertEqual(out[2,2],0)
        self.assertEqual(out[21,21],3)

    def test_prior_resists_low_margin(self):
        self.mask.fill(10)
        self.logits[:,:,1] = .45
        self.assertTrue(np.all(sm.votes(self.mask,self.logits)==10))
        self.logits[:,:,1] = .85
        self.assertTrue(np.all(sm.votes(self.mask,self.logits)==1))

    def test_bad_field(self):
        self.logits[0,0,0] = np.inf
        with self.assertRaises(ValueError):
            sm.revise(self.gray,self.mask,self.logits,self.layout,self.job,self.art)

    def test_cancel_before_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'Logs/job'
            with self.assertRaises(InterruptedError):
                sm.execute(root,folder,[],stop=lambda:True)
            self.assertFalse(folder.exists())


if __name__ == '__main__':
    unittest.main()
