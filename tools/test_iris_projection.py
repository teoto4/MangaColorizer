"""Private weights stay local. Samples here are procedural greyscale patterns."""
from pathlib import Path
import copy
import hashlib
import sys
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import iris_projection as ip, iris_regions as ir
from mip.runtime import digest, encode


MODEL = 'a'*64
SET = 'b'*64


def profile():
    return {k:np.full((n,768),.001,dtype='f') for k,n in ip.BLOCKS.items()}


def detector(n):
    v,u = np.mgrid[0:n,0:n]
    x,y = (u+.5)*200/n-.5,(v+.5)*200/n-.5
    return np.float32(np.exp(-((x-55)**2+(y-96)**2)/132)
                      +.84*np.exp(-((x-141)**2+(y-78)**2)/132))


class Profiles(unittest.TestCase):
    def test_roundtrip(self):
        w = profile()
        b = ip.serialize(w,SET,MODEL)
        heads,info = ip.deserialize(b,MODEL)
        self.assertEqual(info['corpus'],SET)
        for k,a in heads.items():
            np.testing.assert_array_equal(a,w[k])
            self.assertFalse(a.flags.writeable)
        self.assertEqual(b,ip.serialize(dict(reversed(list(heads.items()))),SET,MODEL))

    def test_rejects_bad_arrays_header_and_encoder(self):
        b = ip.serialize(profile(),SET,MODEL)
        for blob in (b[:-1],b+b'!',b[:8]+b'xxxx'+b[12:],b[:-1]+bytes([b[-1]^1]),b''):
            with self.assertRaises(ValueError):
                ip.deserialize(blob,MODEL)
        with self.assertRaises(ValueError):
            ip.deserialize(b,'3'*64)
        for a in [np.zeros((2,767)),np.full((2,768),np.nan),np.full((2,768),1e5)]:
            with self.assertRaises(ValueError):
                ip.serialize({**profile(),'face32':a},SET,MODEL)

    def test_immutable_install_pointer_and_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(ip.active(root))
            blob = ip.serialize(profile(),SET,MODEL)
            rev = ip.install(root,blob,MODEL)
            self.assertEqual(rev,hashlib.sha256(blob).hexdigest())
            self.assertIsNone(ip.active(root))
            v2 = ip.install(root,ip.serialize(profile(),'f'*64,MODEL),MODEL,activate=True)
            self.assertEqual(ip.active(root),v2)
            self.assertEqual(ip.install(root,blob,MODEL,activate=True),rev)
            self.assertEqual(ip.active(root),rev)
            self.assertEqual(ip.read_version(root,v2,MODEL)[1]['corpus'],'f'*64)
            for bad in ['../bad',None,'X'*64,'b'*63]:
                with self.assertRaises(ValueError):
                    ip.version_path(root,bad)
            ip.version_path(root,rev).write_bytes(b'changed')
            with self.assertRaises(ValueError):
                ip.install(root,blob,MODEL,activate=True)


class Recovery(unittest.TestCase):
    def test_backup_cannot_replace_or_repair_existing_data(self):
        sys.path.insert(0,str(ROOT/'tools'))
        try:
            import eye_profile as ep
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rev = ip.install(root,ip.serialize(profile(),SET,MODEL),MODEL)
            dest = ep.backup(root,rev,MODEL)
            self.assertEqual(dest,ep.backup(root,rev,MODEL))
            another = root/'other'
            target = ep.archive(another,rev)
            target.parent.mkdir(parents=True)
            target.write_bytes(dest.read_bytes())
            self.assertEqual(ep.recover(another,rev,MODEL),rev)
            self.assertIsNone(ip.active(another))
            self.assertEqual(ep.recover(another,rev,MODEL,True),rev)
            self.assertEqual(ip.active(another),rev)
            target.write_bytes(b'old')
            with self.assertRaises(ValueError):
                ep.backup(another,rev,MODEL)
            with self.assertRaises(ValueError):
                ep.recover(another,rev,MODEL)
            self.assertEqual(target.read_bytes(),b'old')


class Geometry(unittest.TestCase):
    def test_studio_resampling_matches_opencv(self):
        field = np.random.default_rng(815).normal(size=(44,44)).astype('f')
        for n in ip.FACE:
            f = field[:n,:n]
            ref = cv2.resize(f,(200,200),interpolation=cv2.INTER_CUBIC)
            np.testing.assert_allclose(ip.resize(f),ref,atol=3e-5,rtol=0)
        np.testing.assert_allclose(ip._smooth(ref),cv2.GaussianBlur(ref,(0,0),2),atol=3e-6)

    def test_disjoint_peaks_and_abstention(self):
        spots = ip.centres(detector(32),detector(44))
        self.assertEqual(len(spots),2)
        np.testing.assert_allclose(np.array(spots)[:,:2],[[55,96],[141,78]],atol=.8)
        self.assertEqual(ip.centres(detector(32)*0,detector(44)*0),[])

    def test_frozen_layers_on_monochrome_face_and_patch(self):
        calls = []
        def extract(x,side,layers):
            self.assertEqual(x.shape,(1,3,14*side,14*side))
            calls.append((side,layers))
            field = detector(side)
            return np.broadcast_to(field[None,:,:,None],(len(layers),side,side,768))
        result = list(ip.locate(Image.new('L',(240,241)),profile(),extract))
        self.assertEqual(len(result),2)
        self.assertEqual(calls,[(32,(9,11)),(44,(9,11))]+[(24,(6,9,11))]*4)
        self.assertEqual(result[0][1].shape,(3,24,24))
        with self.assertRaises(ValueError):
            list(ip.locate(Image.new('RGB',(140,145)),profile(),extract))

    def test_aperture_cannot_replace_the_iris(self):
        r = dict(peak=.9,x=67.,y=84.,rect=[-42,-50,154,150])
        fields = np.ones((3,24,24),'f')
        self.assertIsNone(ir.regions(dict(r,peak=.419),fields))
        result = ir.regions(r,fields)
        self.assertTrue(result[0].any())
        self.assertTrue(result[1].any())
        y,x = ir.native(r,result,(40,21))[0]
        self.assertTrue(0<=y.start<y.stop<=40 and 0<=x.start<x.stop<=21)
        fields[-1] = 0
        self.assertFalse(ir.regions(r,fields)[1].any())
        fields[0] = 0
        self.assertIsNone(ir.regions(r,fields))

    def test_tiny_faces_and_outside(self):
        self.assertIsNone(ip.face_box([1,1,39,39],200,200))
        self.assertEqual(ip.face_box([0,0,100,100],200,200),[-8,-8,108,108])
        for r in [[-1,0,100,100],[0,0,0,100],[True,1,100,100],[0,0,201,101],None]:
            with self.assertRaises(ValueError):
                ip.face_box(r,200,200)



class Handoff(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root/'Logs/job'
        self.folder.mkdir(parents=True)
        (self.root/'engine').mkdir()
        script = self.root/'engine/studio_iris.py'
        script.write_bytes(b'stub')
        self.image = self.root/'Logs/input.png'
        Image.new('L',(200,200)).save(self.image)
        self.faces = [dict(id='x',face=[30,25,170,175])]
        sample = ir.sample(self.root,self.image,(200,200),self.faces)
        revision = ip.install(self.root,ip.serialize(profile(),SET,MODEL),MODEL)
        self.request = dict(samples=[sample],revision=revision,device='cpu')
        task = self.folder/'task.json'
        task.write_bytes(encode(self.request).encode())
        self.fields = self.folder/'maps.f32'
        self.fields.write_bytes(np.zeros((1,3,ip.SIZE,ip.SIZE),'<f4').tobytes())
        row = dict(id='x',index=0,page=0,x=67.,y=84.,rect=ip.face_box(self.faces[0]['face'],200,200),peak=.72)
        self.meta = dict(input=digest(task),version=ip.VERSION,protocol=ip.protocol(),worker=digest(script),
                         code=digest(Path(ip.__file__)),profile=revision,device='cpu',faces=1,
                         model=MODEL,corpus=SET,fields=digest(self.fields),sites=[row])

    def read(self,meta):
        (self.folder/'result.json').write_text(encode(meta),'utf8')
        return ir.read(self.root,self.folder,self.request)

    def test_worker_binding(self):
        report,maps = self.read(self.meta)
        self.assertEqual(report,self.meta)
        self.assertEqual(maps.shape,(1,3,24,24))
        for key in ('model','code','profile','worker','input','fields','corpus'):
            with self.assertRaises(ValueError):
                self.read(dict(self.meta,**{key:'d'*64}))
        for key,v in [('id','y'),('page',-1),('index',True),('peak',1e7),('x',1.),('rect',[])]:
            meta = copy.deepcopy(self.meta)
            meta['sites'][0][key] = v
            with self.assertRaises(ValueError):
                self.read(meta)
        self.image.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.read(self.meta)

    def test_truncated_and_non_finite(self):
        b = self.fields.read_bytes()
        for d in [b[:-1],b+b'!',np.full((1,3,24,24),np.nan,dtype='<f4').tobytes()]:
            self.fields.write_bytes(d)
            with self.assertRaises(ValueError):
                self.read(dict(self.meta,fields=digest(self.fields)))

    def test_validation_and_stop_before_launch(self):
        row = self.request['samples'][0]
        self.assertEqual(ip.validate([row]),1)
        self.assertIsNone(ir.sample(self.root,self.image,(200,200),[]))
        for samples in ([],[row]*65,[dict(row,faces=[])],[dict(row,faces=self.faces*2)]):
            with self.assertRaises(ValueError):
                ip.validate(samples)
        new = self.root/'Logs/stop'
        with self.assertRaises(InterruptedError):
            ir.execute(self.root,new,[row],self.request['revision'],stop=lambda:True)
        self.assertFalse(new.exists())


if __name__=='__main__':
    unittest.main()
