"""Colour reference proofs without external requests or model inference."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import peer_color as pc
import book_quality as q
from mip import quality_patch as qp


class Adjacent(unittest.TestCase):
    def setUp(self):
        obs=dict(owner='Drew',kind='body',part='skin',timeline='now',tone='peach',panel=1,
                 state='visible',at='wrist',evidence='open hand')
        self.obj=dict(obs,kind='prop',part='enamel',tone='red',at='ring',evidence='inset')
        self.this=dict(scan=dict(book='Test',position=1),context=dict(synopsis='walk',observations=[obs]))
        self.peer=dict(scan=dict(book='Test',position=2),context=dict(synopsis='run',observations=[self.obj]))
        self.note=dict(panel=1,owner='Drew',part='enamel',kind='object',color='#aa1122',issue='wrong_tone',
                       certainty='high',target='red',evidence='ring',view='both',sample_2d=[],
                       point_2d=[500,500],bbox_2d=[430,430,570,570])
        self.gray=np.full((256,256),162,'uint8')
        self.guard=np.zeros((256,256),bool)
        self.rgb=np.full((256,256,3),(170,17,34),'uint8')
        self.reply=dict(status='ok',reason='ring',match='same',light='compatible',point_2d=[600,600])
        self.temp=self.enterContext(TemporaryDirectory())

    def lookup(self):
        def read(p):
            self.assertEqual(p,self.peer)
            return self.gray,dict(Original=self.rgb,Remake=self.rgb),self.guard,self.guard
        with patch.object(pc.ai,'ask',return_value=self.reply):
            return pc.compare(self.this,[self.peer],self.note,self.gray,read,'codex',Path(self.temp))

    def test_only_exact_identity_and_timeline(self):
        for path,value in [('scan.position',4),('scan.book','Other'),('owner','Other'),('timeline','then'),
                           ('part','metal'),('kind','garment'),('state','removed')]:
            peer=copy.deepcopy(self.peer)
            if path.startswith('scan.'):
                peer['scan'][path.split('.')[1]]=value
            else:
                peer['context']['observations'][0][path]=value
            with self.assertRaises(ValueError):
                pc.match(self.this,[peer],self.note)
        self.note['kind']='clothing'
        self.obj['kind']='garment'
        self.obj['state']='worn'
        with self.assertRaises(ValueError):
            self.lookup()

    def test_different_lighting_rejected(self):
        self.reply['light']='different'
        with self.assertRaises(ValueError):
            self.lookup()

    def test_scene_object_needs_the_same_verified_location(self):
        self.note['owner']='scene'
        self.obj.update(owner='scene',location='workshop',place_evidence='tile wall')
        with self.assertRaises(ValueError):
            self.lookup()
        target=dict(self.obj,location='kitchen')
        self.this['context']['observations'].append(target)
        with self.assertRaises(ValueError):
            self.lookup()
        target['location']='workshop'
        self.assertEqual(self.lookup()['number'],3)
        target['place_evidence']=''
        with self.assertRaises(ValueError):
            self.lookup()

    def test_hue_and_mask_checks(self):
        answer=self.lookup()
        self.assertEqual(answer['number'],3)
        self.assertEqual(answer['measured'],'#AA1122')
        self.assertFalse(q.consistent(self.note,self.this,dict(pages=[]),peer=answer))
        self.guard[:]=True
        with self.assertRaises(ValueError):
            self.lookup()
        self.guard[:]=False
        self.rgb[:]=(9,28,186)
        with self.assertRaises(ValueError):
            self.lookup()

    def test_tinted_inset_preserves_luminance_border_and_type(self):
        ref=self.lookup()
        data=np.full_like(self.rgb,204)
        data[115:141,115:141]=(22,44,126)
        self.gray[116:136,116:136]=8
        self.guard[116:120,116:120]=True
        def segment(image,point,box):
            mask=np.zeros(image.shape[:2],bool)
            l,t,r,b=box
            mask[t:b,l:r]=True
            return mask,dict(score=.91,agreement=.84)
        after,mask,proof=qp.propose('Original',data,self.gray,self.guard,self.note,segment,peer=ref)
        self.assertEqual(proof['basis'],'adjacent')
        self.assertFalse((mask & self.guard).any())
        self.assertTrue(mask[128,128])
        self.assertFalse(mask[111,112])
        y=lambda x:cv2.cvtColor(x.astype('f'),cv2.COLOR_RGB2GRAY)
        self.assertLess(float(np.max(abs(y(after)-y(data)))),1)


if __name__=='__main__':
    unittest.main()
