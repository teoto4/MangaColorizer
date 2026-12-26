"""Only supported, non-overlapping hair fragments can borrow pigment."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from mip import partial_hair as ph,palette_memory as pm,moss_light as ml


class Hair(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((112,130),149,'uint8')
        self.image = np.repeat(self.gray[:,:,None],3,axis=2)
        self.head = [37,38,86,75]
        self.rect = ph.crop_box(self.head,self.gray.shape)
        x,y,r,b = self.rect
        self.votes = np.zeros((4,b-y,r-x),'uint8')
        self.votes[:,38-y:75-y,37-x:86-x] = 3
        self.blank = np.zeros_like(self.gray)
        self.lock = np.zeros_like(self.blank,bool)
        self.refs = [dict(id=str(n),page='p'+str(n),light='day',pixels=1550,scatter=5.,
                          tone=151,pigment=[21,-8,-14]) for n in range(3)]
        self.memory = pm.Memory(4,tuple((r,None,{}) for r in self.refs))
        self.row = dict(id='patch',frame='f',head=self.head,id_candidates=self.refs)
        self.layout = dict(panels=[dict(id='f',rect=[0,0,124,111])])

    def test_inverse_crop(self):
        self.assertEqual(ph.crop_box([0,5,129,111],self.gray.shape),[0,0,130,112])
        gray = np.arange(self.gray.size,dtype='uint8').reshape(self.gray.shape)
        with patch.object(ph.semantic,'segment',side_effect=lambda net,tile:tile.copy()):
            rect,m = ph.parse(gray,self.head,None)
        self.assertEqual(rect,self.rect)
        self.assertEqual(m.shape[0],4)
        for mask in m:
            np.testing.assert_array_equal(mask,m[0])

    def test_weak_thread_is_not_a_strand(self):
        mask = np.zeros_like(self.lock)
        mask[39:76,37:86] = True
        mask[17:40,59:61] = True
        mask[17:40,68:70] = True
        x,y,_,_ = self.rect
        self.votes[0,17-y:40-y,59-x:61-x] = 3
        self.votes[:2,17-y:40-y,68-x:70-x] = 3
        ok = ph.supported(mask,self.head,self.rect,self.votes)
        self.assertTrue(ok[25,69] and ok[55,50])
        self.assertFalse(ok[25,60])

    def test_protect_panel_text_other_head_and_ink(self):
        self.layout.update(texts=[dict(rect=[41,40,49,47])])
        self.layout['panels'].append(dict(id='g',rect=[70,60,79,71]))
        self.lock[55,55] = True
        known = [dict(id='other',head=[40,50,48,60]),self.row]
        ok = ph.protect(np.ones_like(self.lock),self.row,self.layout,known,self.lock)
        self.assertTrue(ok[45,60])
        for a,b in [(40,42),(57,41),(62,71),(55,55),(55,125)]:
            self.assertFalse(ok[a,b])
        self.row['frame'] = 'gone'
        self.assertFalse(ph.protect(ok,self.row,self.layout,[],self.lock).any())

    def test_no_colour_in_skin_or_clothing(self):
        self.blank[39:43,:] = 10
        self.blank[61:68,:] = 1
        self.votes[0:2,45:49,:] = 1
        out = ph.strands(self.gray,self.image,self.blank,self.head,self.rect,self.votes)
        self.assertGreater(int(out.sum()),800)
        self.assertFalse(out[self.blank!=0].any())
        self.assertFalse(out[self.rect[1]+45,43])
        self.votes[1:] = 0
        self.assertFalse(ph.strands(self.gray,self.image,self.blank,self.head,self.rect,self.votes).any())

    def test_no_support_without_known_light_and_history(self):
        for l in (None,'night','unknown'):
            self.assertEqual(ph.sources(self.row,self.memory,{'f':l}),[])
        self.assertEqual(len(ph.sources(self.row,self.memory,{'f':'day'})),3)
        self.assertFalse(ph.sources(dict(self.row,id_candidates=self.refs[:2]),self.memory,{'f':'day'}))
        self.assertFalse(ph.sources(dict(self.row,id_candidates=[dict(q,page='x') for q in self.refs]),
                                    self.memory,{'f':'day'}))

    def test_one_way_and_immutable_mask(self):
        owner = self.blank.copy()
        claims = self.blank.copy()
        owner[:,63:65] = 2
        claims[55:60,:] = 1
        original = self.image.copy()
        self.lock[50:58,55:61] = True
        with patch.object(ph.st,'veto',return_value=np.zeros_like(self.gray,'f')):
            out,mask,log = ph.refine(self.gray,self.image,self.image,self.blank,self.lock,[],
                owner,claims,[self.row],self.memory,self.layout,{'f':'day'},parser=lambda r:(self.rect,self.votes))
        self.assertGreater(log['events'][0]['changed'],450)
        self.assertEqual(len(self.memory.samples),3)
        np.testing.assert_array_equal(self.image,original)
        np.testing.assert_array_equal(ml.luma(out),ml.luma(original))
        self.assertFalse(mask[(claims>0)|(owner>0)|self.lock].any())
        np.testing.assert_array_equal(out[mask==0],original[mask==0])

    def test_cancel(self):
        with self.assertRaises(InterruptedError):
            ph.parse(self.gray,self.head,None,lambda:True)


if __name__=='__main__':
    unittest.main()
