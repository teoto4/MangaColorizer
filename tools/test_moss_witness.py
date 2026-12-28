"""Second, dual-reader path and post-change recognition checks."""
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
import cv2
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'engine'),str(Path(__file__).resolve().parent)]
from mip import cloth_lettering as ink
import moss_letter_proof as proof


def word():
    scan=np.full((125,240),255,np.uint8)
    cv2.putText(scan,'MOSS',(16,55),cv2.FONT_HERSHEY_SIMPLEX,.82,8,2,cv2.LINE_AA)
    l,t,w,h=cv2.boundingRect((scan<180).astype(np.uint8))
    soft=(42+scan.astype('f')*.82).astype('uint8')
    return scan,np.dstack([soft,soft,soft]),[l,t,l+w,t+h]


class Witness(unittest.TestCase):
    def setUp(self):
        self.s,self.c,self.box=word()

    def test_edit_only_original_print(self):
        s,c=self.s,self.c
        original=c.copy()
        p,m,stats=ink.restore_witnessed(s,c,[(self.box,False)])
        self.assertEqual(stats['accepted'],1,stats)
        self.assertGreater(m.sum(),200)
        np.testing.assert_array_equal(c,original)
        np.testing.assert_array_equal(m,np.any(c!=p,2))
        self.assertTrue((p[m]==s[m,None]).all())
        self.assertFalse(m[67:].any())

    def test_fail_closed(self):
        for img in (np.roll(self.c,1,1),np.roll(self.c,3,0),255-self.c):
            with self.subTest():
                out,m,_=ink.restore_witnessed(self.s,img,[(self.box,True)])
                self.assertFalse(m.any())
                np.testing.assert_array_equal(img,out)
        for box in ([-1,0,50,5],[1,1,20,np.nan],[0,9,47,45],[8,0,0,0]):
            self.assertFalse(ink.restore_witnessed(self.s,self.c,[(box,True)])[1].any())
        with self.assertRaises(ValueError):
            ink.restore_witnessed(self.s,self.c,[(self.box,'yes')])

    def test_no_colour_or_extra_print(self):
        l,t,r,b=self.box
        for rgb in ([0,0,0],[90,155,234]):
            c=self.c.copy()
            c[t:t+5,l+7:l+11]=rgb
            self.assertFalse(ink.restore_witnessed(self.s,c,[(self.box,True)])[1].any())

    def test_missing_diacritic_needs_both_recognisers(self):
        l,t,r,b=self.box
        s=self.s.copy()
        s[t-4:t-2,l+1:l+3]=0
        box=[l,t-4,r,b]
        self.assertFalse(ink.restore_witnessed(s,self.c,[(box,False)])[1].any())
        result,active,stats=ink.restore_witnessed(s,self.c,[(box,True)])
        self.assertEqual(stats['accepted'],1,stats)
        self.assertTrue(active[t-4:t-2,l+1:l+3].all())
        self.assertTrue((result[t-4:t-2,l+1:l+3]==0).all())

    @unittest.skipUnless(sys.platform=='win32','local Windows reader only')
    def test_recover_other_words_when_one_regresses(self):
        from mip import reader_system as system
        s,c,box=word()
        box2=[v if k%2==0 else v+s.shape[0] for k,v in enumerate(box)]
        src=np.concatenate([s,s])
        image=np.concatenate([c,c])
        evidence={'lines':[{'words':[{'text':'ДОМ','box':r} for r in (box,box2)]}]}
        values=iter(['ДОМ','ДОМ','ДОМ','ДАМ','ДАМ','ДОМ','ДОМ'])
        class Reader:
            def predict(self,*_,**__):
                return dict(text=next(values),ctc_mean=.98)
        with patch.object(system,'recognize',return_value=evidence):
            out,changed,stats=proof.assess(Reader(),src,image)
        self.assertEqual((stats['verified'],stats['before'],stats['after']),(2,1,2))
        self.assertEqual(len(stats['reverted']),1)
        self.assertFalse(stats['rollback'])
        np.testing.assert_array_equal(out[:len(s)],c)
        self.assertTrue(changed[len(s):].any())
        self.assertNotIn('ДОМ',str(stats))


if __name__=='__main__':
    unittest.main()
