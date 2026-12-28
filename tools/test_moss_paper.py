"""Paired safeguards for ink, material control and reuse of the book planner."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
import cv2
from mip import cloth_paper as paper
import moss_book_flow as app


class BalloonTest(unittest.TestCase):
    def setUp(self):
        gray=np.full((304,426),192,'u1')
        cv2.ellipse(gray,(138,125),(57,70),0,0,360,0,-1)
        cv2.ellipse(gray,(138,125),(54,67),0,0,360,255,-1)
        self.blank=gray.copy()
        cv2.putText(gray,'AH?',(106,132),cv2.FONT_HERSHEY_DUPLEX,.8,0,2,cv2.LINE_AA)
        self.scan=gray
        host=np.zeros_like(gray)
        cv2.ellipse(host,(138,125),(58,71),0,0,360,1,-1)
        self.model=host>0
        self.paper,self.data=paper.printed(gray,self.model)
        self.rgb=np.repeat(gray[...,None],3,axis=2)
        self.blue=self.rgb.copy()
        self.blue[:,:,0]=(gray*.78).astype('u1')

    def test_require_ink_and_model_and_closed_outline(self):
        self.assertEqual(len(self.data),1)
        self.assertTrue(self.data[0]['paper'])
        self.assertFalse(self.paper[~self.model].any())
        self.assertTrue(self.paper[127,119])
        for source,guess in [(self.blank,self.model),(self.scan,~self.model),
                             (self.scan,np.roll(self.model,70,axis=1))]:
            self.assertFalse(paper.printed(source,guess)[0].any())
        open_scan=self.scan.copy()
        open_scan[120:126,:124]=255
        self.assertFalse(paper.printed(open_scan,self.model)[0].any())

    def test_screentone_is_not_plain_paper(self):
        scan=self.scan.copy()
        scan[::2,::2]=220
        mask,details=paper.printed(scan,self.model)
        self.assertFalse(any(t['paper'] for t in details))

    def test_hint_and_two_controls_change_in_lockstep(self):
        tags=self.model.astype('u1')*3
        labels=(self.paper>0).astype('u1')
        labels[122:133,207:218]=2
        labels[62:67,117:119]=2
        snapshot=labels.copy()
        specs=[dict(key=k,pixels=int((labels==k).sum()),track=k*2) for k in (1,2)]
        a,t,m,records,n=paper.exclude(self.scan,self.blue,tags,labels,specs,self.paper)
        area=self.paper>0
        self.assertTrue(np.all(a[area]==self.rgb[area]))
        self.assertTrue(np.all(a[~area]==self.blue[~area]))
        self.assertFalse(t[area].any() or m[area].any())
        self.assertGreater(n['hints'],500)
        self.assertEqual(len(records),1)
        self.assertEqual(records[0]['key'],2)
        self.assertEqual(records[0]['pixels'],int((m==2).sum()))
        self.assertEqual(records[0]['track'],4)
        np.testing.assert_array_equal(labels,snapshot)
        self.assertEqual(n['controls'],int(np.count_nonzero(labels!=m)))
        with self.assertRaises((ValueError,RuntimeError)):
            paper.exclude(self.scan,self.blue,tags,labels,specs[:1],self.paper)

    def test_restore_ink_only_on_registered_white_tinted_paper(self):
        src=self.blue.copy()
        col,mask,proof=paper.preserve(self.scan,src,self.paper,self.data)
        self.assertEqual(len(proof),1)
        self.assertTrue(np.all(col[mask]==self.rgb[mask]))
        self.assertTrue(np.all(col[~mask]==src[~mask]))
        self.assertFalse(mask[self.paper==0].any())
        np.testing.assert_array_equal(src,self.blue)
        for old in (col,self.rgb,np.roll(src,9,axis=0)):
            self.assertFalse(paper.preserve(self.scan,old,self.paper,self.data)[1].any())
        with patch.object(paper,'aligned',return_value=.80):
            self.assertFalse(paper.preserve(self.scan,src,self.paper,self.data)[1].any())

    def test_route_has_two_matching_names(self):
        self.assertTrue(app.routes_match('body','bounded'))
        self.assertTrue(app.routes_match('jacket','lined'))
        self.assertTrue(app.routes_match('clean-a01f0139cc-body','clean-a01f0139cc-bounded'))
        for p,q in (('clean-a01f0139cc-body','clean-a01f0139cd-bounded'),('jacket','bounded'),
                    ('body/../body','bounded'),('clean-invalid-body','clean-invalid-bounded'),
                    ('body','..'),('clean-a01f0139cc-jacket','lined')):
            self.assertFalse(app.routes_match(p,q))


if __name__=='__main__':
    unittest.main()
