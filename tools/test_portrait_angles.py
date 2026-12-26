"""Rotation and duplicate handling for partially seen original heads."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from mip import portrait_angles as pa, portrait_support as ps


def box(side=736,turn=0,score=.76,x=5):
    return dict(rect=[x,7,x+40,67],score=score,turn=turn,side=side)


def view(score=.61,head=.68,side=736,turn=1):
    return dict(face=[21,16,63,64],head=[14,5,70,69],vertical=.58,face_score=score,
                head_score=head,turn=turn,side=side)


class Angles(unittest.TestCase):
    def test_inverse(self):
        image = np.zeros((58,74),bool)
        image[1:21,4:36] = True
        for turn in range(4):
            yy,xx = np.where(np.rot90(image,turn))
            b = [xx.min(),yy.min(),xx.max()+1,yy.max()+1]
            self.assertEqual(pa.inverse(b,turn,74,58),[4,1,36,21])
        with self.assertRaises(ValueError):
            pa.inverse([4,1,36,21],4,74,58)

    def test_unpaired_head_needs_distinct_tests(self):
        self.assertEqual(pa.head_only([box()]*8,[],[],'p'),[])
        self.assertEqual(pa.head_only([box(turn=i,score=.52) for i in range(4)],[],[],'p'),[])
        self.assertEqual(pa.head_only([box(turn=i,score=.72 if i<2 else .33)
                                       for i in range(4)],[],[],'p'),[])

    def test_no_fake_face_or_identity(self):
        props = [box(turn=i) for i in range(4)]
        found = pa.head_only(props,[],[dict(id='p1',rect=[0,0,85,84])],'scan')
        self.assertEqual(len(found),1)
        self.assertNotIn('face',found[0])
        self.assertFalse(found[0]['transfer'])
        self.assertEqual(found[0]['frame'],'p1')
        self.assertEqual(pa.head_only(props,found,[],'scan'),[])

    def test_vote(self):
        self.assertEqual(pa.consolidate([view()]*3,[],[],'p'),[])
        a,b = view(),view(side=1056,turn=3)
        rows = pa.consolidate([a,b],[],[],'p')
        self.assertEqual(len(rows),1)
        self.assertFalse(rows[0]['transfer'])
        self.assertEqual(rows[0]['votes'],2)
        self.assertEqual(pa.consolidate([a,b],rows,[],'p'),[])
        self.assertEqual(len(pa.consolidate([view(score=.73,head=.56)],[],[],'p')),1)

    def test_partial_needs_independent_witnesses(self):
        support = [dict(id=str(n),page=str(n%2),cost=.055+.005*n,group=1) for n in range(3)]
        self.assertEqual(ps.decide(support),support)
        self.assertFalse(ps.decide(support[:2]))
        self.assertFalse(ps.decide([dict(r,page='one') for r in support]))
        self.assertFalse(ps.decide(support[:2]+support[:1]))
        self.assertFalse(ps.decide(support+[dict(support[0],group=2,cost=.060)]))
        self.assertFalse(ps.decide([dict(r,cost=.073) for r in support]))
        self.assertFalse(ps.decide([]))

    def test_same_panel_never_votes(self):
        f = np.ones((4,768),'f')
        p = dict(id='test',head=[50,50,80,80],page='a',frame='here')
        samples = [(dict(id=str(i),head=[1,1,44,44],page='a',face_score=.87,head_score=.8,
                         frame='here' if i==1 else 'prev'),f,{}) for i in range(3)]
        with patch.object(ps.pc,'affinity',return_value=np.zeros((4,7,7),'f')):
            choices = ps.candidates(samples,(p,f,[{}]*4),[[0,1,2]])
        self.assertEqual([x['id'] for x in choices],['0','2'])
        self.assertFalse(ps.decide(choices))

    def test_empty_and_cancel(self):
        g = np.zeros((200,150),'uint8')
        self.assertEqual(pa.survey(None,g,[],'p',{},[{}]*24),([],[]))
        with patch.object(pa.back,'weights',return_value=dict(face='a',head='b')), \
                patch.object(pa.pc,'detector',return_value=None):
            with self.assertRaises(InterruptedError):
                pa.survey(None,g,[],'p',{},[],stop=lambda:True)


if __name__=='__main__':
    unittest.main()
