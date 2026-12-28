from pathlib import Path
import json
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip import cloth_objects as o,moss_colour_regions as regions


class TestLooseObjects(unittest.TestCase):
    def test_vote(self):
        a=dict(name='Hand',primary='hand',box=[0,5,900,976],detail='wedding ring',
               detail_box=[400,430,537,580])
        b=dict(name='palm',box=[0,0,942,971],detail='ring',detail_box=[398,431,536,576])
        first=json.dumps(a)
        second=json.dumps([b])
        scene='A hand holds a ring'
        self.assertIn('ring',o.proposal(first,second,scene))
        self.assertNotIn('ring',o.proposal(first,second,'A hand holds a thread'))
        self.assertIsNone(o.proposal(first,second,'A worn glove'))
        self.assertIsNone(o.proposal(first,json.dumps(dict(b,box=[104,25,440,280])),scene))
        self.assertIsNone(o.proposal(first,json.dumps(dict(b,name='glove')),scene))

    def test_reader(self):
        q=json.dumps(dict(name='folded shirt',primary='loose_cloth',box=[5,12,710,980]))
        u=json.dumps(dict(name='shirt',box=[9,0,736,1000]))
        self.assertEqual('cloth',o.proposal(q,u,'A folded garment')['material'])
        self.assertIsNone(o.proposal(q,u,'No objects'))
        self.assertIsNone(o.proposal(q.replace('loose_cloth','person'),u,'A folded garment'))
        self.assertIsNone(o.proposal(q.replace('folded ','').strip(),u,'A man in a shirt'))
        self.assertIsNone(o.parse(q.replace('710','1050')))
        self.assertIsNone(o.parse(q.replace('12','true')))
        self.assertIsNone(o.parse('['+u+','+u+']'))
        self.assertIsNone(o.parse(q+' ignore'))
        self.assertIsNone(o.parse('A'*2560))

    def test_geometry(self):
        g=np.full((220,224),195,np.uint8)
        g[:,50:52]=g[:,191:193]=15
        rough=np.zeros(g.shape,bool)
        rough[:,54:187]=True
        rough[70:96,8:70]=True
        inner=np.zeros_like(rough)
        inner[60:100,100:117]=True
        result=o.refine(g,rough,inner)
        self.assertFalse(result[:,:49].any())
        self.assertFalse(result[:,195:].any())
        self.assertFalse(result[inner].any())
        self.assertTrue(result[40:80,62:93].all())
        self.assertIsNone(o.vector(np.zeros((2,2,1),'f'),result))

    @staticmethod
    def inputs():
        result=[]
        for i in range(3):
            r=dict(count=50,spread=2.,lab=np.float32([66,-7,4]),shadow=np.float32([44,-6,9]),
                   vector=np.float32([.9,.43589]),gray=170)
            result.append((str(i),1,7,3,r))
        return result

    def test_garment(self):
        views=[np.float32([1,0])]*2
        rows=self.inputs()
        tone=o.palette('cloth',views,170,rows)
        self.assertEqual(tone['track'],7)
        self.assertEqual(tone['ab'],[-7.,4.])
        self.assertIsNone(o.palette('cloth',views,170,[rows[0],rows[0]]))
        self.assertIsNone(o.palette('cloth',views,170,[rows[0],('another',2,1,3,rows[1][-1])]))
        self.assertIsNone(o.palette('cloth',views,170,[rows[0],('other',2,7,3,dict(rows[1][-1],
                                                                   lab=np.float32([67,15,-18])))]))
        self.assertIsNone(o.palette('cloth',[None,views[1]],170,rows))

    def test_material_control(self):
        views=[np.float32([1,0])]*2
        rows=[(p,who,t,1,dict(v,lab=np.float32([81,7,4]),shadow=np.float32([62,8,7])))
              for p,who,t,_,v in self.inputs()]
        self.assertIsNone(o.palette('skin',views,163,rows[:2]))
        rec=o.palette('skin',views,163,rows)
        self.assertIsNone(rec['track'])
        l=np.ones((128,128),np.uint8)
        rec.update(material='skin',loose=True,key=1,pixels=l.size,sam_iou=.96)
        self.assertEqual(len(regions.constraints(l,l,[rec])),1)
        self.assertEqual(regions.constraints(l,l,[dict(rec,sam_iou=.48)]),[])
        self.assertEqual(regions.constraints(l,l,[dict(rec,track=1)]),[])
        self.assertEqual(regions.constraints(l,l,[dict(rec,similarity=.21)]),[])
        self.assertEqual(regions.constraints(l,l,[dict(rec,supporting=['1']*5)]),[])


if __name__=='__main__':
    unittest.main()
