"""Verify topology and human decisions without weights or user images."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))
import editor
from mip import anatomy, panel_structure as p, understanding as u


class UnderstandingTest(unittest.TestCase):
    def test_scoped_panel_recovery(self):
        mono=np.full((1000,700),150,'uint8')
        summary=[((300,5,699,480),.9,0),((40,10,310,480),.9,0),
                 ((160,500,630,600),.40,0),((50,610,690,990),.33,0)]
        lower=[((24,270,650,650),.42,0)]
        edges=[(90,595,699,621)]
        def detector(gray,_):
            return iter(summary if len(gray)==1000 else lower)
        with patch.object(p,'detections',side_effect=detector),patch.object(p,'lines',return_value=edges):
            result=p.recover(mono,session=object())
        self.assertEqual([x['method'] for x in result],
                         ['detector','detector','thin-strip','open-lower-row'])
        self.assertEqual([x['reading_order'] for x in p.identify('source',result)],[1,2,3,4])
        self.assertIsNone(u.panel_index([301,20,309,42],p.identify('source',result)))

    def test_confirmation_drives_fix_and_rejects_stale_input(self):
        labels=np.zeros((100,100),'uint16')
        labels[10:30,10:30]=1
        panel=dict(id='p1',reading_order=1)
        region=dict(id='r1',panel='p1',label=1,material='skin',owner=None,pixels=400)
        first=dict(id='a1',panel='p1',face=[3,3,9,9],guide_key='C1')
        second=dict(id='a2',panel='p2',face=[60,60,78,78],guide_key='C2')
        graph=dict(regions=[region],panels=[panel],appearances=[first,second])
        actor=dict(card={'key':'C1','skin':'кремовая'},face=first['face'],rect=[3,3,9,9])
        job=dict(source_hash='page',understanding={'work':'work','revision':1},
                 chapter={'guide':{'cast':[actor]}})
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            job['_understanding']=u.decisions(root,job,graph),labels
            self.assertIsNone(anatomy.owner(job,(15,15),[0,0,100,100]))
            with self.assertRaises(ValueError):
                u.owner_decision(root,job,graph,'r1','a2',0)
            self.assertEqual(u.owner_decision(root,job,graph,'r1','a1',0),1)
            job['_understanding']=u.decisions(root,job,graph),labels
            self.assertEqual(anatomy.owner(job,(15,15),[0,0,100,100]),actor)
            mapped,names,details=editor.graph_mapping(*job['_understanding'])
            self.assertEqual(mapped[15,15],1)
            self.assertIn('C1',names[1])
            self.assertEqual(details[1]['revision'],1)
            with self.assertRaises(ValueError):
                u.owner_decision(root,job,graph,'r1',None,0)
            u.owner_decision(root,job,graph,'r1',None,1)
            job['_understanding']=u.decisions(root,job,graph),labels
            self.assertIsNone(anatomy.owner(job,(15,15),[0,0,100,100]))


if __name__=='__main__':
    unittest.main(verbosity=2)
