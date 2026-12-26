"""Offline checks for attribution, cluster exclusions and original-only readers."""
from pathlib import Path
import tempfile
import unittest
import sys
import json

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import actor_memory as book, atelier_check as audit, visible_traits as vision
from mip.runtime import digest


def portrait(index):
    return dict(page='p'+str(index),frame='1',offset=index,head=[2,2,91,150],face_score=.87,head_score=.8)


def matches():
    return dict(status='measured',count=2,expected=2,assignment_margin=.105,
                faces=[dict(rotate=0,probability=.8,face=[90,45,190,145]),
                       dict(rotate=0,probability=.7,face=[670,60,780,170])],
                matches=[dict(face=1,reference=0,median=.044,face_cosine=.64),
                         dict(face=0,reference=1,median=.053,face_cosine=.59)])


def observed(colour=True,**values):
    return dict(colour=colour,scores={**{k:0. for k in audit.CUT},**values})


class Actors(unittest.TestCase):
    def setUp(self):
        self.rows = [portrait(i) for i in range(3)]
        self.views = np.ones((3,4,8),'f')
        self.dist = np.full((4,3,3),.038,'f')
        self.traits = [{} for _ in self.rows]

    def group(self):
        return book.cluster(self.rows,self.views,self.dist,self.traits)

    def test_isolated_or_empty(self):
        self.assertEqual(book.cluster([],[],None,[]),[])
        self.assertEqual(book.cluster(self.rows[:1],[],None,[]),[[0]])
        with self.assertRaises(ValueError):
            book.cluster([{}]*(book.GROUP_LIMIT+1),[],None,[])

    def test_aggregate_and_reject_invalid(self):
        self.assertEqual(self.group(),[[0,1,2]])
        self.dist[0,0,1] = np.nan
        with self.assertRaises(ValueError):
            self.group()
        self.dist.fill(.032)
        self.views[0] = 0
        with self.assertRaises(ValueError):
            self.group()

    def test_two_people_in_one_frame_never_bridge(self):
        self.rows[2].update(page='p0',head=[120,2,204,150])
        self.assertTrue(book.conflict(self.rows[0],self.rows[2]))
        self.assertFalse(any(0 in g and 2 in g for g in self.group()))
        self.rows[2]['frame']='2'
        self.assertEqual(self.group(),[[0,1,2]])
        self.rows[2]['head']=[3,2,91,145]
        self.assertFalse(any(0 in g and 2 in g for g in self.group()))

    def test_conflicting_shape_and_length(self):
        self.traits=[dict(ponytail=.9,long_hair=.7),dict(ponytail=.84,long_hair=.66),
                     dict(spiked_hair=.6,short_hair=.8)]
        self.assertEqual(self.group(),[[0,1],[2]])
        self.assertTrue((book.appearance_delta([{},self.traits[0]])[0]==0).all())
        with self.assertRaises(ValueError):
            book.appearance_delta([dict(ponytail=-1)])

    def test_frame_affinity_not_a_command(self):
        self.dist.fill(.27)
        self.assertEqual(self.group(),[[0],[1],[2]])


class Observations(unittest.TestCase):
    def test_strong_and_reversed(self):
        self.assertEqual(audit.ownership(matches(),840),[1,0])
        for bad in (dict(status='face-count'),dict(assignment_margin=.002)):
            self.assertIsNone(audit.ownership({**matches(),**bad},840))
        for bad in (dict(face=[360,60,480,170]),dict(rotate=90),dict(probability=.22)):
            test=matches()
            test['faces'][1].update(bad)
            self.assertIsNone(audit.ownership(test,840))

    def test_transfer_noted_without_edits(self):
        anchors=[observed(hoop_earrings=.97),observed(necklace=.7)]
        views=[observed(hoop_earrings=.88,necklace=.8),observed(hoop_earrings=.86)]
        before=json.dumps([anchors,views])
        notes=audit.compare(anchors,views,[1,0])
        self.assertEqual(len(notes),1)
        self.assertEqual((notes[0]['type'],notes[0]['side'],notes[0]['key']),('also_here','left','hoop_earrings'))
        self.assertEqual(before,json.dumps([anchors,views]))

    def test_missing_and_monochrome(self):
        self.assertFalse(audit.compare([observed(red_hair=.82)],[observed(False)],[0]))
        self.assertEqual(audit.compare([observed(beard=.98)],[observed()],[0])[0]['type'],'unseen')
        self.assertFalse(audit.compare([observed(glasses=.45)],[observed()],[0]))

    def test_input_bgr_and_white_pad(self):
        image=Image.new('RGB',(174,80),(18,72,211))
        pixels=vision.preprocess(image)
        self.assertEqual(pixels.shape,(1,448,448,3))
        self.assertEqual(pixels[0,0,0].tolist(),[255,255,255])
        self.assertEqual(pixels[0,224,224].tolist(),[211,72,18])

    def test_optional_and_invalid_pack(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            self.assertFalse(vision.available(root))
            (root/'Config').mkdir()
            folder=root/'models/context'
            folder.mkdir(parents=True)
            data={}
            for key in ('visual','labels'):
                (folder/key).write_bytes(key.encode('ascii'))
                data[key]=dict(name=key,bytes=len(key),sha256=digest(folder/key))
            (root/vision.REGISTRY).write_text(json.dumps(data))
            self.assertTrue(vision.available(root))
            vision.verify(root,{})
            (folder/'labels').write_bytes(b'wrong!')
            with self.assertRaises(ValueError):
                vision.verify(root,{})


if __name__=='__main__':
    unittest.main()
