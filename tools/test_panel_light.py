"""Continuity guards for original scans. No model files or personal history."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from mip import panel_light as pl
from mip.runtime import digest


def cue(n=16,d=15,r=16,dark=.18,mean=167):
    return dict(scores=[n,d,r],dark=dark,mean=mean)


OPENING = [cue(19,15,17,.4)]*4
ROOM = cue(14,14,18,.05)
WEAK = cue(16,16,17.8,.19)
BRIGHT = cue(13,17,14,.12,207)
DARK = cue(17,14,16,.48,131)


def table(n):
    return [dict(id=str(j),rect=[0,5,50,45],parent='x'+str(j)) for j in range(n)]


class Lighting(unittest.TestCase):
    def test_only_weak_last_frame_can_borrow(self):
        rows = pl.resolve(table(3),{},[cue(),ROOM,cue()],OPENING)
        self.assertEqual([r['light'] for r in rows],['unknown','interior','night'])
        self.assertEqual(rows[2]['reason'],'next-opening')
        self.assertFalse(pl.supported_night(OPENING[:3]))
        self.assertFalse(pl.supported_night(OPENING[:2]+[ROOM,ROOM]))
        self.assertEqual(pl.resolve(table(1),{},[cue()],[])[0]['light'],'unknown')

    def test_anchors_and_veto(self):
        rows = pl.resolve(table(4),{},[DARK,DARK,BRIGHT,ROOM],OPENING)
        self.assertEqual([r['light'] for r in rows],['night','night','daylight','interior'])
        previous = dict(x0={'light':'night'})
        contradictory = pl.resolve(table(1),previous,[BRIGHT],OPENING)
        self.assertEqual(contradictory[0]['light'],'unknown')
        self.assertEqual(contradictory[0]['reason'],'conflict')
        with self.assertRaises(ValueError):
            pl.resolve(table(2),previous,[BRIGHT])

    def test_room_continuity(self):
        rows = pl.resolve(table(3),{},[ROOM,WEAK,ROOM])
        self.assertEqual(rows[1]['reason'],'nearby-interior')
        for adjacent in ([BRIGHT,WEAK,ROOM],[ROOM,WEAK,cue()]):
            self.assertNotEqual(pl.resolve(table(3),{},adjacent)[1]['light'],'interior')

    def test_disallow_mixed_batches(self):
        job = dict(source='page.png',source_hash='f',personal_guidance=False)
        after = dict(job,source='next.png',source_hash='g')
        self.assertEqual(pl.follow(job,after)['sha256'],'g')
        for changes in (dict(independent=True),dict(source='other/file.png'),
                        dict(review_scene=dict(cut='cut')),dict(chapter=dict(segment=4)),
                        dict(personal_guidance=True),dict(source_hash='f')):
            self.assertIsNone(pl.follow(job,dict(after,**changes)))
        self.assertIsNone(pl.follow(job,None))

    def test_saved_anchor_skips_extra_model(self):
        layout = {'panels':table(1)}
        job = {'color_panels':[dict(id='x0')]}
        info = {'light':[dict(light='interior')]}
        with patch.object(pl.scene,'cues',side_effect=AssertionError):
            route,data = pl.inspect(None,None,layout,job,info,{})
        self.assertEqual(route,{'0':'interior'})
        self.assertEqual(data['rows'][0]['reason'],'parent')

    def test_verified_neighbor(self):
        gray = np.full((86,63),134,'uint8')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'input').mkdir()
            cur,after = root/'input/now.png',root/'input/then.png'
            Image.fromarray(gray).save(cur)
            Image.fromarray(255-gray).save(after)
            job = dict(source=str(cur),source_hash=digest(cur),personal_guidance=False)
            nxt = dict(job,source=str(after),source_hash=digest(after))
            source = pl.follow(job,nxt)
            def capture(where,image,panels,cache,stop):
                self.assertEqual(len(panels),5)
                np.testing.assert_array_equal(image[86:],255-gray)
                return [cue()]+OPENING
            with patch.object(pl.scene,'cues',side_effect=capture):
                route,record = pl.inspect(root,gray,dict(panels=table(1)),job,{}, {},source)
                self.assertEqual(route['0'],'night')
                self.assertEqual(record['next_scan'],digest(after))
                with self.assertRaises(ValueError):
                    pl.inspect(root,gray,dict(panels=table(1)),job,{}, {},dict(source,sha256='wrong'))


if __name__=='__main__':
    unittest.main()
