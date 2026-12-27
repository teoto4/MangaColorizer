"""Small CPU-only regression checks for the local colour benchmark."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]
from mip.moss_native import geometry, LayerCache
import colour_consensus as consensus
import colour_trial as trial
import colour_assets
import colour_results as results
import score_colour_trial as score


class Tensor:
    """Tiny surrogate for testing slicing and batch expansion without a GPU."""
    def __init__(self, value):
        self.value = value
        self.shape = value.shape

    def to(self, device):
        if device != 'cpu':
            raise ValueError(device)
        return self

    def __getitem__(self, key):
        return Tensor(self.value[key])

    def expand(self, batch, *tail):
        if tail != (-1,)*3:
            raise ValueError(tail)
        return np.broadcast_to(self.value, (batch, *self.shape[1:]))


class NativeTests(unittest.TestCase):
    def test_grid_padding(self):
        self.assertEqual(geometry(1280,1790), (1280,1792))
        self.assertEqual(geometry(1790,1280), (1792,1280))
        self.assertEqual(geometry(823,1119), (832,1120))
        self.assertEqual(geometry(1024,1536), (1024,1536))

    def test_no_resize_over_budget(self):
        for size in [(319,1600), (320,2049), (1281,1790), (1793,1280), (0,0)]:
            with self.subTest(size=size), self.assertRaises(ValueError):
                geometry(*size)

    def test_stream_matches_dense_layers(self):
        values = np.arange(1*42*2*3*4).reshape(1,42,2,3,4)
        cache = LayerCache(Tensor(values),'cpu',12)
        batch = cache.expand(2,-1,-1,-1,-1)
        self.assertIs(cache.hot,batch.hot)
        self.assertEqual(batch.numel(),values.size*2)
        for layer in (0,11,12,41):
            np.testing.assert_array_equal(batch[:,layer],values.repeat(2,axis=0)[:,layer])
        with self.assertRaises(IndexError):
            _ = batch[:,42]
        with self.assertRaises(IndexError):
            _ = batch[0,2]
        with self.assertRaises(ValueError):
            cache.expand(2,-1,-1,-1,0)


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((224,304),255,'uint8')
        self.gray[49:172,39:262] = 0
        self.gray[52:169,42:259] = 175
        self.rect = (40,50,261,171)
        self.near = (42,49,259,173)

    def test_opposition(self):
        self.assertTrue(consensus.opposition(-23,20,[25,87]))
        self.assertTrue(consensus.opposition(23,-20,[-25,-87]))
        for signals in [(23,20,[25,87]),(-23,20,[25]),(-23,20,[25,-87]),
                        (-23,11,[25,87]),(-23,20,[25,None]),(-23,20,[25,float('nan')])]:
            self.assertFalse(consensus.opposition(*signals))

    def test_temperature_signed_skip_ink_and_paper(self):
        image = np.full((*self.gray.shape,3),(230,128,2),'uint8')
        image[52:169,42:259] = [34,15,222]
        self.assertEqual(consensus.temperature(self.gray,image,(0,0,304,224)),-188)
        self.assertIsNone(consensus.temperature(self.gray,image,(0,0,50,49)))
        self.assertIsNone(consensus.temperature(self.gray,image,(55,57,60,65)))

    def test_snap_and_reject_open_frame(self):
        self.assertEqual(consensus.frame(self.gray,self.near),self.rect)
        self.gray[75,39:42] = 255
        self.assertIsNone(consensus.frame(self.gray,self.near))
        self.assertIsNone(consensus.frame(self.gray,(-1,15,20,20)))

    def test_reject_ambiguous_line(self):
        self.gray[55,39:262] = 0
        self.assertIsNone(consensus.frame(self.gray,self.near))

    def test_closed_substitution_and_no_leakage(self):
        primary = np.repeat(self.gray[...,None],3,axis=2)
        donor = primary.copy()
        donor[52:169,42:259] = [200,153,131]
        donor[:40] = 8
        actual = consensus.substitute(self.gray,primary,donor,self.rect)
        changed = np.any(primary != actual,axis=2)
        np.testing.assert_array_equal(changed,self.gray==175)
        self.assertTrue(np.all(primary[:,:,0]==self.gray))
        donor[50,80] = 2
        with self.assertRaises(ValueError):
            consensus.substitute(self.gray,primary,donor,self.rect)
        with self.assertRaises(ValueError):
            consensus.substitute(self.gray,primary,donor,(40,58,261,171))

    def test_verify_controlled_result_against_both_finals(self):
        main = np.repeat(self.gray[...,None],3,axis=2)
        donor = main.copy()
        donor[52:169,42:259] = [199,170,140]
        images = dict(scan=main,a=donor,b=main,out=donor.copy())
        row = dict(name='case',scan='scan',variants=dict(native=dict(final='b'),moss=dict(final='a')))
        control = dict(name='case',base='native',file='out',regions=[dict(frame=self.rect)],
                       changed=int((self.gray==175).sum()),outside=0)
        with patch.object(results,'rgb',side_effect=images.__getitem__):
            areas = results.verify_selection(row,control)
            self.assertEqual(len(areas),1)
            self.assertEqual(areas[0]['pixels'],control['changed'])
            images['out'][0,0,0] = 2
            control['changed'] += 1
            with self.assertRaises(ValueError):
                results.verify_selection(row,control)

    def test_resampling_control(self):
        full = np.repeat(self.gray[...,None],3,axis=2)
        images = dict(scan=full,small=full[::2,::2].copy())
        row = dict(name='case',scan='scan',variants=dict(native=dict(raw='scan',final='scan'),
                                                          moss=dict(raw='small',final='scan')))
        with patch.object(results,'rgb',side_effect=images.__getitem__):
            result = results.grid_check(row,{})
            self.assertEqual(result['raw_size'],(152,112))
            self.assertEqual(result['results']['scan_reduced'],result['results']['reduced'])
            self.assertEqual(result['results']['native']['match'],1)
            images['scan'] = full
            row['variants']['native']['raw'] = 'small'
            with self.assertRaises(ValueError):
                results.grid_check(row,{})

    def test_identity_scores_and_limits(self):
        original = np.repeat(self.gray[...,None],3,axis=2)
        result = score.data(self.gray, original, self.gray==255, {'center':(100,100,8)})
        self.assertGreater(result['strong'],0)
        self.assertEqual(result['strong'],result['retained'])
        self.assertEqual(result['sites']['center'],[175]*3)
        self.assertEqual(result['median_chroma'],0)
        with self.assertRaises(ValueError):
            score.data(self.gray, original, self.gray==255, {'bad':(0,0,8)})


class AssetsTests(unittest.TestCase):
    def test_archive_rect_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d)/'a.png',Path(d)/'b.png'
            Image.new('L',(50,25),60).save(src)
            self.assertEqual(trial.extract(src,(100,50),[0,0,100,50],dst),src)
            self.assertFalse(dst.exists())
            trial.extract(src,(100,50),[20,10,80,40],dst)
            with Image.open(dst) as im:
                self.assertEqual(im.size,(30,15))
            with self.assertRaises(FileExistsError):
                trial.extract(src,(100,50),[20,10,80,40],dst)
            with self.assertRaises(ValueError):
                trial.extract(src,(100,50),[20,10,101,40],dst)

    def test_manifest_digest_verification(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d)/'weights'
            file.write_bytes(b'123')
            row = dict(size=3,sha256=trial.digest(file))
            self.assertEqual(colour_assets.verify(file,row),file)
            for changed in [b'124',b'1234']:
                file.write_bytes(changed)
                with self.assertRaises(ValueError):
                    colour_assets.verify(file,row)

    def test_only_text_inside_the_crop(self):
        with tempfile.TemporaryDirectory() as d, patch.object(trial,'ROOT',Path(d)):
            file = Path(d)/'layout.json'
            file.write_text(json.dumps(dict(texts=[dict(rect=[10,20,35,35]),dict(rect=[8,18,28,30])])))
            item = dict(layout=trial.entry(file),rect=[10,20,90,90])
            self.assertEqual(trial.text_geometry(item),dict(texts=[dict(rect=[0,0,25,15])]))
            file.write_text('{}')
            with self.assertRaises(ValueError):
                trial.text_geometry(item)


if __name__ == '__main__':
    unittest.main()
