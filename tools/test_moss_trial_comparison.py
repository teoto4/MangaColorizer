"""Small independent checks for offline comparison tools. No user pages or model downloads."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
import moss_xl_trial as xl
import moss_qwen21_trial as qwen
import moss_side_trial as side
import moss_visibility_trial as vis
import moss_trial_review as check
import moss_trial_gallery as gallery
from mip.ink_parts import Detection
from mip.ink_locator import Witness
from mip.moss_light import luma


def patch_at(box=(55,55,72,72), label=1, score=.91):
    a,b,c,d = box
    return Detection(label, score, box, np.full((d-b,c-a),240,dtype='u1'))


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((96,88),150,'u1')
        self.base = np.tile(np.uint8([206,122,102]),(96,88,1))
        self.empty = np.zeros_like(self.gray,dtype=bool)
        self.vote = np.zeros_like(self.gray)
        self.vote[20:40,12:38] = 241

    def test_grid_padding_never_downscales(self):
        for size in [(1353,1920),(1280,1791),(673,679),(352,640)]:
            padded = xl.pad_size(*size)
            self.assertTrue(all(b%32 == 0 and 0 <= b-a < 32 for a,b in zip(size,padded)))
        for size in [(1800,1890),(80,500),(480,3024)]:
            with self.assertRaises(ValueError):
                xl.pad_size(*size)

    def test_trigger_and_weights_match_base(self):
        regular = xl.settings('pony','pony',30,.88,1.)
        for v, trigger in xl.TRIGGERS.items():
            state = xl.settings('pony',v,30,.88,1.)
            self.assertEqual(list(state['files']),['pony','recolor',v])
            self.assertEqual(state['positive'], trigger+', '+regular['positive'])
            for field in ('negative','seed','cfg','denoise','steps','scheduler','control','init'):
                self.assertEqual(state[field],regular[field])
        for method in ('seinen','hard','color','pony'):
            with self.assertRaises(ValueError):
                xl.settings('anime',method,30,.8,1.)
        self.assertIn('anime0',xl.settings('anime','anime',30,.65,1.)['files'])

    def test_no_unknown_weights(self):
        for table in (qwen.WEIGHTS,xl.WEIGHTS,side.ADAPTERS):
            for value in table.values():
                self.assertRegex(value,r'^[0-9a-f]{64}$')
        with self.assertRaises(ValueError):
            xl.settings('pony','pony',30,float('nan'),1.)

    def test_drawing_and_applied_region_are_immutable(self):
        orig = self.base.copy()
        self.gray[22:25] = 2
        self.gray[25:28] = 254
        guard = self.empty.copy()
        guard[28:31] = True
        out, allowed = vis.accent(self.gray,self.base,{'vote_1':self.vote},guard)
        np.testing.assert_array_equal(luma(out),luma(self.base))
        np.testing.assert_array_equal(out[~allowed],self.base[~allowed])
        np.testing.assert_array_equal(self.base,orig)
        self.assertTrue(np.any(out != self.base))
        self.assertFalse(allowed[22:31].any())

    def test_neutral_or_conflicting_pigment_never_forces_a_colour(self):
        for mask in ({},{'vote_1':self.vote,'vote_2':self.vote}):
            out, allowed = vis.accent(self.gray,self.base,mask,self.empty)
            self.assertFalse(allowed.any())
            np.testing.assert_array_equal(out,self.base)
        neutral = np.repeat(self.gray[...,None],3,axis=-1)
        out, allowed = vis.accent(self.gray,neutral,{'vote_1':self.vote},self.empty)
        np.testing.assert_array_equal(out,neutral)
        self.assertFalse(allowed.any())

    def test_veto_and_overlapping_votes(self):
        output, allow = vis.accent(self.gray,self.base,{'vote_2':self.vote},self.empty)
        ok = dict(reason='supported',box=[12,20,38,40],voters=['xl','medium','nano'])
        no = dict(reason='supported',box=[15,20,25,40],voters=['xl','nano'])
        none = check.strict(self.base,output,allow,self.empty,[no])
        np.testing.assert_array_equal(none,self.base)
        actual = check.strict(self.base,output,allow,self.empty,[ok,no])
        np.testing.assert_array_equal(actual[:,15:25],self.base[:,15:25])
        self.assertTrue(np.any(actual[:,25:] != self.base[:,25:]))
        self.assertRaises(ValueError,check.strict,self.base,output,allow,self.empty,[dict(ok,box=[-1,2,3,4])])

    def test_mask_alignment_never_wraps(self):
        part = patch_at((7,13,16,19))
        projected = vis.project((11,9,23,17),part)
        self.assertEqual(projected.shape,(8,12))
        self.assertEqual(int((projected>0).sum()),20)
        self.assertTrue((projected[4:,:5]>0).all())
        self.assertFalse(vis.project((17,0,20,3),part).any())

    def test_labels_and_masks_do_not_mix(self):
        part = patch_at()
        box = Witness(1,part.score,part.box)
        nets = {k:lambda image, side=640:[part] for k in ('xl','medium','nano')}
        nets.update(locator=lambda image:[box],guard=lambda image:[])
        votes,block,report=vis.detect(self.gray,self.base,nets)
        self.assertIn('vote_1',votes)
        self.assertFalse(block.any())
        self.assertEqual(report['candidates'][0]['reason'],'supported')
        nets['guard'] = lambda image:[part]
        votes,block,report=vis.detect(self.gray,self.base,nets)
        self.assertNotIn('vote_1',votes)
        self.assertTrue(block[60,60])
        self.assertEqual(report['candidates'][0]['reason'],'covered')
        nets.update(locator=lambda image:[box,Witness(2,.9,part.box)],guard=lambda image:[])
        votes,block,report=vis.detect(self.gray,self.base,nets)
        self.assertNotIn('vote_1',votes)

    def test_one_colour_view_or_one_model_is_insufficient(self):
        item=patch_at()
        net=lambda im, side=640:[item] if im.ndim==2 else []
        models=dict(medium=net,xl=net,nano=net,guard=lambda im:[],
                    locator=lambda im:[Witness(1,.9,item.box)])
        self.assertNotIn('vote_1',vis.detect(self.gray,self.base,models)[0])
        models.update(xl=lambda im,side=640:[],medium=lambda im,side=640:[],
                      nano=lambda im,side=640:[item])
        self.assertNotIn('vote_1',vis.detect(self.gray,self.base,models)[0])

    def test_landmarks_are_evaluation_only(self):
        table = check.evidence(dict(xl_raw_1=self.vote,protected=self.empty),
                               dict(visible=[[21,31,1],[21,31,2]],avoid=[[22,35,3]],masks=[[65,55,9]]))
        self.assertEqual(table['xl_raw'],dict(visible=[True,False],unrelated=[True],hidden=[False]))
        self.assertEqual(table['guard'],[False])
        with self.assertRaises(ValueError):
            check.spot(self.vote,1,1,2)
        with self.assertRaises(ValueError):
            check.evidence(dict(protected=self.empty),dict(visible=[[-1,0,1]]))

    def test_receipt_rejects_alternate_seed_or_source(self):
        with tempfile.TemporaryDirectory() as d, patch.object(check,'ROOT',Path(d)):
            root = Path(d)
            a,b = root/'a',root/'b'
            a.mkdir()
            b.mkdir()
            def put(path, obj):
                path.write_bytes(json.dumps(obj).encode())
                return check.digest(path)
            raw = put(a/'raw.png',1)
            gray = put(root/'gray.png',2)
            new = put(b/'raw.png',3)
            native = put(a/'native.json',dict(receipt=dict(seed=7)))
            put(a/'accepted.json',dict(native=native,raw=raw,scan=gray,source='file'))
            files=dict(gray=root/'gray.png',oldraw=a/'raw.png',qwen=b/'raw.png')
            doc=dict(recipe=dict(prior=raw))
            cfg=dict(model='Qwen-Image-2.1',scan=gray,seed=7,source='file')
            put(b/'trial.json',dict(recipe=cfg,sha256=new))
            self.assertIn('qwen',check.paired(files,doc))
            for change in (dict(seed=8),dict(scan='other'),dict(source='other'),dict(model='xl')):
                put(b/'trial.json',dict(recipe={**cfg,**change},sha256=new))
                self.assertRaises(ValueError,check.paired,files,doc)

    def test_gallery_escape_and_nonlocal_ids(self):
        data = dict(name='</script><img src=x onerror=alert(1)>')
        payload = gallery.html_data(data)
        self.assertNotIn('<',payload)
        self.assertEqual(json.loads(payload),data)
        for label in ('..','a/b','a.b','C:','/',''):
            self.assertRaises(ValueError,gallery.safe_id,label)

    def test_disagreement_only_on_changed_pixels(self):
        edited = self.base.copy()
        edited[25:27,26] = [220,75,92]
        kept = self.base.copy()
        kept[26,26] = edited[26,26]
        critic = self.base.copy()
        critic[25:27,26] = 100
        boxes = [dict(reason='supported',box=[17,20,36,39],voters=['xl','medium']),
                 dict(reason='weak',box=[1,1,87,82],voters=[])]
        row, = check.regions(self.base,edited,kept,critic,boxes)
        self.assertEqual((row['modified'],row['kept']),(2,1))
        self.assertLess(row['qwen'],.1)  # OpenCV's interpolated Lab table is approximate.
        self.assertLess(row['fan'],row['local'])
        kept[92,0] = 0
        self.assertRaises(ValueError,check.regions,self.base,edited,kept,critic,boxes)

    def test_change_map_uses_literal_pixels_and_validates_total(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            control = np.full((14,17,3),80,np.uint8)
            Image.fromarray(control).save(root/'fan.png')
            Image.fromarray(control[:,:,1]).save(root/'gray.png')
            Image.fromarray(control).save(root/'strict.png')
            control[7,12,1] += 1
            Image.fromarray(control).save(root/'local.png')
            self.assertRaises(ValueError,gallery.edits,root,'local',0)
            gallery.edits(root,'local',1)
            gallery.edits(root,'strict',0)
            with Image.open(root/'local-changes.png') as changed, Image.open(root/'strict-changes.png') as clean:
                delta = np.argwhere(np.any(np.asarray(changed)!=np.asarray(clean),axis=2))
                self.assertEqual(delta.tolist(), [[7,12]])
                self.assertEqual(changed.getpixel((12,7)),(255,91,24))
            self.assertRaises(FileExistsError,gallery.edits,root,'strict',0)

    def test_missing_or_changed_file_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            home = root/'Logs'
            home.mkdir()
            image = home/'1.png'
            Image.fromarray(self.gray).save(image)
            with patch.object(check,'ROOT',root):
                rec = check.ref(image)
                self.assertEqual(check.lookup(rec),image)
                image.write_bytes(b'changed')
                self.assertRaises(ValueError,check.lookup,rec)
                self.assertRaises(ValueError,check.lookup,dict(rec,file='../fake.png'))


if __name__ == '__main__':
    unittest.main()
