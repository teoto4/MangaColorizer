"""Source-only regression fixtures. No generation, downloads or real pages."""
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from mip import fusion_light as mix, moss_light as ml, press_edges as edges
import acquire_fusion
import colour_trial
import publish_fusion


class InkTests(unittest.TestCase):
    def test_caption_at_page_edge(self):
        g = np.full((420,320),235,'u1')
        g[:128,[30,104]] = 5
        g[127,30:105] = 0
        mask = np.zeros_like(g,bool)
        mask[38:86,36:98] = True
        out = mix.protect_chapters(g,mask,[(36,38,98,86)])
        self.assertTrue(out[:128,30:105].all())
        self.assertFalse(out[:,105:].any())
        g[109,30] = 240
        self.assertTrue(np.array_equal(mix.protect_chapters(g,mask,[(36,38,98,86)]),mask))

    def test_perimeter_checker(self):
        g = np.full((150,127),235,'u1')
        g[:,42:66] = 0
        rgb = cv2.cvtColor(g,cv2.COLOR_GRAY2RGB)
        y = g.astype('f')
        y[25:28] = 170
        panels = [dict(rect=(10,25,100,103),id='1')]
        self.assertTrue(mix.panel_conflicts(g,y,panels)[25].any())
        self.assertFalse(mix.panel_conflicts(g,g.astype('f'),panels).any())
        with self.assertRaises(ValueError):
            mix.panel_conflicts(g,y,[dict(rect=(-2,0,10,20))])
        new,_ = mix.local_repair(g,y,g<32,lambda:False,panels)
        self.assertFalse(mix.panel_conflicts(g,new,panels).any())
        self.assertFalse(edges.blocked(edges.geometry(g,rgb,rgb),new).any())

    def test_no_whole_page_fallback(self):
        g = np.full((230,320),247,'u1')
        g[70:180,144:147] = 5
        target = np.full_like(g,70,dtype='f')
        y,info = mix.local_repair(g,target,g<32,lambda:False,[])
        self.assertTrue(info['passes'])
        self.assertTrue(np.array_equal(y[g<32],g[g<32]))
        self.assertGreater(float(np.mean(y<115)),.85)

    def test_user_stop(self):
        g = np.full((133,123),240,'u1')
        with self.assertRaises(InterruptedError):
            mix.local_repair(g,g,np.zeros_like(g,bool),lambda:True,[])

    def test_halftones_retain_contrast(self):
        y,x = np.indices((192,192))
        scan = np.where((y+x)%5<3,216,44).astype('u1')
        printed = mix.texture_light(scan,np.full_like(scan,74,dtype='f'))
        self.assertGreater(printed.std(),.52*scan.std())
        self.assertLess(float(printed.mean()),float(scan.mean()))


class TransferTests(unittest.TestCase):
    def test_shape_and_non_finite(self):
        g = np.full((127,131),180,'u1')
        fg = np.ones((3,127,131),'f')
        with self.assertRaises(ValueError):
            mix.silhouette(g,fg[:2],fg[0])
        fg[2,25,15] = np.nan
        with self.assertRaises(ValueError):
            mix.silhouette(g,fg,fg[0])

    def test_no_donor_eyes_on_face(self):
        g = np.full((224,304),232,'u1')
        moss = np.full((*g.shape,3),(212,158,142),'u1')
        donor = np.full_like(moss,(223,159,120))
        donor[80:92,82:104] = (2,1,1)
        donor[80:92,202:224] = (2,1,1)
        target,_ = mix.targets(g,moss,donor,np.ones_like(g,'f'),np.zeros_like(g,bool))
        self.assertLess(float(target[72:109,70:237].std()),1.2)
        self.assertLess(abs(float(target[85,92]-target[85,150])),2.)

    def test_coherent_cloth_and_abstention(self):
        g = np.full((150,230),198,'f')
        fg,lock = np.ones_like(g),np.zeros_like(g,bool)
        mp = np.zeros((*g.shape,3),'f')
        fp = np.full_like(mp,[-48,8,66])
        fp[30:80,40:110] = [3,20,-40]
        adjusted = mix.consistent_field(g,g,mp,fp,fg,lock)
        self.assertGreater(float(adjusted[52,75,2]),40)
        np.testing.assert_array_equal(adjusted[0,0],fp[0,0])
        fp[:75] = [-12,22,-68]
        fp[75:] = [12,-22,68]
        np.testing.assert_array_equal(mix.consistent_field(g,g,mp,fp,fg,lock),fp)

    def test_protect_contiguous_surface(self):
        moss = np.full((150,177,3),224,'u1')
        moss[30:120,25:100] = (180,116,95)
        fg = np.zeros(moss.shape[:2],'f')
        fg[30:120,25:80] = 1
        repaired = mix.extend_surface(moss,fg,np.zeros_like(fg,bool))
        self.assertGreater(float(repaired[75,94]),.98)
        self.assertEqual(float(repaired[75,115]),0.)

    def test_split_foreground_follows_witnesses(self):
        g = np.full((240,322),246,'u1')
        g[21:95,61:196] = 233
        g[21:95,179:182] = 2
        g[130:200,121:201] = 255
        mo = np.full((*g.shape,3),(208,164,143),'u1')
        mo[21:95,61:196] = 239
        mo[130:200,121:201] = 255
        donor = np.full_like(mo,(108,88,68))
        body = np.ones_like(g,'f')
        lock = np.zeros_like(g,bool)
        lock[36:60,82:110] = True
        changes,items = mix.pale_objects(g,mo,donor,body,lock)
        self.assertEqual(len(items),1)
        area,_,_ = changes[0]
        self.assertTrue(area[50,191])
        self.assertFalse(area[50,180])
        self.assertFalse(area[lock].any())
        self.assertFalse(area[130:200].any())
        self.assertEqual(items[0]['status'],'hypothesis')
        self.assertFalse(mix.pale_objects(g,mo,donor[:,:,::-1],body,lock)[0])

    def test_full_print_background_and_outline(self):
        g = np.full((285,221),228,'u1')
        g[:,94:99] = 0
        g[42:60,5:62] = 252
        moss = cv2.cvtColor(g,cv2.COLOR_GRAY2RGB)
        moss[:,100:] = (222,167,137)
        raw = np.full_like(moss,(98,176,224))
        raw[:,94:99] = 0
        raw[:,100:] = (238,163,116)
        lock = np.zeros_like(g,bool)
        lock[42:60,5:62] = True
        votes = np.zeros((3,*g.shape),'f')
        votes[:,:,96:] = 1.
        res,fg,info = mix.render(g,moss,raw,votes,votes[0],lock,[])
        self.assertEqual(res.shape,moss.shape)
        np.testing.assert_array_equal(res[lock],moss[lock])
        np.testing.assert_array_equal(res[g==0],moss[g==0])
        self.assertGreater(int(res[100,35,2])-int(res[100,35,0]),90)
        self.assertGreater(int(res[100,165,0])-int(res[100,165,2]),50)
        self.assertEqual(info['checks'][-1]['retained'],info['checks'][-1]['edges'])
        self.assertFalse(info['paper_errors'])
        m = publish_fusion.measure(g,moss,raw,res,fg,lock)
        self.assertLess(m['scores']['fusion']['bg_light_delta'],m['scores']['moss']['bg_light_delta'])


class ArchiveTests(unittest.TestCase):
    def test_existing_receipts_never_run_a_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(acquire_fusion,'ROOT',root),patch.object(colour_trial,'ROOT',root):
                logs = root/'Logs/test'
                out = logs/'1'
                out.mkdir(parents=True)
                Image.new('L',(400,400),180).save(out/'scan.png')
                scan = colour_trial.entry(out/'scan.png')
                row = dict(name='a',folder='1',scan=scan,source=scan,size=[400,400],grid=[400,400])
                colour_trial.save(logs/'selection.json',[row])
                for mode in ('flux','native'):
                    folder=out/mode
                    folder.mkdir()
                    path = folder/('paint.png' if mode=='flux' else 'raw.png')
                    Image.new('RGB',(400,400),(225,170,184)).save(path)
                    record = colour_trial.entry(path,source=scan['sha256'],scan=scan['sha256'],
                                  version=acquire_fusion.moss_native.VERSION,padded=[400,400],size=[400,400],elapsed=1.)
                    colour_trial.save(folder/(mode+'.json'),record)
                    with patch.object(acquire_fusion,'acquire_'+mode) as generate:
                        acquire_fusion.generate(logs,mode)
                        generate.assert_not_called()
                        path.write_bytes(b'changed')
                        with self.assertRaises(ValueError):
                            acquire_fusion.generate(logs,mode)
                        generate.assert_not_called()

    def test_abort_if_partial_without_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(acquire_fusion,'ROOT',root),patch.object(colour_trial,'ROOT',root):
                logs = root/'Logs/test'
                out = logs/'1'
                (out/'native').mkdir(parents=True)
                (out/'scan.png').write_bytes(b'preview')
                scan = colour_trial.entry(out/'scan.png')
                colour_trial.save(logs/'selection.json',[dict(name='a',folder='1',scan=scan,source=scan)])
                with self.assertRaisesRegex(ValueError,'Incomplete layer'):
                    acquire_fusion.generate(logs,'native')

    def test_output_is_new_and_incomplete_selection_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                publish_fusion.publish(root,root,root,1)
            with self.assertRaises(ValueError):
                publish_fusion.publish(root,root,root/'new',5)
            self.assertFalse((root/'new').exists())


if __name__=='__main__':
    unittest.main()
