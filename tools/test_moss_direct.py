"""Synthetic tests for the direct compositor, replay provenance and publication boundaries."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'engine'))

import batch
import guide
import layout
import paint
from mip import book_sources, color_engine, color_panels, context_backends
from mip import moss_color, moss_direct as direct, moss_direct_job as jobs
from mip.runtime import digest


def drawing():
    g = np.full((481, 353), 228, np.uint8)
    cv2.rectangle(g, (18, 12), (334, 466), 0, 3)
    cv2.rectangle(g, (100, 158), (254, 360), 0, -1)
    cv2.line(g, (105, 165), (240, 329), 249, 1)
    cv2.line(g, (32, 58), (301, 98), 0, 2)
    cv2.circle(g, (154, 400), 37, 0, 2)
    image = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
    image[g == 228] = [224, 185, 150]
    image[160:355, 103:250] = [56, 22, 38]
    return g, cv2.resize(image,(336,464),interpolation=cv2.INTER_AREA)


class Transfer(unittest.TestCase):
    def test_native_size_and_ink(self):
        g, raw = drawing()
        locked = np.zeros_like(g, bool)
        locked[197:252, 127:187] = True
        saved = []
        out, data = direct.render(g, raw, locked, [], save_aligned=saved.append)
        self.assertEqual(saved[0].shape, (*g.shape,3))
        self.assertEqual(out.shape, saved[0].shape)
        self.assertEqual(data['checks'][0]['retained'], data['checks'][0]['edges'])
        self.assertGreater(data['dark_pixels'], 150)
        self.assertGreater(int(np.ptp(out[290, 153])), 8)
        mask = locked | ((g <= 32) & (np.indices(g.shape)[0] < 118))
        self.assertTrue(np.all(out[mask] == g[mask, None]))

    def test_unrelated_grid_rejected(self):
        g, raw = drawing()
        with self.assertRaises(ValueError):
            direct.align(g, raw[:220])
        with self.assertRaises(ValueError):
            direct.field(g, raw)
        with self.assertRaises(ValueError):
            direct.render(g, raw, np.zeros_like(g), [])

    def test_cancellation(self):
        g, raw = drawing()
        with self.assertRaises(InterruptedError):
            direct.render(g, raw, g < 12, [], lambda: True)

    def test_no_white_flood_from_text_box(self):
        g, _ = drawing()
        g[:150] = 255
        boxes = [[], [[48, 41, 98, 80]]]
        g[70:100,118:150] = 0
        with patch.object(direct.press_bubbles, 'estimate', return_value=None):
            mask, _ = direct.paper(g, boxes, ROOT, lambda: False)
        self.assertTrue(mask[75, 58])
        self.assertFalse(mask[75, 162])

    def test_final_audit_rejects_lost_stroke_and_change_inside_lock(self):
        g, _ = drawing()
        rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
        candidate = rgb.copy()
        candidate[54:100, 28:320] = 225
        with self.assertRaises(ValueError):
            direct.audit(g, rgb, candidate, g < 0, [])
        candidate = rgb.copy()
        candidate[120, 25] = 7
        with self.assertRaises(ValueError):
            direct.audit(g, rgb, candidate, g >= 0, [])

    def test_context_aborts_without_required_matte(self):
        with patch.object(context_backends,'run_sd',side_effect=ValueError('bad geometry')) as sd, \
                patch.object(context_backends,'sana') as sana:
            images, report = context_backends.proposals(
                ROOT,None,dict(config=dict(seed=42,long_side=1152)),None,{},lambda:False,include_sana=True)
        self.assertFalse(images)
        self.assertEqual(sd.call_count,1)
        sana.assert_not_called()
        for key in ('panelpainter','sana'):
            self.assertEqual(report[key]['seconds'],0)
            self.assertIn('skipped',report[key])


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root/'input/book'
        self.out = self.root/'Result/book'
        for folder in (self.folder,self.out,self.root/'engine',self.root/'Logs',self.root/'Config'):
            folder.mkdir(parents=True)
        self.cfg = dict(mode='chapter',format='PNG',personal_guidance=False,fix_memory=False,
                        seed=42,long_side=1152,chapter_review=True,save_intermediates=True)
        (self.root/'Config/settings.json').write_text(json.dumps(self.cfg))
        (self.root/'artifacts.json').write_text('[]')
        self.weights = dict(model='pinned', worker='v1', vae='vae')
        self.scan, self.raw = drawing()
        self.p = self.folder/'002.png'
        Image.fromarray(self.scan).save(self.p)
        for obj,key,value in [(paint,'ROOT',self.root),(guide,'ROOT',self.root)]:
            p = patch.object(obj,key,value)
            p.start()
            self.addCleanup(p.stop)

    def cover(self):
        source = self.folder/'001.png'
        cover = np.zeros((*self.scan.shape,3), np.uint8)
        cover[:241] = [120,100,30]
        cover[241:] = [30,100,200]
        Image.fromarray(cover).save(source)
        return source

    def fake_worker(self, root, work, stop, **kw):
        Image.fromarray(self.raw).save(work/'raw.png')
        p = dict(source=digest(work/'scan.png'),sha256=digest(work/'raw.png'),
                 manifest='pinned', seed=7,layers=252,steps=30,cfg=3,sampler='er_sde',
                 memory=dict(mode=jobs.moss_resident.VERSION,
                             loader=digest(Path(jobs.moss_resident.__file__))))
        (work/'raw.json').write_text(json.dumps(p))

    def direct(self, paths, progress=None):
        with patch.object(moss_color,'signature',return_value=self.weights), \
                patch.object(moss_color,'verified',return_value=self.weights), \
                patch.object(moss_color,'run',side_effect=self.fake_worker) as worker, \
                patch.object(layout,'new_session',return_value=object()), \
                patch.object(layout,'layout',return_value=[[],[]]), \
                patch.object(color_panels,'plan',return_value=[]), \
                patch.object(paint,'backend',side_effect=AssertionError('unexpected legacy backend')):
            status = paint.run(self.folder,self.out,pages=paths,progress=progress,
                               color_engine='moss_direct',color_generator='moss')
            self.assertEqual(status,0)
            return worker.call_count

    def test_reuse_and_never_overwrite(self):
        self.assertEqual(self.direct([self.p]),1)
        target = self.out/self.p.name
        first = digest(target)
        self.assertEqual(self.direct([self.p]),0)
        self.assertEqual(first,digest(self.out/'002 (2).png'))
        self.assertEqual(first,digest(target))
        records = [json.loads(p.read_bytes()) for p in (self.root/'Logs').glob('*/*/run.json')]
        self.assertEqual(sorted(j['color_pass']['moss']['reused'] for j in records),[False,True])
        self.assertTrue(all(j['config']['seed']==7 for j in records))

    def test_tampered_cache_and_changed_weights_rejected(self):
        self.assertEqual(self.direct([self.p]),1)
        work = next((self.root/'Logs').glob('*/*/color-engine/moss'))
        scan = digest(work/'scan.png')
        original = digest(self.p)
        self.assertFalse(jobs.reuse(self.root,[work],dict(self.weights,worker='v2'),scan,original))
        self.assertFalse(jobs.reuse(self.root,[work],self.weights,scan,'other-page'))
        (work/'raw.png').write_bytes(b'changed')
        self.assertIsNone(jobs.reuse(self.root,[work],self.weights,scan,original))
        self.assertEqual(self.direct([self.p]),1)

    def test_stop_never_exports_an_unfinished_draft(self):
        other = self.folder/'003.png'
        other.write_bytes(self.p.read_bytes())
        state = {}
        def progress(record=None, **kw):
            state.update(kw)
            if record:
                self.assertEqual(batch.request(self.root/'Logs'),1)
        self.assertEqual(self.direct([self.p,other],progress),1)
        self.assertTrue(state['stopped'])
        self.assertEqual(state['done'],1)
        self.assertFalse((self.out/other.name).exists())
        self.assertEqual(len(list((self.root/'Logs').rglob('run.json'))),1)

    def test_bad_receipt_or_unrecognised_resident_cannot_supply_colour(self):
        self.assertEqual(self.direct([self.p]),1)
        work = next((self.root/'Logs').glob('*/*/color-engine/moss'))
        scan, source = digest(work/'scan.png'),digest(self.p)
        metadata = work/'raw.json'
        original = json.loads(metadata.read_bytes())
        metadata.write_text('[]')
        self.assertIsNone(jobs.reuse(self.root,[work],self.weights,scan,source))
        metadata.write_text(json.dumps(original))
        with patch.object(jobs.moss_resident,'__file__',str(self.root/'artifacts.json')):
            self.assertIsNone(jobs.reuse(self.root,[work],self.weights,scan,source))
        self.assertIsNotNone(jobs.reuse(self.root,[work],self.weights,scan,source))

    def test_mixed_book_skips_cover_and_reuses_duplicate_on_current_run(self):
        cover = self.cover()
        other = self.folder/'003.png'
        other.write_bytes(self.p.read_bytes())
        self.assertEqual(self.direct([cover,self.p,other]),1)
        self.assertEqual(digest(cover),digest(self.out/cover.name))
        self.assertEqual(digest(self.out/self.p.name),digest(self.out/other.name))

    def test_colour_jpg_becomes_pixel_identical_png_after_rotation(self):
        src = self.cover()
        rotated = src.with_suffix('.jpg')
        exif = Image.Exif()
        exif[274] = 6
        with Image.open(src) as im:
            im.save(rotated, exif=exif)
        self.assertEqual(self.direct([rotated]),0)
        with Image.open(rotated) as before,Image.open(self.out/src.name) as after:
            expected = before.transpose(Image.Transpose.ROTATE_270)
            self.assertEqual(expected.size,after.size)
            self.assertEqual(expected.tobytes(),after.tobytes())

    def test_same_clock_reserves_distinct_logs(self):
        source = self.cover()
        with patch.object(paint, 'time', wraps=paint.time) as clock:
            clock.strftime.return_value = '20261229-002117'
            clock.time_ns.return_value = 81800
            self.direct([source])
            first = next((self.root/'Logs').glob('*/*/run.json'))
            before = first.read_bytes()
            self.direct([source])
        self.assertEqual(first.read_bytes(), before)
        self.assertEqual(len(list((self.root/'Logs').glob('*/*/run.json'))), 2)
        self.assertEqual(digest(source), digest(self.out/'001 (2).png'))

    def test_cover_passes_through_both_clean_modes(self):
        source = self.cover()
        self.assertEqual(self.direct([source]),0)
        self.assertEqual(digest(source),digest(self.out/source.name))
        with patch.object(paint,'flux',side_effect=AssertionError('unexpected FLUX')):
            self.assertEqual(paint.run(self.folder,self.out,pages=[source],color_engine='moss_plus'),0)
        self.assertEqual(digest(source),digest(self.out/'001 (2).png'))
        record = next(p.parent for p in (self.root/'Logs').glob('*/*/run.json')
                      if json.loads(p.read_bytes())['color_engine']=='moss_plus')
        entry = dict(page=digest(source))
        item,sheet = book_sources.open_page(self.root,record,source,entry,{})
        self.assertEqual(item.observations,[])
        self.assertIsNone(sheet)
        item.output.write_bytes(b'not the cover')
        with self.assertRaises(ValueError):
            book_sources.open_page(self.root,record,source,entry,{})

    def test_stamp_or_tinted_paper_does_not_skip(self):
        a = np.zeros((*self.scan.shape,3),np.uint8)
        a[:] = [240,234,222]
        a[:23,:23] = [225,15,12]
        Image.fromarray(a).save(self.p)
        self.assertIsNone(jobs.existing_colour(self.p))

    def test_guide_cover_and_provenance(self):
        src = self.cover()
        obj = guide.Session(self.root/'input',self.root/'Result', self.root/'cache')
        obj.choose('book',[src.name],'chapter')
        obj.color_options = dict(color_engine='moss_direct',color_generator='moss')
        obj.automatic()
        self.assertEqual(obj.status['proofs'],1)
        self.assertFalse(obj.gallery.pages[0]['warning'])
        self.assertEqual(digest(self.out/'MOSS Direct'/src.name),digest(src))

    def test_only_automatic_png(self):
        self.assertEqual(color_engine.options(self.cfg,'moss_direct'),('moss_direct','moss'))
        for opts in (dict(personal_guidance=True),dict(format='JPG'),dict(fix_memory=True)):
            with self.assertRaises(ValueError):
                color_engine.options(dict(self.cfg,**opts),'moss_direct')
        with self.assertRaises(ValueError):
            color_engine.options(self.cfg,'moss_direct','flux')


if __name__ == '__main__':
    unittest.main()
