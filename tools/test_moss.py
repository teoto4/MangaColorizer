"""Source registration, provenance, cut boundaries and optional MOSS fallbacks. CPU only."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import color_engine as ce, color_sources, context_color, scene_layout, moss_finish as mf
from mip import material_evidence as me, portrait_context as pc, moss_color as mc, moss_light as ml
from mip.runtime import digest
from moss_worker import shape


class Moss(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.gray = np.full((400,320),205,np.uint8)
        cv2.rectangle(self.gray,(18,24),(300,368),15,4)
        cv2.circle(self.gray,(120,90),52,75,5)
        cv2.line(self.gray,(30,180),(250,300),15,4)
        self.rgb = np.stack([self.gray]*3,-1)
        self.panel = dict(id='one',rect=[0,0,320,400])
        self.cfg = dict(mode='chapter',chapter_review=True,personal_guidance=False,seed=30)
        self.job = dict(source=str(self.root/'input.png'),config=self.cfg,color_engine='moss',
                        color_generator='flux',chapter=dict(guide={}),boxes=[[],[]],source_hash='test')
        self.empty = np.zeros_like(self.gray)
        self.lock = self.gray<32
        self.lock[60:70] = True
        self.ctx = color_sources.Context()

    def test_isolation(self):
        self.assertEqual(ce.options(self.cfg,'moss'),('moss','flux'))
        for cfg,provider in [(self.cfg,'color-unet'),(dict(self.cfg,personal_guidance=True),'flux')]:
            with self.assertRaises(ValueError):
                ce.options(cfg,'moss',provider)
        with self.assertRaises(ValueError):
            ce.compose(self.gray,self.rgb,self.rgb,self.rgb,self.lock,self.lock,'moss')
        for change in (dict(independent=True),dict(chapter=dict(segment=1)),
                       dict(source=str(self.root/'other/page.jpg')),dict(review_scene=dict(cut='cut'))):
            self.ctx.begin(self.job)
            self.ctx.moss_history.append('one')
            self.ctx.begin(self.job)
            self.assertTrue(self.ctx.moss_history)
            self.ctx.begin(dict(self.job,**change))
            self.assertFalse(self.ctx.moss_history)
        self.ctx.moss_history.append('solo')
        self.ctx.begin(dict(self.job,independent=True))
        self.ctx.moss_history.append('other')
        self.ctx.begin(self.job)
        self.assertFalse(self.ctx.moss_history)

    def test_resizing(self):
        for w,h in [(1210,1700),(1500,800),(1200,1200),(640,480)]:
            x,y = shape(w,h)
            self.assertEqual(x%16+y%16,0)
            self.assertLess(x*y,1000000)
            self.assertLessEqual(abs(x/y-w/h),.035)
        with self.assertRaises(ValueError):
            shape(70,900)

    def test_provenance(self):
        Image.fromarray(self.rgb).save(self.root/'raw.png')
        row = dict(source='x',sha256=digest(self.root/'raw.png'),manifest='a',seed=7,
                   layers=252,steps=30,cfg=3,sampler='er_sde')
        meta = self.root/'raw.json'
        meta.write_text(json.dumps(row))
        np.testing.assert_array_equal(mc.load_raw(self.root,dict(model='a'),'x')[0],self.rgb)
        for key in row:
            d = dict(row)
            del d[key]
            meta.write_text(json.dumps(d))
            with self.assertRaises(ValueError):
                mc.load_raw(self.root,dict(model='a'),'x')

    def test_ink_text_and_luminance(self):
        field = np.zeros((*self.gray.shape,5),'f')
        field[:] = [-12,14,-4,-13,0]
        lights = ml.pigments(self.gray,self.rgb,self.lock,field,np.ones_like(self.gray),[])
        x,report = ml.render(self.gray,self.rgb,self.lock,[self.panel],lights)
        np.testing.assert_array_equal(x[self.lock],self.rgb[self.lock])
        self.assertGreater(np.mean(x[220:250,100,0]-x[220:250,100,2]),10)
        self.assertTrue(all(c['passed'] for c in report['checks']))
        x[65,129] = 0
        with self.assertRaises(ValueError):
            ml.inspect(self.gray,self.rgb,x,self.lock,[self.panel])
        with self.assertRaises(InterruptedError):
            ml.render(self.gray,self.rgb,self.lock,[],lights,stop=lambda:True)

    def test_bad_geometry(self):
        y,q,_ = ml.donor_field(self.gray,self.rgb)
        self.assertEqual(y.shape,(400,320,5))
        y[0,0,3] = np.nan
        with self.assertRaises(ValueError):
            ml.pigments(self.gray,self.rgb,self.lock,y,q,[])
        with self.assertRaises(ValueError):
            ml.donor_field(self.gray,self.rgb[:150])
        with self.assertRaises(ValueError):
            ml.donor_field(self.gray,np.full_like(self.rgb,127))
        blurred = cv2.GaussianBlur(self.rgb,(61,61),12)
        blurred[self.lock] = self.rgb[self.lock]
        checks = ml.inspect(self.gray,self.rgb,blurred,self.lock,[self.panel])
        self.assertFalse(checks[-1]['passed'])

    def test_material_ink(self):
        src = self.gray.copy()
        src[50:128,30:80] = 15
        raw = np.zeros_like(self.rgb)
        raw[49:129,29:81] = [231,20,236]
        raw[220:290,100:170] = [12,240,6]
        labels = self.empty.copy()
        labels[50:55,30:80] = me.HAIR
        labels[70:80,40:44] = me.CLOTH
        exclude = self.empty.astype(bool)
        exclude[100:120] = True
        result = me.recognize(src,labels,(raw,self.empty),exclude)
        self.assertEqual(result[60,44],me.HAIR)
        self.assertEqual(result[75,41],me.CLOTH)
        self.assertEqual(result[105,44],0)
        self.assertEqual(result[240,120],0)
        self.assertEqual(labels[60,44],0)

    def test_head_pairing(self):
        head = [30,30,160,150]
        face = [45,40,120,125]
        rows = list(pc.pair([(face,.9),(face,.7),(face,.1)],[(head,.7)],[],'one'))
        self.assertEqual(len(rows),1)
        self.assertIsNone(rows[0]['frame'])
        self.assertEqual(rows[0]['status'],'hypothesis')
        labels = self.empty.copy()
        labels[40:65,52:114] = me.HAIR
        labels[35:42,52:113] = me.HAIR
        labels[35:38,110:184] = me.HAIR
        labels[91:96,83:106] = me.HAIR
        labels[121:123,111:113] = me.HAIR
        original = pc.hair_claims(self.gray,labels,rows)
        self.assertEqual(original[46,60],1)
        self.assertEqual(original[37,182],1)
        self.assertEqual(original[93,86],0)
        self.assertEqual(original[122,111],0)
        overlap = pc.hair_claims(self.gray,labels,rows*2)
        self.assertFalse(overlap.any())

    def test_inset_and_overlay_are_distinct(self):
        boxes = [dict(cls='panel',rect=[0,0,320,400],score=.95),
                 dict(cls='panel',rect=[0,292,109,400],score=.92)]
        layout = scene_layout.reconcile(self.gray,'a',[self.panel],boxes)
        portraits = [dict(id='p',face=[18,331,57,356])]
        scene_layout.associate(layout,portraits)
        nested = next(p for p in layout['panels'] if p['rect']==boxes[1]['rect'])
        self.assertEqual(portraits[0]['frame'],nested['id'])
        self.assertEqual(len(layout['panels']),2)
        floating = [dict(cls='body',rect=[186,8,319,386],score=.92),
                    dict(cls='panel',rect=[188,8,319,388],score=.84),
                    dict(cls='panel',rect=[0,0,319,110],score=.98),
                    dict(cls='panel',rect=[0,113,220,222],score=.91),
                    dict(cls='panel',rect=[0,224,220,398],score=.88)]
        layout = scene_layout.reconcile(self.gray,'b',[self.panel],floating)
        self.assertEqual(len(layout['panels']),3)
        faces = [dict(id='p',face=[210,18,262,82])]
        scene_layout.associate(layout,faces)
        self.assertIsNone(faces[0]['frame'])
        self.assertTrue(faces[0]['overlay'])
        self.assertTrue(faces[0]['body'])
        faces.append(dict(id='other',face=[201,179,241,222]))
        scene_layout.associate(layout,faces)
        self.assertFalse(any(x['body'] for x in faces))

    def test_reject_corrupt_boxes_and_unstable_splits(self):
        coords = np.zeros((1,300,4),'f')
        logits = np.full((1,300,5),-10,'f')
        coords[0,0] = [.5,.5,1.1,1.1]
        logits[0,0,1] = 4
        out = scene_layout.decode(self.gray,coords,logits)
        self.assertEqual(out[0]['rect'],self.panel['rect'])
        self.assertEqual(len(out),1)
        logits[0,1,1] = np.nan
        with self.assertRaises(ValueError):
            scene_layout.decode(self.gray,coords,logits)
        guesses = [dict(cls='panel',score=.64,rect=[0,0,85,399]),
                   dict(cls='panel',score=.51,rect=[85,0,319,399])]
        layout = scene_layout.reconcile(self.gray,'p',[self.panel],guesses)
        self.assertEqual(layout['panels'][0]['id'],'one')

    def test_second_pass_uses_only_an_unmatched_head(self):
        boxes = [([40,40,58,68],.82),([142,43,169,66],.71)]
        heads = [([31,30,69,74],.85),([132,33,177,81],.77)]
        with patch.object(pc.context_backends,'weights',return_value=dict(face='f',head='h')),patch.object(
                pc,'detector',side_effect=lambda name:name),patch.object(
                pc,'detect',side_effect=[boxes[:1],heads,boxes]) as detect:
            data = pc.portraits(self.root,self.gray,[],'p',{})
        self.assertEqual(len(data),2)
        self.assertEqual(data[0]['face'],boxes[0][0])
        self.assertEqual(data[1]['face_scale'],1472)
        self.assertEqual(detect.call_count,3)

    def test_no_bridge_or_leak(self):
        def row(i,area,light='night',page='a'):
            return dict(id=str(i),face_score=.9,head_score=.8,pixels=area,page=page,frame=str(i),
                        head=[i*55,0,i*55+50,70],pigment=[18,2,-22],tone=85,light=light)
        dist = np.full((4,3,3),.03)
        self.assertEqual(pc.link([row(0,200),row(1,90)],dist,0),[(1,0)])
        self.assertEqual(pc.link([row(0,200),row(1,90,'daylight')],dist,0),[])
        self.assertEqual(pc.link([row(0,200),dict(row(1,90),frame='0')],dist,0),[])
        self.assertEqual(pc.link([row(0,80),row(1,90,page='b')],dist,1),[(1,0)])
        dist[:,0,1] = dist[:,1,0] = .12
        self.assertEqual(pc.link([row(0,110),row(1,140),row(2,80,page='b')],dist,2),[])

    def test_ensemble_requires_two_clear_returns_in_common_light(self):
        rows = [dict(id=str(i),face_score=.82,head_score=.8,pixels=1400,page=str(i//2),
                     frame=str(i),light='night',head=[0,0,50,45],pigment=[18,2,-22],tone=100)
                for i in range(4)]
        dist = np.full((4,4,4),.25)
        dist[:,0,2] = dist[:,2,0] = .07
        self.assertEqual(pc.ensemble(rows,dist,2),[])
        dist[:,1,3] = dist[:,3,1] = .095
        self.assertEqual(pc.ensemble(rows,dist,2),[(2,0),(3,1)])
        self.assertEqual(pc.link(rows,dist,2),[])
        for value in (None,'daylight'):
            self.assertEqual(pc.ensemble([*rows[:-1],dict(rows[-1],light=value)],dist,2),[])
        dist[:,1,2] = dist[:,2,1] = .084
        self.assertEqual(pc.ensemble(rows,dist,2),[])

    def test_remove_cast_only_with_four_matching_views(self):
        row = dict(tone=217,pixels=5200,page='one',pigment=[38,-6,-70],scatter=11)
        anchor = dict(row,page='prev',tone=212,pigment=[8,-4,-1])
        features = np.array([[0,0,0],[39,-5,-69]],'f')
        good = np.full(4,.034)
        _,delta,gain = pc.hair_transfer(row,anchor,good,features,'direct')
        self.assertGreater(gain,.7)
        np.testing.assert_array_equal(delta[0],0)  # white highlight
        self.assertGreater(delta[1,2],55)
        self.assertIsNone(pc.hair_transfer(row,anchor,good,features,'ensemble'))
        self.assertIsNone(pc.hair_transfer(row,anchor,[.03,.04,.03,.067],features,'direct'))
        self.assertIsNone(pc.hair_transfer(row,dict(anchor,tone=132),good,features,'direct'))

    def test_final_pass_keeps_locks_hair_and_text(self):
        painted = self.rgb.copy()
        painted[52:177,14:180] = [100,150,240]
        painted[self.lock] = self.rgb[self.lock]
        identity = self.empty.copy()
        identity[97:161,54:95] = 4
        covered = (identity!=0)|self.lock
        now,checks,info = mf.finish(self.gray,painted,painted,self.lock,[self.panel],
                                    self.rgb,np.ones_like(self.gray),[],identity,lambda:False)
        self.assertTrue(all(c['passed'] for c in checks))
        self.assertGreater(info['changed'],500)
        np.testing.assert_array_equal(now[covered],painted[covered])
        self.assertLess(float(np.ptp(now[112,118])),100)
        flat = np.full((300,200),243,np.uint8)
        highlights = mf.highlights(flat,np.stack([flat]*3,-1),flat==0,[])
        self.assertEqual(float(highlights.max()),0)

    def test_finish_can_veto_itself_or_stop(self):
        request = (self.gray,self.rgb,self.rgb,self.lock,[self.panel],
                   self.rgb,np.ones_like(self.gray),[],self.empty)
        with patch.object(ml,'inspect',return_value=[dict(panel='one',passed=False)]):
            now,checks,info = mf.finish(*request,lambda:False)
        self.assertIs(now,self.rgb)
        self.assertIsNone(checks)
        self.assertEqual(len(info['trials']),4)
        self.assertIsNone(info['gain'])
        with self.assertRaises(InterruptedError):
            mf.finish(*request,lambda:True)
        with self.assertRaises(ValueError):
            mf.finish(*request[:6],np.full(self.gray.shape,np.nan),[],self.empty,lambda:False)

    def test_recognition_without_context(self):
        labels = self.empty.copy()
        labels[100:120] = 1
        vote = np.full_like(labels,2)
        vote[:60] = 10
        vote[230:] = 3
        analysis = dict(labels=labels,graph=dict(regions=[dict(material='object',label=1)]))
        job = dict(self.job,boxes=[[],[[12,8,121,60]]])
        result,kind = mc.missing_evidence(self.gray,analysis,job)
        self.assertEqual(kind,'source')
        self.assertEqual(result[104,180],12)
        result,kind = mc.missing_evidence(self.gray,dict(analysis,colour_vote=vote),job)
        self.assertEqual(kind,'parser-vote')
        self.assertEqual([result[t,60] for t in (3,30,110,220,330)],[10,0,12,1,3])
        self.assertEqual(labels[110,60],1)
        with self.assertRaises(ValueError):
            mc.missing_evidence(self.gray,dict(analysis,colour_vote=vote[:-1]),job)

    def test_checkpoint_remains_usable(self):
        Image.fromarray(self.gray).save(self.job['source'])
        self.job['source_hash'] = digest(Path(self.job['source']))
        Image.fromarray(self.rgb).save(self.root/'color.png')
        base = self.rgb.copy()
        base[130:160,:,1] = 113
        report = dict(mode='precise',version=ce.VERSION)
        analysis = dict(graph={'panels':[self.panel],'regions':[]},owners=self.empty,labels=self.empty)
        with patch.object(ce,'analyze',return_value=analysis), patch.object(
                ce,'render',return_value=(self.rgb,self.empty,report)), patch.object(
                context_color,'publish',return_value=(base,{})):
            out,_ = ce.publish_pass(self.gray,self.rgb,self.job,self.root,self.root,self.ctx,lambda:False)
        np.testing.assert_array_equal(out,base)
        self.assertIn('moss_fallback',self.job['color_pass'])
        self.assertEqual(self.job['color_pass']['mode'],'context')
        path = self.root/'color-engine/context-2.1.png'
        np.testing.assert_array_equal(np.array(Image.open(path)),base)
        self.assertEqual(digest(path),self.job['color_pass']['context_sha256'])


if __name__=='__main__':
    unittest.main()
