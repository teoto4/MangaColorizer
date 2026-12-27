"""Print finish checks use synthetic tones and original ink. No weights or user data."""

import json
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch
from dataclasses import replace

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import (press_finish as pf, moss_light as ml, press_edges as pe, press_foliage as fg,
                 press_sclera as scl, press_light as pl, press_swatches as sw,
                 press_pattern as pat, press_profiles as side, palette_memory as pm)
from mip.runtime import digest


def rgb(g):
    return cv2.cvtColor(g,cv2.COLOR_GRAY2RGB)


def on():
    return False


class Sheet(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root/'moss'/'plus'
        self.folder.mkdir(parents=True)
        g = np.full((224,176),221,np.uint8)
        cv2.rectangle(g,(4,4),(170,220),10,3)
        cv2.ellipse(g,(89,110),(62,86),25,0,360,121,-1)
        cv2.line(g,(2,66),(169,90),5,1)
        cv2.circle(g,(84,122),18,232,-1)
        cv2.putText(g,'Hi',(55,43),cv2.FONT_HERSHEY_SIMPLEX,.7,16,1,cv2.LINE_AA)
        lock = g<=32
        lock[:57] = True
        ink = np.zeros_like(g)
        img = rgb(g)
        img[~lock] = np.clip(img[~lock].astype(int)+[9,0,-12],0,255)
        self.panels = [dict(id='scene',rect=[4,4,173,220])]
        self.page = pf.Page(g,img,img.copy(),rgb(g),lock,ink,ink,ink,ink,[],
                            dict(panels=self.panels),dict(light=dict(rows=[])))
        self.checked = ml.inspect(g,img,img,lock,self.panels)
        self.precise = self.root/'precise.png'
        Image.fromarray(rgb(g)).save(self.precise)
        self.job = dict(personal_guidance=False,config=dict(format='PNG',moss_checks=True,
                        skin_consensus=True,print_finish=True,iris_profile=None,
                        fix_memory=False,character_studio=False))

    def test_rounding_preserves_all_luminances_including_saturated_hues(self):
        y = np.tile(np.arange(256,dtype='f'),(64,1))
        rng = np.random.default_rng(42)
        tint = rng.uniform(-464,464,(*y.shape,3)).astype('f')
        tint -= np.sum(tint*[.299,.587,.114],axis=2,keepdims=True)
        image = pl.exact(ml.gamut_map(y,tint),y)
        np.testing.assert_array_equal(ml.luma(image),y)

    def test_intentionally_lost_strokes_restored_on_margins_and_interior(self):
        p = self.page
        damaged = np.full_like(p.candidate,146)
        damaged[p.lock] = p.candidate[p.lock]
        reference = pe.geometry(p.g,p.context,p.candidate)
        self.assertGreater(pe.blocked(reference,ml.luma(damaged)).sum(),150)
        fixed,proof = pe.recover(p.g,p.context,p.candidate,p.lock,damaged,on)
        self.assertTrue(proof['projected'])
        self.assertFalse(pe.blocked(reference,ml.luma(fixed)).any())
        np.testing.assert_array_equal(fixed[p.lock],p.candidate[p.lock])
        with self.assertRaises(InterruptedError):
            pe.recover(p.g,p.context,p.candidate,p.lock,damaged,lambda:True)

    def test_page_transaction_preserves_context_and_locked_strokes(self):
        p = self.page
        before = p.candidate.copy()
        painted,checks,data = self.call()
        self.assertEqual(len(checks),2)
        self.assertTrue(all(c['passed'] for c in checks))
        np.testing.assert_array_equal(painted[p.lock],p.context[p.lock])
        np.testing.assert_array_equal(p.candidate,before)
        self.assertEqual(data['version'],pf.VERSION)
        self.assertEqual(data['precise'],digest(self.precise))
        self.assertEqual(data['changed'],int(np.any(painted!=before,axis=2).sum()))
        self.assertGreater(data['changed'],0)
        self.assertEqual(digest(self.folder/'press/prior.png'),data['prior'])
        with Image.open(self.folder/'press/prior.png') as im:
            np.testing.assert_array_equal(np.asarray(im),before)
        json.dumps(data,allow_nan=False)
        self.assertNotIn(str(self.root),json.dumps(data))

    def test_late_stop_keeps_finished_page_and_no_new_history(self):
        from mip import moss_plus
        prior = pm.Memory()
        warnings = {}
        def stop():
            raise InterruptedError()
        result,checks,log,state = moss_plus._last_complete(
            warnings,stop,self.page.candidate,self.checked,prior)
        self.assertIs(result,self.page.candidate)
        self.assertIs(checks,self.checked)
        self.assertIs(prior,state)
        self.assertEqual(log['status'],'interrupted')
        self.assertIn('1.4.1',warnings['press'])
        def refused():
            raise MemoryError()
        result,checks,log,state = moss_plus._last_complete(
            warnings,refused,self.page.candidate,self.checked,prior)
        self.assertIs(result,self.page.candidate)
        self.assertIs(checks,self.checked)
        self.assertIs(prior,state)
        self.assertEqual(log['status'],'insufficient-memory')

    def test_regions_from_either_text_detector_remain_unchanged(self):
        p = self.page
        self.job['boxes'] = [[], [[48,90,82,129]]]
        p.layout['texts'] = [dict(rect=[88,118,124,159])]
        out,_,log = self.call()
        self.assertEqual(log['text'],34*39+36*41)
        diff = np.any(out!=p.candidate,axis=2)
        self.assertFalse(diff[90:129,48:82].any())
        self.assertFalse(diff[118:159,88:124].any())
        self.assertTrue(diff.any())

    def call(self,stop=on):
        p = self.page
        return pf.refine(self.root,self.folder,p.g,p.context,p.candidate,p.lock,self.panels,
                         p.prior,p.mat,p.owners,p.claims,p.portraits,p.layout,p.reports,self.checked,
                         rgb(p.g),rgb(p.g),None,{},self.job,digest(self.precise),stop)

    def test_cancel_and_wrong_mode_are_early_exits(self):
        with self.assertRaises(InterruptedError):
            self.call(stop=lambda:True)
        for k,value in [('character_studio',True),('fix_memory',True),('print_finish',1),
                        ('moss_checks',False),('skin_consensus',False),('format','JPG')]:
            with patch.dict(self.job['config'],{k:value}),self.assertRaises(ValueError):
                self.call()
        with patch.dict(self.job,{'chapter':{'approved':True}}),self.assertRaises(ValueError):
            self.call()
        with patch.dict(self.job,{'personal_guidance':True}),self.assertRaises(ValueError):
            self.call()
        self.assertFalse((self.folder/'press').exists())

    def test_reject_stale_layer_or_altered_geometry(self):
        p = self.page
        with self.assertRaises(ValueError):
            pf._picture(self.precise,'a'*64,p.g.shape)
        with self.assertRaises(ValueError):
            pf._picture(self.precise,digest(self.precise),p.g.shape[::-1])
        with self.assertRaises(ValueError):
            pf.validate(p,self.checked[::-1],self.panels,p.candidate,p.lock)
        trials = p.candidate.copy()
        trials[70,67] = 224
        with self.assertRaises(ValueError):
            pf.validate(p,self.checked,self.panels,trials,np.ones_like(p.lock))

    def test_rewind_overlapping_local_edits_is_exact(self):
        p = self.page
        image = rgb(p.g)
        reports = {}
        for i,k in enumerate(('second','hands','consensus','seams','eyes')):
            path = self.folder/k/'prior.png'
            path.parent.mkdir()
            Image.fromarray(image).save(path)
            reports[k] = dict(prior=digest(path))
            if k=='eyes':
                reports[k]['pixels'] = 40
            elif k=='second':
                reports[k]['transfer'] = dict(changed=40)
            else:
                reports[k]['changed'] = 40
            image[112:116,60+i*5:70+i*5] += np.array([4,0,-10],int).astype('uint8')
        current = replace(p,candidate=image,reports=reports)
        prev,steps = pf.accepted(self.folder,current)
        self.assertEqual(int(prev.sum()),120)
        self.assertEqual(len(steps),5)
        reports['seams']['changed'] += 1
        with self.assertRaises(ValueError):
            pf.accepted(self.folder,current)
        reports['seams']['changed'] -= 1
        reports['hands']['prior'] = 'bad'
        with self.assertRaises(ValueError):
            pf.accepted(self.folder,current)

    def test_no_colour_invention_without_candidates(self):
        p = self.page
        x,m,log = scl.clean(p,[])
        self.assertIs(x,p.candidate)
        self.assertFalse(m.any())
        self.assertEqual(log,[])
        self.assertIsNone(scl.locus(dict(peak=.01),[],p.g.shape))
        self.assertFalse(fg.probability(dict(info={'tree':.63,'computer':.84,'outdoors':.60})))
        x,log = pf.wardrobe(p,p.candidate,None,None,None)
        self.assertIs(x,p.candidate)
        self.assertEqual(log['status'],'insufficient')

    def test_foliage_never_overrides_night_inset_or_subject(self):
        p = self.page
        first = dict(id='tree',box=[0,0,176,224],info={'tree':.79,'outdoors':.88})
        night = dict(first,id='dark',box=[78,80,139,145])
        g = p.g
        green = np.full((*g.shape,3),[48,175,55],np.uint8)
        base = np.full_like(green,[100,118,101])
        own = np.zeros_like(g)
        own[88:148,20:64] = 1
        p = replace(p,owners=own,precise=green,
                    reports=dict(light=dict(rows=[{'panel':'dark','light':'night'}])))
        out = fg.garden(p,base,[night,first])
        touched = np.any(out!=base,axis=2)
        self.assertGreater(int(touched.sum()),1000)
        self.assertFalse(touched[80:145,78:139].any())
        self.assertFalse(touched[own==1].any())
        self.assertFalse(touched[p.lock].any())
        np.testing.assert_array_equal(ml.luma(base),ml.luma(out))

    def test_colored_respects_owner_and_material_inside_one_flat_component(self):
        from types import SimpleNamespace
        from mip import press_borders as borders

        # A sleeve and an adjacent patch have identical printed tones and no separating stroke.
        # Supply a supported swatch directly to isolate expansion from decisions about identity.
        g = np.full((144, 208), 253, np.uint8)
        sleeve = np.s_[16:128, 18:146]
        patch = np.s_[42:77, 95:125]
        g[sleeve] = 161
        before = np.repeat(g[:, :, None], 3, axis=2)
        before[sleeve] = [179, 156, 140]
        target = before.copy()
        target[sleeve] = [123, 170, 212]
        materials = np.zeros_like(g)
        materials[sleeve] = 10
        owners = np.uint8(materials == 10)
        portraits = [dict(id='hero', frame='a'), dict(id='again', frame='b'),
                     dict(id='other', frame='a')]
        for failure in ('other_owner', 'unassigned', 'skin', 'hair', 'prior_skin',
                        'prior_hair', 'claimed_hair', 'lock', 'inset', 'weak', 'claim_only', 'object'):
            with self.subTest(failure=failure):
                panels = [dict(id='a', rect=[0, 0, 156, 144]),
                          dict(id='b', rect=[156, 0, 208, 144])]
                p = SimpleNamespace(g=g, candidate=before, precise=target,
                                    mat=materials.copy(), prior=materials.copy(),
                                    owners=owners.copy(), strength=np.uint8(owners * 220),
                                    claims=np.zeros_like(g), lock=np.zeros_like(g, bool),
                                    portraits=portraits, layout=dict(panels=panels),
                                    reports=dict(trace=dict(memory=dict(groups=[['hero','again']]))))
                if failure == 'other_owner':
                    p.owners[patch] = 3
                elif failure == 'unassigned':
                    p.owners[patch] = 0
                    p.strength[patch] = 0
                elif failure == 'weak':
                    p.strength[patch] = 0
                elif failure in ('skin', 'hair'):
                    p.mat[patch] = 1 if failure == 'skin' else 3
                elif failure in ('prior_skin', 'prior_hair', 'claimed_hair'):
                    p.prior[patch] = 1 if failure == 'prior_skin' else 3
                    if failure == 'claimed_hair':
                        p.claims[patch] = 3
                elif failure == 'claim_only':
                    p.claims[patch] = 4
                elif failure == 'object':
                    p.mat[patch] = 12
                elif failure == 'lock':
                    p.lock[patch] = True
                elif failure == 'inset':
                    panels.append(dict(id='inset', rect=[95, 42, 125, 77]))

                margin = np.full(g.shape, 0.65, np.float32)
                ids, regions = sw.surfaces(p, margin)
                self.assertEqual(len(regions), 1)
                row = regions[0]
                self.assertEqual(row['owner'], 1)
                votes = {row['id']: dict(anchor=row['id'], goal=row['goal'], gain=.60)}
                old = before.copy()
                painted = borders.colored(p, ids, regions, votes, before, margin)
                np.testing.assert_array_equal(before, old)
                np.testing.assert_array_equal(ml.luma(painted), ml.luma(before))
                diff = np.any(painted != before, axis=2)
                self.assertGreater(int(diff[35:105, 35:68].sum()), 500)
                self.assertFalse(diff[patch].any(), f'{failure}: {int(diff[patch].sum())} pixels')

    def test_colored_does_not_jump_ink_to_a_thin_strip(self):
        from types import SimpleNamespace
        from mip import press_borders as borders

        # A sleeve and a separate one-pixel trim share material, owner, panel and tone.
        # The trim has no seed of its own. A Euclidean nearest seed is two pixels away.
        g = np.full((144, 208), 253, np.uint8)
        sleeve = np.s_[16:128, 18:95]
        trim = np.s_[16:128, 96]
        g[sleeve] = g[trim] = 161
        g[:, 95] = 8
        before = np.repeat(g[:, :, None], 3, axis=2)
        before[g == 161] = [179, 156, 140]
        materials = np.uint8(g == 161) * 10
        p = SimpleNamespace(
            g=g, candidate=before, mat=materials, prior=materials, lock=g < 32,
            claims=np.zeros_like(g), owners=np.uint8(g == 161),
            strength=np.full_like(g, 220), portraits=[dict(id='hero', frame='a')],
            layout=dict(panels=[dict(id='a', rect=[0, 0, 208, 144])]),
        )
        ids = np.zeros_like(g, np.int32)
        ids[sleeve] = 1
        row = dict(id=1, owner=1, frame=1, pigment=[18, -5, -21], tone=[161] * 3,
                   mid=[56, 71], size=int((ids == 1).sum()))
        votes = {1: dict(anchor=1, goal=[-38, 9, 51], gain=.60)}
        margin = np.full(g.shape, .65, np.float32)
        old = before.copy()
        painted = borders.colored(p, ids, [row], votes, before, margin)
        np.testing.assert_array_equal(before, old)
        np.testing.assert_array_equal(ml.luma(painted), ml.luma(before))
        diff = np.any(painted != before, axis=2)
        self.assertGreater(int(diff[sleeve].sum()), 500)
        self.assertFalse(diff[:, 95:].any(), f'{int(diff[trim].sum())} pixels across ink')

    def test_one_predicted_eye_overlapping_a_second_abstaining_site_is_not_repainted(self):
        p = self.page
        boxes = [(slice(81,93),slice(41,57)),(slice(81,93),slice(49,65))]
        field = np.zeros((12,16),'f')
        def native(site,*args):
            return boxes[site['i']],(field,field,field,field)
        def adjust(page,initial,site,maps):
            if site['i']:return
            tile = initial[boxes[0]].copy()
            tile[3,12] = [218, 241, 134]
            return boxes[0],tile,dict(pixels=1),field>0
        pairs = [(dict(i=n,id=str(n)),None) for n in range(2)]
        with patch.object(scl.ir,'regions',return_value=[field]),patch.object(scl.ir,'native',native),patch.object(scl,'neutral',adjust):
            for order in [pairs,list(reversed(pairs))]:
                out,_,events = scl.clean(p,order)
                self.assertFalse(events)
                np.testing.assert_array_equal(out,p.candidate)

    def test_layout_does_not_read_only_the_other_person_to_colour_sleeve(self):
        p = self.page
        g = np.full_like(p.g,159)
        own = np.ones_like(g)
        own[:,133:] = 2
        cloth = np.full_like(g,10)
        right = rgb(g)
        right[own==1] = 255
        right[own==2] = [206,132,161]
        p = replace(p,g=g,candidate=rgb(g),mat=cloth,prior=cloth,owners=own,
                    lock=g<12,strength=np.full_like(g,221),precise=right,
                    portraits=[dict(frame='scene'),dict(frame='scene')])
        _,rows = sw.surfaces(p,np.ones(g.shape,'f'))
        self.assertFalse(rows)

    def test_wardrobe_rejects_different_owners_single_panel_or_flesh_goal(self):
        p = self.page
        ref = dict(id=30,size=1800,owner=1,votes=1.,confidence=.94,opposition=.01,
                   prior=.92,use=1.,tone=[122,153,191],pigment=[18,0,-12],strength=22,
                   goal=[45,-22,5],new=50,uncertain=4,error=8,mad=4,broad=9)
        b = dict(ref,id=31,size=1500,owner=2)
        portraits = [{'id':'a','frame':'one'},{'id':'b','frame':'two'}]
        p = replace(p,portraits=portraits)
        self.assertFalse(sw.swatches(p,[ref,b],None))
        p.reports['trace'] = dict(memory=dict(groups=[['a','b']]))
        self.assertEqual(set(sw.swatches(p,[ref,b],None)),{30,31})
        unknown = dict(ref,id=32,owner=0,frame=3,size=2500)
        self.assertEqual(set(sw.swatches(p,[ref,b,unknown],None)),{30,31})
        self.assertFalse(sw.swatches(p,[ref,dict(b,goal=[-45,22,-5])],None))
        self.assertFalse(sw.swatches(p,[ref,dict(b,goal=[30,1,-29])],None))
        portraits[1]['frame'] = 'one'
        self.assertFalse(sw.swatches(p,[ref,b],None))


    def test_profile_requires_two_distinct_original_pages_and_agreement(self):
        from types import SimpleNamespace
        def v(page,x,kind='donor',score=.8):
            return page,SimpleNamespace(goal=np.array(x),kind=kind,score=score)
        refs = {'a':v('1',[14,9]),'b':v('1',[12,10]),'c':v('2',[12,13]),
                'd':v('3',[-19,-19]),'e':v('2',[12,11],'transferred'),
                'f':v('3',[14,11],score=.45)}
        self.assertIsNone(side.consensus(['a','b','f','e'],refs))
        self.assertIsNone(side.consensus(['a','b','c','d'],refs))
        goal,seen = side.consensus(['a','b','c'],refs)
        self.assertEqual(len(seen),3)
        np.testing.assert_allclose(goal,[12.5,11.25])

    def scene(self):
        # A repeating coloured fastener under the same collar in two frames.
        g = np.full((307,394),252,np.uint8)
        prior = np.zeros_like(g)
        owners = np.zeros_like(g)
        faces,panels,lamps = [],[],[]
        for n in range(2):
            x = n*197
            f = str(n+1)
            g[145:176,x+78:x+118] = 148
            g[150:169,x+91] = 10
            prior[120:196,x+56:x+136] = 10
            owners[120:196,x+56:x+136] = n+1
            faces.append(dict(id='person'+f,page='here',frame=f,face=[x+39,19,x+151,138],
                              head_score=.81,face_score=.79))
            panels.append(dict(id=f,rect=[x,0,x+197,307]))
            lamps.append(dict(panel=f,light='interior'))
        groups = [['seen','again','person1','person2']]
        base = rgb(g)
        precise = base.copy()
        precise[g==148] = [224,116,112]
        sheet = pf.Page(g,base,base.copy(),precise,g<25,prior,prior,owners,np.zeros_like(g),
                        faces,dict(panels=panels),dict(trace=dict(memory=dict(groups=groups)),
                                                      light=dict(rows=lamps)),strength=np.uint8(owners>0)*224)
        field = np.where(prior==10,.53,.0).astype('f')
        _,rows = pat.bands(sheet,field,sheet.candidate)
        self.assertEqual(len(rows),2)
        past = [dict(rows[0],source=k,id=v,pigment=[73.,-28.,-46.])
                for k,v in [('chapter3','seen'),('chapter4','again')]]
        return sheet,field,rows,past

    def test_pattern_shine_cannot_jump_an_unbroken_ink_line(self):
        from types import SimpleNamespace

        # A bright ridge is 2 px from the last active point, but behind a full-height ink stroke.
        g = np.full((72, 96), 148, np.uint8)
        g[:, 40] = 8
        g[14:58, 41] = 207
        image = np.repeat(g[:, :, None], 3, axis=2)
        mat = np.full_like(g, 10)
        owners = np.ones_like(g)
        p = SimpleNamespace(g=g, lock=g < 32, mat=mat, prior=mat, claims=np.zeros_like(g),
                            owners=owners, strength=np.full_like(g, 220),
                            layout=dict(panels=[dict(id='scene', rect=[0, 0, 96, 72])]),
                            portraits=[dict(id='hero', frame='scene', face=[0, 0, 65, 60])])
        signs = np.zeros_like(g, dtype='int32')
        signs[15:57, 14:40] = 1
        rows = [dict(key=1, owner=1, id='hero', frame='scene', center=[27, 35],
                     tone=148, pigment=[0., 0., 0.])]
        chosen = {1: dict(goal=[73., -28., -46.])}
        field = np.full(g.shape, .60, np.float32)
        result, changes = pat.project(p, signs, rows, chosen, image, field)
        self.assertTrue(changes)
        np.testing.assert_array_equal(ml.luma(result), ml.luma(image))
        diff = np.any(result != image, axis=2)
        self.assertGreater(int(diff[:, :40].sum()), 500)
        self.assertFalse(diff[:, 40:].any(), f'{int(diff[:, 40:].sum())} pixels across ink')

    def test_pattern_no_asymmetric_or_ambiguous_pair(self):
        from types import SimpleNamespace

        # Two lookalike fasteners (one frame) each match a single fastener in a second frame.
        # Neither can use a peer that abstained because its choice was ambiguous.
        p = SimpleNamespace(portraits=[dict(id='A'), dict(id='B')],
                            reports=dict(trace=dict(memory=dict(groups=[['A','B','C','D']]))))
        base = dict(key=1, id='A', frame='left', source='current', light='interior',
                    tone=148, size=360, density=.8, scatter=1., coverage=.05,
                    scale=[.2, .2], position=[.3, .4], center=[30, 45],
                    pigment=[0., 0., 0.], alternate=[73., -28., -46.])
        peer = dict(base, key=2, id='B', frame='right', center=[142, 45])
        old = [dict(base, id=k, source=k, pigment=base['alternate']) for k in ('C', 'D')]
        self.assertEqual(set(pat.plan(p, [base, peer], old)), {1, 2})
        extra = dict(base, key=3, center=[60, 45])
        self.assertFalse(pat.plan(p, [base, peer, extra], old))
        self.assertFalse(pat.plan(p, [dict(base, alternate=[-73., 28., 46.]), peer], old))

    def test_accessory_requires_two_views_and_rejects_mixed_evidence(self):
        p,field,rows,past = self.scene()
        self.assertEqual(set(pat.plan(p,rows,past)),{1,2})
        self.assertFalse(pat.plan(p,rows[:1],past))
        self.assertFalse(pat.plan(p,rows,past[:1]))
        self.assertFalse(pat.plan(p,rows,[dict(t,source='one')for t in past]))
        self.assertFalse(pat.plan(p,[dict(t,alternate=[-14,-14,61])for t in rows],past))
        for change in (dict(tone=114),dict(light='night'),dict(id='somebody'),
                       dict(pigment=[-26,-9,84]),dict(coverage=.3,position=[1.,2.7])):
            self.assertFalse(pat.plan(p,rows,[past[0],dict(past[1],**change)]))
        q = replace(p,layout=dict(panels=p.layout['panels']+
                                   [dict(id='inset',rect=[71,117,129,195])]))
        _,after = pat.bands(q,field,q.candidate)
        self.assertEqual(len(after),1)
        self.assertFalse(pat.plan(q,after,past))

    def test_fabric_keeps_ink_luminosity_and_preceding_decisions(self):
        p,field,rows,past = self.scene()
        changed,log = pat.compare(p,field,p.candidate,past,np.zeros_like(p.lock))
        self.assertEqual(len(log['updates']),2)
        self.assertFalse(log['observed'])
        diff = np.any(changed!=p.candidate,axis=2)
        self.assertEqual(int(diff.sum()),log['changed'])
        self.assertGreater(log['changed'],1800)
        self.assertFalse(np.any(diff & (p.g!=148)))
        np.testing.assert_array_equal(ml.luma(p.candidate),ml.luma(changed))
        self.assertTrue(np.all(changed[diff,0]>changed[diff,1]))
        # One conflicting view vetoes the joint transfer.
        again,note = pat.compare(p,field,p.candidate,past,p.owners==1)
        self.assertEqual(note['changed'],0)
        self.assertIs(again,p.candidate)
        json.dumps(log,allow_nan=False)

    def test_earlier_palette_is_not_a_new_swatch(self):
        p,field,_,_ = self.scene()
        previous = p.candidate.copy()
        painted = p.candidate.copy()
        painted[p.g==148] = [224,116,112]
        q = replace(p,candidate=painted,unaltered=previous)
        _,duplicate = pat.compare(q,field,painted,[],np.zeros_like(p.lock))
        self.assertFalse(duplicate['observed'])
        _,original = pat.compare(replace(q,unaltered=painted),field,painted,[],np.zeros_like(p.lock))
        self.assertEqual(len(original['observed']),2)
        with self.assertRaises(InterruptedError):
            pat.bands(p,field,painted,stop=lambda:True)

    def test_same_page_cannot_supply_a_second_earlier_iris(self):
        old = dict(id='before',page='a',offset=7)
        now = dict(id='latest',page='b',offset=8)
        state = pm.Memory(8,((old,None,None),(now,None,None)))
        with patch.object(side.review,'_evidence',return_value={'before':1,'latest':2}):
            self.assertEqual(side.proofs(state,'v'),{'before':('a',1)})

    def test_chapter_history_uses_source_colours_only_and_rolls_back(self):
        p,field,rows,past = self.scene()
        before = pm.Memory()
        for i,row in enumerate(past):
            sample = dict(id=row['id'],page=row['source'])
            obs,_ = pm._records(before,row['source'],[sample],[None],[None])
            interim = pm._publish(before,obs)
            state = pat.publish(interim,row['source'],[row],'f1')
            self.assertNotIn('costume',interim.samples[-1][0])
            self.assertEqual(pat.evidence(state,'f1'),tuple(past[:i]))
            before = state
        prepared,_ = pm._records(state,'here',p.portraits,[None]*2,[None]*2)
        fresh = pm._publish(state,prepared)
        self.assertEqual(pat.evidence(fresh,'f1'),tuple(past))
        self.assertFalse(pat.evidence(fresh,'f2'))
        self.assertIsNone(pat.publish(None,'here',past,'f1'))
        self.assertIs(pat.publish(fresh,'here',past,None),fresh)
        for i in range(17):
            new,_ = pm._records(fresh,str(i),[],[],[])
            fresh = pm._publish(fresh,new)
        self.assertFalse(pat.evidence(fresh,'f1'))


if __name__=='__main__':
    unittest.main()
