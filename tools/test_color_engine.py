"""Colour engine contract checks. Synthetic scans, loopback and temporary SQLite only."""
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import urllib.request
import urllib.error
from urllib.parse import urlsplit

import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import guide
import editor
import review
import paint
from mip import color_engine as ce, color_sources as cs, color_panels as cp
from benchmark_color import measure, matches


class Engine(unittest.TestCase):
    def setUp(self):
        self.gray=np.full((100,120),165,np.uint8)
        self.gray[20:40,20:30]=22
        self.gray[18:24,84:103]=7
        self.rgb=np.full((100,120,3),[190,147,120],np.uint8)
        self.rgb[self.gray<=32]=self.gray[self.gray<=32,None]
        self.panel=dict(rect=[0,0,120,100],legacy=0,id='frame',method='detector',reading_order=1)
        self.job=dict(boxes=[[],[]],source_hash='sha',source='input/one/test.png',
                      chapter=dict(guide=dict(scene={},cast=[],areas=[])),config={})

    def test_control(self):
        self.assertEqual(ce.options({}),('legacy','flux'))
        cfg=dict(mode='chapter',chapter_review=True)
        self.assertEqual(ce.options(cfg,'artistic','color-unet'),('artistic','color-unet'))
        self.assertIs(paint.backend('flux'),paint.flux)
        for args in [({},'precise'),(cfg,'x'),(cfg,'precise','?')]:
            with self.assertRaises(ValueError):
                ce.options(*args)

    def test_two_views(self):
        self.gray[1:99,65:68]=0
        row=dict(rect=[1,1,55,99],legacy=0,method='detector')
        mirror=('mirror',[66,0,115,98],.62)
        wide=('wide',[66,1,116,99],.5)
        self.assertEqual(len(cp.reconcile(self.gray,[row],[mirror])),1)
        self.assertEqual(len(cp.reconcile(self.gray,[row],[mirror,wide])),2)
        self.assertEqual(matches([row['rect']],[row['rect']]*2)['correct'],1)

    def test_no_assumption_from_untrusted_portrait(self):
        class Repo:
            def load(self,work):
                return 5,dict(cards={'a':dict(main='asset',approved=False)})
        for rev in [4,5]:
            with self.assertRaises(ValueError):
                cs.reference(Repo(),'A',dict(revision=rev,work='A',character='a',asset='asset'),{},'sha',{},None)
        self.assertIsNone(cs.chip('red shirt with black tie','cloth'))
        self.assertEqual(cs.chip('белая рубашка','cloth'),cs.chip('white shirt','cloth'))
        self.assertEqual(cs.outfit_key(dict(outfit='белая рубашка')),cs.outfit_key(dict(outfit='white shirt')))
        self.assertFalse(np.array_equal(ce.lit([7,20],'night'),ce.lit([7,20],'day')))

    def test_previous_panel(self):
        ctx=cs.Context()
        ctx.begin(self.job)
        key=('a','','hair','daylight')
        a=('p1','a')
        b=('p1','b')
        values={key:[(a,[7,20]),(a,[7,19])]}
        self.assertIsNone(ctx.target(key,b,values))
        values[key].append((b,[8,21]))
        ctx.remember(values,{key:'v1'})
        self.job['chapter']['segment']=1
        ctx.begin(self.job)
        self.assertIsNone(ctx.target(key,('p2','a'),{},'v2'))
        self.assertTrue(ctx.target(key,('p2','a'),{},'v1')['prior'])
        self.assertIsNone(ctx.target(('a','','hair','night'),('p2','a'),{},'v1'))
        self.job['independent']=True
        ctx.begin(self.job)
        self.assertIsNone(ctx.target(key,('p2','a'),{},'v1'))

    def test_disagreeing_neighbors(self):
        ctx=cs.Context()
        self.assertIsNone(ctx.target('x',('p','3'),{'x':[(('p','1'),[25,12]),(('p','2'),[-26,9])]}))

    def test_strict_identity_pair(self):
        strong=np.array([[np.inf,.04,.18],[.04,np.inf,.13],[.18,.13,np.inf]])
        self.assertTrue(cs.pair_supported(0,1,[strong,strong]))
        for value in [.03,.048]:
            rival=strong.copy()
            rival[1,2]=value
            self.assertFalse(cs.pair_supported(0,1,[strong,rival]))
        weak=strong.copy()
        weak[0,1]=.06
        self.assertFalse(cs.pair_supported(0,1,[weak,strong]))

    def test_automatic_hair_conflict(self):
        ctx=cs.Context()
        self.job['chapter']['guide']['scene']={'light':'daylight'}
        self.job['config']['personal_guidance']=False
        rgb=self.rgb.copy()
        rgb[:,:60]=[87,100,175]
        rgb[:,60:]=[203,130,70]
        panels=[dict(id='left',reading_order=2,rect=[0,0,60,100]),
                dict(id='right',reading_order=1,rect=[60,0,120,100])]
        labels=np.ones_like(self.gray,np.uint16)
        labels[:,60:]=2
        people={i:dict(automatic=True,identity='auto-1',paired=[.04,.04],palette={}) for i in (1,2)}
        regions=[dict(material='hair',id=str(i),label=i,panel=p['id'],rect=p['rect'],agreement=.93,pixels=6000)
                 for i,p in enumerate(panels,1)]
        a=dict(graph=dict(panels=panels),live=dict(regions=regions),people=people,labels=labels,owners=labels)
        free=self.gray<=32
        plan,_,_=ce.plan_regions(self.gray,rgb,self.job,a,ctx,free)
        self.assertEqual(plan[0]['target']['origin'],'matched-view')
        self.assertNotIn('target',plan[1])
        result,_=ce.apply_regions(self.gray,rgb,free,a,plan)
        self.assertTrue(np.array_equal(result[:,60:],rgb[:,60:]))
        self.assertGreater(int(result[80,20,0]),int(result[80,20,2]))
        self.job['review_scene']={'cut':'cut'}
        ctx.begin(self.job)
        self.assertFalse(ctx.tracks)

    def test_connected_garments(self):
        labels=np.ones_like(self.gray,np.uint16)
        apps=[]; claims={}; observations={}
        for i in [0,1]:
            face=[10+60*i,0,23+60*i,8]
            apps.append(dict(id=str(i),face=face,panel='p'))
            observations[tuple(face)]=dict(identity=str(i),face=face)
            m=np.zeros_like(labels,bool)
            m[:,50*i:70+50*i]=True
            claims[str(i)]=dict(rect=self.panel['rect'],skin=m,hair=m,textile=m)
        region=dict(material='cloth',label=1,owner=None,agreement=.9,rect=self.panel['rect'],panel='p')
        graph=dict(regions=[region],appearances=apps)
        owners,_=ce.appearance_map(graph,labels,observations,claims)
        self.assertEqual(owners[50,[15,60,98]].tolist(),[1,0,2])
        region['owner_status']='confirmed'
        self.assertFalse(ce.appearance_map(graph,labels,observations,claims)[0].any())
        region['owner']='1'
        self.assertTrue((ce.appearance_map(graph,labels,observations,claims)[0]==2).all())

    def test_protection_and_both_modes(self):
        self.job['chapter']['guide']['areas']=[dict(kind='keep',rect=[40,35,76,80])]
        self.job['review']=dict(patches=[dict(rect=[80,45,95,60])])
        lock=ce.protected(self.gray,self.job)
        analysis=dict(owners=np.zeros_like(self.gray),graph=dict(panels=[self.panel]),live=dict(regions=[]),
                      people={},notes=[])
        results=[]
        for mode in ('precise','artistic'):
            a,targets,report=ce.render(self.gray,self.rgb,self.rgb,self.job,analysis,cs.Context(),mode,second=False)
            self.assertTrue(np.array_equal(a[lock],self.rgb[lock]))
            self.assertFalse(targets.any())
            self.assertEqual(report['ink_errors'],0)
            self.assertTrue(np.array_equal(a[35:80,40:76],self.rgb[35:80,40:76]))
            results.append(a)
        self.assertFalse(np.array_equal(*results))
        with self.assertRaises(InterruptedError):
            ce.render(self.gray,self.rgb,self.rgb,self.job,analysis,cs.Context(),'precise',stop=lambda:True,second=False)
        with self.assertRaises(ValueError):
            ce.validate(self.gray,self.rgb,np.zeros_like(self.rgb),lock,[self.panel],'precise')

    def test_panel_rollback(self):
        base=np.stack([self.gray]*3,axis=-1)
        bad=base.copy()
        bad[self.gray>32]=10
        rows=ce.validate(self.gray,base,bad,self.gray<=32,[self.panel],'precise')
        self.assertTrue(rows[0]['fallback'])
        self.assertTrue(np.array_equal(bad,base))
        case=dict(colors=[],text=[self.panel['rect']],panels=[self.panel['rect']])
        m=measure(self.gray,base,case,{})
        self.assertEqual((m['text'][0],m['panels'][0]['detail'],m['ink']),(0.,0.,0))

    def test_publish_fallback_or_anchor(self):
        for approved in (False,True):
            with tempfile.TemporaryDirectory() as name:
                root=Path(name)
                rec=root/'record'
                rec.mkdir()
                src=root/'source.png'
                Image.fromarray(self.gray).save(src)
                j=dict(self.job,source=str(src),chapter=dict(approved=approved),
                       color_engine='precise',config={},seconds=1.)
                with patch.object(review.s,'session'),patch.object(review,'inspect',return_value=dict(job=j,record=rec)), \
                     patch.object(review,'sequence'),patch.object(review,'palette'),patch.object(review,'process',return_value=self.rgb), \
                     patch.object(ce,'publish_pass',side_effect=ValueError('bad input')) as render:
                    self.assertEqual(review.publish([(rec,j,root/'out')],root,paint.read),0)
                self.assertEqual(render.call_count,int(not approved))
                self.assertEqual('color_fallback' in j,not approved)
                with Image.open(j['output']) as f:
                    self.assertTrue(np.array_equal(np.array(f),self.rgb))

    def test_clean_session_blocks_stale_answers(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            for sub in ('input','cache','Config'):
                (root/sub).mkdir()
            (root/'Config/settings.json').write_text('{"personal_guidance":false}',encoding='utf8')
            (root/'cache/last.json').write_text('{"group":".","names":["a.png"]}',encoding='utf8')
            Image.fromarray(self.gray).save(root/'input/a.png')
            session=guide.Session(root/'input',root/'out',root/'cache')
            session.choose('.',['a.png'])
            self.assertFalse(session.personal)
            self.assertIsNone(session.preset)
            self.assertIsNone(session.saved_selection())
            with self.assertRaises(ValueError):session.save({})
            with self.assertRaises(ValueError):session.prepare()
            with patch.object(session,'process') as run:
                session.automatic()
                run.assert_called_once_with(None,use_studio=False)
            self.job['source']=str(root/'input/a.png')
            self.job['chapter']['guide']['cast']=[{'studio':{'revision':'old'}}]
            self.job['config']['personal_guidance']=False
            with patch.object(cs,'Studio',side_effect=AssertionError('unexpected read')):
                tmp,people,notes=cs.prepare(self.gray,self.job,root,{})
            self.assertFalse(tmp['chapter']['guide']['cast'] or people or notes)

    def test_clean_fix_saves_file_only(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            (root/'Config').mkdir()
            (root/'Config/settings.json').write_text('{"personal_guidance":false}',encoding='utf8')
            result=root/'Result'
            result.mkdir()
            Image.fromarray(self.rgb).save(result/'a.png')
            ready=threading.Event()
            state={}
            def report(url,*args,**kwargs):
                if url.startswith('http://'):
                    state['url']=url
                    ready.set()
            def post(route,data):
                origin='http://'+urlsplit(state['url']).netloc
                req=urllib.request.Request(state['url']+route,data,headers={'Origin':origin,'X-Editor':'1','X-Remember':'yes'})
                with urllib.request.urlopen(req,timeout=4) as r:
                    return json.load(r)
            with patch.object(editor,'ROOT',root),patch.object(editor,'print',report), \
                    patch.object(editor,'frames',return_value=[]),patch('repair.ROOT',root):
                thread=threading.Thread(target=editor.serve,args=(result,False),daemon=True)
                thread.start()
                self.assertTrue(ready.wait(5))
                try:
                    with urllib.request.urlopen(state['url']+'settings',timeout=4) as response:
                        self.assertFalse(json.load(response)['personal'])
                    for op in ('anchor','graph-owner'):
                        with self.assertRaises(urllib.error.HTTPError) as err:
                            post(op+'/0',b'{}')
                        self.assertEqual(err.exception.code,409)
                    msg=post('save/0',editor.png(self.rgb))
                    self.assertEqual(msg['learned'],0)
                    self.assertTrue((result/msg['name']).is_file())
                    self.assertFalse((root/'Logs').exists())
                finally:
                    post('close',b'')
                    thread.join(5)

    def test_loopback_selection(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            folder=root/'input'
            folder.mkdir()
            Image.fromarray(self.gray).save(folder/'a.png')
            session=guide.Session(folder,root/'out',root/'cache')
            saved=guide.ThreadingHTTPServer
            ready=threading.Event()
            state={}
            def make(*args):
                state['server']=saved(*args)
                return state['server']
            def report(url,**kwargs):
                state['url']=url
                ready.set()
            with patch.object(guide,'ThreadingHTTPServer',make),patch.object(guide,'print',report),patch.object(session,'start') as start:
                thread=threading.Thread(target=guide.serve,args=(session,False),daemon=True)
                thread.start()
                self.assertTrue(ready.wait(5))
                url=state['url']
                try:
                    with urllib.request.urlopen(url+'pick',timeout=3) as r:
                        self.assertIn('color_engine',json.load(r))
                    for route in ['scan','automatic']:
                        data=dict(group='.',names=['a.png'],mode='single',color_engine='precise',color_generator='color-unet')
                        req=urllib.request.Request(url+route,json.dumps(data).encode(),headers={'Origin':'http://'+urlsplit(url).netloc,'X-Guide':'1'})
                        with urllib.request.urlopen(req,timeout=3) as r:
                            self.assertEqual(r.status,200)
                        self.assertEqual(session.color_options,dict(color_engine='precise',color_generator='color-unet'))
                    self.assertEqual(start.call_count,2)
                    (root/'Config').mkdir(exist_ok=True)
                    config = dict(mode='chapter',chapter_review=True,personal_guidance=False)
                    (root/'Config/settings.json').write_text(json.dumps(config),encoding='utf8')
                    session.personal=False
                    with patch.object(guide,'ROOT',root):
                        data.update(color_engine='context',color_generator='flux')
                        req=urllib.request.Request(url+'automatic',json.dumps(data).encode(),
                            headers={'Origin':'http://'+urlsplit(url).netloc,'X-Guide':'1'})
                        with urllib.request.urlopen(req,timeout=3) as r:
                            self.assertEqual(r.status,200)
                        self.assertEqual(session.color_options,dict(color_engine='context',color_generator='flux'))
                        self.assertEqual(start.call_count,3)
                finally:
                    state['server'].shutdown()
                    thread.join(5)


if __name__=='__main__':
    unittest.main()
