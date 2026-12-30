"""Provider boundary, shared plan and memory tests. No credentials, models or network."""
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch, Mock
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parent))
import book_pairs as bp
import ai_color
import ai_memory
import book_context
import ai_plan
import fix_studio
import fix_library
import grok_transport
import manga_ai as ai
import moss_editions
from mip import fix_local as fx


def decision(**kwargs):
    d=dict(status='ok',reason='requested',owner='scene',part='mug',kind='object',
           color='#C92233',point_2d=[500,500],bbox_2d=[410,410,590,590],evidence='handle')
    d.update(kwargs)
    return d


def surface(**kw):
    d={k:'' for k in ai.SURFACE['properties']}
    d.update(owner='A',part='jacket',tone='navy',kind='garment',zone='upper',state='worn',
             at='near sleeve',evidence='cuff')
    return dict(d,**kw)


def answer(*objects):
    return dict(status='ok',reason='',synopsis='visit',uncertain='',scene='a visitor',
                frames=[dict(where='left',action='passing by',timeline='now',objects=list(objects),
                             location='',place_evidence='',fixtures=[])])


class Contracts(unittest.TestCase):
    def test_unknown_material_is_reviewed_and_transient_tone_is_not_sticky(self):
        liquid=surface(part='discharge',kind='fluid',state='visible',zone='',
                       tone='muted ochre',at='left streak',evidence='indistinct droplets')
        with self.assertRaisesRegex(ValueError,'состав'):
            ai_plan.compile_page(answer(liquid),dict(base_tones=[]),{},False)
        old=dict(owner='A',part='discharge',kind='fluid',tone='muted ochre')
        doc=answer(dict(liquid,tone='clear'))
        ctx,_=ai_plan.compile_page(doc,dict(base_tones=[old]),{},False)
        self.assertIn('clear',ctx['prompt'])
        self.assertEqual(book_context.palette([dict(number=1,observations=ctx['observations'])],2)['base_tones'],[])
        for material,tone in [('mud','earth brown'),('lemonade','pale yellow')]:
            ctx,_=ai_plan.compile_page(answer(dict(liquid,part=material,tone=tone)),dict(base_tones=[]),{},False)
            self.assertIn(tone,ctx['prompt'])

    def test_displaced_fabric_keeps_visible_edge_and_exposed_state(self):
        body=surface(part='skin',kind='body',zone='',bare='upper',state='visible',at='open shoulder')
        edge=surface(state='pulled_aside',at='behind shoulder')
        for group in ((body,edge),(edge,body)):
            doc=answer(*group)
            ctx,_=ai_plan.compile_page(doc,dict(base_tones=[]),{},False)
            self.assertIn('pulled aside',ctx['prompt'])
            self.assertIn('behind shoulder',ctx['prompt'])
            self.assertIn([['now','A','upper'],'bare'],ctx['wardrobe'])
        with self.assertRaises(ValueError):
            ai_plan.compile_page(answer(body,dict(edge,state='worn')),dict(base_tones=[]),{},False)
        with self.assertRaises(ValueError):
            ai_plan.compile_page(answer(body,edge),dict(base_tones=[]),{('now','a.jacket.garment'):'removed'},False)

    def test_partial_views_do_not_change_costume_identity_or_hidden_regions(self):
        dress=surface(part='coat',zone='both',tone='violet')
        doc=answer(dress)
        first=doc['frames'][0]
        doc['frames'].append(dict(first,where='right',objects=[dict(dress,zone='upper',tone='red')]))
        ctx,_=ai_plan.compile_page(doc,dict(base_tones=[]),{},False)
        self.assertEqual([(o['zone'],o['tone']) for o in ctx['observations']],
                         [('both','violet'),('upper','violet')])
        first['objects'][0]['zone']='lower'
        with self.assertRaises(ValueError):
            ai_plan.compile_page(doc,dict(base_tones=[]),{},False)
        first['objects'][0]['zone']='both'
        doc['frames'][1]['objects'].append(surface(part='skin',kind='body',zone='',bare='upper',state='visible'))
        with self.assertRaises(ValueError):
            ai_plan.compile_page(doc,dict(base_tones=[]),{},False)

    def test_place_requires_visible_evidence_and_specific_fixture(self):
        tile=surface(owner='scene',part='wall',kind='prop',zone='',state='visible',at='behind chair',tone='red')
        cup=dict(tile,part='cup',at='above table')
        user=answer(tile,cup)
        frame=user['frames'][0]
        frame.update(location='oak_hall',place_evidence='arched door',fixtures=['wall'])
        other=dict(frame,where='right',location='loft 2',place_evidence='round window')
        user['frames'].append(other)
        mem=dict(base_tones=[],locations=[dict(location='Oak hall',part=part,kind='prop',
                 tone='green',number=2,source='proposed') for part in ('wall','cup')])
        ctx,_=ai_plan.compile_page(user,mem,{},False)
        self.assertEqual([o['tone'] for o in ctx['observations']],['green','red','red','red'])
        self.assertEqual([o['prior_number'] for o in ctx['observations']],[2,None,None,None])
        self.assertIn('left, wall green',ctx['prompt'])
        self.assertIn('right, wall red',ctx['prompt'])
        for field,value in [('location','room'),('place_evidence',''),('fixtures',[])]:
            doc=dict(user,frames=[dict(frame,**{field:value})])
            result,_=ai_plan.compile_page(doc,mem,{},False)
            self.assertEqual(result['observations'][0]['tone'],'red')
            self.assertFalse(result['observations'][0]['fixed'])

    def test_same_location_across_panels_uses_first_baseline(self):
        obj=surface(owner='scene',kind='prop',part='tiled wall',zone='',state='visible',tone='teal')
        doc=answer(obj)
        first=doc['frames'][0]
        first.update(location='lobby 1',fixtures=['tiled wall'],place_evidence='sign')
        doc['frames'].append(dict(first,where='below',objects=[dict(obj,tone='red')]))
        ctx,_=ai_plan.compile_page(doc,dict(base_tones=[]),{},False)
        self.assertEqual([o['tone'] for o in ctx['observations']],['teal','teal'])

    def test_local_lookup_keeps_old_identity_outside_transport_limit(self):
        ob=dict(owner='A',part='jacket',kind='garment',tone='indigo')
        observations=[ob]+[dict(ob,owner='other'+str(i),tone='red') for i in range(49)]
        row=dict(number=1,observations=observations,accepted_fixes=[],synopsis='',palette='',panels='')
        brief=ai_memory.compact(dict(pages=[row]),2)
        self.assertEqual(len(brief['base_tones']),36)
        self.assertNotIn('A',[s['owner'] for s in brief['base_tones']])
        color=book_context.palette([row],2)
        ctx,_=ai_plan.compile_page(answer(surface()),color,{},False)
        self.assertEqual(ctx['observations'][0]['tone'],'indigo')
        self.assertEqual(ctx['observations'][0]['prior_number'],1)

    def test_analysis_and_repairs_share_book_only_identity_rule(self):
        for task in ('overview','page','fix','patch'):
            rules=ai.contract(task)['rules']
            self.assertIn('Не ищи персонажей в интернете',rules)
            self.assertIn('память этой книги',rules)
            self.assertIn('временный ID',rules)

    def test_same_transport_payload_and_private_images(self):
        image=Image.new('RGB',(90,60))
        image.info['secret']='hidden'
        calls=[]
        def record(d,files,prompt,cfg):
            self.assertEqual(files,['frame-0.png'])
            with Image.open(d/files[0]) as im:
                self.assertFalse(im.info)
            calls.append((prompt,cfg))
            return decision()
        with patch.dict(ai.TRANSPORTS,dict.fromkeys(ai.LABELS,record),clear=True):
            for name in ai.LABELS:
                self.assertEqual(ai.ask(name,'fix',{},[image]),decision())
        self.assertEqual(calls,[calls[0]]*3)

    def test_refusal_error_and_ambiguity_stop_here(self):
        other=Mock()
        im=Image.new('RGB',(80,80))
        for status in ('refused','uncertain','unknown',None):
            primary=Mock(return_value=decision(status=status))
            with patch.dict(ai.TRANSPORTS,dict(codex=primary,grok=other,local=other)):
                with self.assertRaises(ValueError):
                    ai.ask('codex','fix',{},[im])
                primary.assert_called_once()
                other.assert_not_called()
        with self.assertRaises(ValueError):
            ai.ask(None,'fix',{},[im])
        with self.assertRaises(ValueError):
            ai.ask('codex','fix',{},[im]*5)

    def test_billing_keys_are_not_inherited(self):
        with patch.dict(os.environ,OPENAI_API_KEY='x',XAI_API_KEY='x',GROK_API_KEY='x'):
            self.assertNotIn('OPENAI_API_KEY',ai.environment())
            for key in ('OPENAI_API_KEY','XAI_API_KEY','GROK_API_KEY'):
                self.assertNotIn(key,grok_transport.environment())

    def test_strict_acp(self):
        self.assertEqual(grok_transport.parse('\x60\x60\x60json\n{"ok":1}\n\x60\x60\x60'),{'ok':1})
        with self.assertRaises(ValueError):
            grok_transport.parse('notes {"ok":1}')

    def test_no_tool_grant(self):
        def message(**data):
            return json.dumps(data).encode()+b'\n'
        p=Mock(stdin=io.BytesIO(),stdout=io.BytesIO(b''.join([
            message(id=1,result=dict(agentCapabilities=dict(promptCapabilities=dict(image=True)))),
            message(id=2,result=dict(sessionId='test')),
            message(id=52,method='session/request_permission',params={}),
            message(method='session/update',params=dict(update=dict(sessionUpdate='agent_message_chunk',
                    content=dict(type='text',text='{"status":"ok"}')))),
            message(id=3,result=dict(stopReason='end_turn'))])))
        result=grok_transport.conversation(p,Path('.'),[],'test')
        self.assertEqual(result['status'],'ok')
        self.assertIn(b'cancelled',p.stdin.getvalue())
        self.assertNotIn(b'allowed',p.stdin.getvalue())

    def test_plan_continuity_without_false_confirmation(self):
        base=dict(base_tones=[dict(owner='A',part='jacket',kind='garment',tone='plum')])
        ctx,_=ai_plan.compile_page(answer(surface(cover='not available')),base,{},False)
        self.assertIn('plum',ctx['prompt'])
        self.assertEqual(ctx['observations'][0]['source'],'proposed')
        ctx,_=ai_plan.compile_page(answer(surface(cover='same cuff')),base,{},True)
        self.assertEqual(ctx['observations'][0]['source'],'cover')
        self.assertIn('navy',ctx['prompt'])

    def test_long_plan_keeps_tones_and_frame_specific_outfits(self):
        ans=answer(surface(),surface(kind='body',part='hair',tone='amber',state='visible',zone='',
                                     at='long wave '*120))
        ans['frames'].append(dict(where='right',timeline='before',action='earlier',
                                  objects=[surface(part='coat',tone='red')]))
        ctx,_=ai_plan.compile_page(ans,dict(base_tones=[]),{},False)
        self.assertLessEqual(len(ctx['prompt']),1024)
        for word in ('left','right','red','navy','amber'):
            self.assertIn(word,ctx['prompt'])
        self.assertEqual(len(ctx['observations']),3)

    def test_long_plan_keeps_late_skin_location_ahead_of_scenery(self):
        body=surface(part='skin',tone='warm ivory',kind='body',zone='',state='visible',
                     at='arm below cuff')
        background=surface(owner='scene',part='trees',tone='forest green',kind='prop',
                           zone='',state='visible',at='on the hill '*120)
        ans=answer(body,background)
        ans['frames'].append(dict(where='lower right',timeline='now',action='second angle',
                                  objects=[dict(body,at='neck above collar')]))
        ctx,_=ai_plan.compile_page(ans,dict(base_tones=[]),{},False)
        text=ctx['prompt']
        self.assertLessEqual(len(text),1024)
        self.assertIn('lower right, A warm ivory skin neck above collar',text)
        self.assertIn('arm below cuff',text)
        self.assertIn('forest green trees',text)
        self.assertEqual(len(ctx['observations']),3)

    def test_crowded_panels_keep_exposed_state_and_displaced_cloth_scoped(self):
        body=surface(part='skin',tone='warm ivory',kind='body',zone='',bare='upper',
                     state='visible',at='exposed shoulder')
        edge=surface(state='pulled_aside',at='behind left arm')
        doc=answer(body,edge)
        for n in range(1,9):
            doc['frames'].append(dict(where='panel '+str(n),timeline='now',action='walk',
                objects=[body,edge,surface(part='hair',kind='body',tone='auburn',
                    state='visible',zone='',at='curl near the ear')]))
        ctx,_=ai_plan.compile_page(doc,dict(base_tones=[]),{},False)
        text=ctx['prompt']
        self.assertLessEqual(len(text),1024)
        self.assertEqual(text.count('bare'),9)
        self.assertEqual(text.count('pulled aside behind left arm'),9)
        self.assertIn('panel 8',text)
        self.assertEqual(len(ctx['observations']),26)

    def test_strip_of_fabric_reconnects_but_ink_protection_and_edge_hold(self):
        image=np.full((50,64,3),[196,68,72],dtype=np.uint8)
        silhouette=np.zeros(image.shape[:2],bool)
        silhouette[7:41,5:53]=True
        filtered=silhouette.copy()
        filtered[:23]=False
        protected=np.zeros_like(filtered)
        protected[14,17]=True
        image[11,15]=[12,12,12]
        image[17,17]=[18,88,203]
        result=fx._continuous_cloth(image,protected,silhouette,filtered,[20,31],.92)
        self.assertTrue(result[15,20])
        self.assertFalse(result[14,17] or result[11,15] or result[17,17])
        self.assertFalse((result&~silhouette).any())
        self.assertTrue(np.all(result[filtered]))
        for mode in ('low score','multiple colours','neutral'):
            other=image.copy()
            if mode=='multiple colours':
                other[:22]=[25,184,30]
            if mode=='neutral':
                other[:]=135
            score=.6 if mode=='low score' else .94
            self.assertTrue(np.array_equal(filtered,fx._continuous_cloth(
                other,protected,silhouette,filtered,[20,31],score)))

    def test_whole_ornament_preserves_matching_setting(self):
        im=np.full((20,20,3),[193,152,45],dtype=np.uint8)
        mask=np.ones((20,20),bool)
        im[5:15,5:15]=[57,142,100]
        focus=fx._insert(im,mask,[10,10],'dcab44')
        self.assertEqual(focus.sum(),100)
        self.assertFalse(focus[3,3])

    def test_wrong_seed_never_silently_changes_another_object(self):
        arr=np.zeros((100,100,3),np.uint8)
        m=np.zeros(arr.shape[:2],bool)
        m[4:21,4:21]=True
        loc=dict(point=[52,52],box=[2,2,70,70])
        with patch.object(fx,'select',return_value=(m,{'score':.99})):
            with self.assertRaises(ValueError):
                fx._guided_mask(arr,m,loc,'object',[],None,None,False,'cup','ff3021',
                                dict(location=loc),False)


class Workflow(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(bp,'ROOT',self.root))
        self.enterContext(patch.object(ai_color.release,'ROOT',self.root))
        self.enterContext(patch.object(bp,'detector',return_value=None))
        self.enterContext(patch.object(bp.layout,'layout',return_value=[[(0,0,320,350)],[]]))
        self.book='Paper'
        src=self.root/'input'/self.book
        src.mkdir(parents=True)
        gray=np.random.default_rng(59).integers(50,218,size=(350,320),dtype=np.uint8)
        for j in ('1','2','3'):
            Image.fromarray(gray).save(src/(j+'.png'))
        self.base=bp.folder(self.book)
        self.rows=bp.inventory(self.root/'input',self.book)
        out=self.root/'Logs/photo.png'
        out.parent.mkdir()
        Image.fromarray(np.stack([gray-20,gray,gray+25],axis=2)).save(out)
        self.raw=dict(file='Logs/photo.png',sha256=bp.digest(out))

    def test_directed_pair_uses_cache_and_never_advises_on_read(self):
        def ask(provider,task,data,imgs):
            if task=='overview':
                self.assertEqual(data['order'],[1,3])
                return dict(status='ok',reason='',summary='book',cast=[],continuity='')
            self.assertEqual(data['images'],['current original'])
            return answer(surface())
        with (patch.object(ai,'ask',side_effect=ask) as called,
              patch.object(ai_color,'render',return_value=self.raw) as rendered):
            for _ in range(2):
                result=moss_editions.run(self.book,self.rows,[0,2],'pair',advisor='codex')
                self.assertEqual(len(result['files']),2)
            self.assertEqual(called.call_count,3)
            self.assertEqual(rendered.call_count,2)
            self.assertEqual(len(json.loads((self.base/'Memory.json').read_bytes())['pages']),2)

    def test_adviser_change_after_losing_job_cache(self):
        summary=dict(status='ok',reason='',summary='Meeting in a cafe',continuity='day',
                     cast=[dict(owner='A',traits='hat',colors='navy')])
        def wall(tone):
            doc=answer(surface(),surface(owner='scene',part='counter',kind='prop',zone='',
                                        state='visible',tone=tone,at='at window'))
            doc['frames'][0].update(location='station cafe',place_evidence='clock',fixtures=['counter'])
            return doc
        def first(provider,task,data,imgs):
            if task=='overview':
                return summary
            if data['number']==2:
                raise ai.Unavailable('offline')
            return wall('mint')
        with patch.object(ai,'ask',side_effect=first),patch.object(ai_color,'render',return_value=self.raw):
            with self.assertRaises(ai.Unavailable):
                moss_editions.run(self.book,self.rows,[0,1,2],'pair',advisor='codex')
        initial=bp.read_page(self.base,'1')
        # Simulate another installation without the job cache or the derived memory index.
        (self.root/'Logs/manga-ai').rename(self.root/'disabled-log')
        (self.base/'Memory.json').rename(self.root/'disabled-memory.json')
        def second(provider,task,data,imgs):
            self.assertEqual((provider,task),('grok','page'))
            self.assertEqual(data['story'][0]['summary'],summary['summary'])
            self.assertEqual(data['cast'],summary['cast'])
            self.assertEqual(data['memory']['locations'][0]['tone'],'mint')
            self.assertEqual(data['memory']['outfit_examples'][0]['evidence'],'cuff')
            return wall('yellow')
        with patch.object(ai,'ask',side_effect=second) as calls,patch.object(ai_color,'render',return_value=self.raw) as paint:
            result=moss_editions.run(self.book,self.rows,[0,1,2],'pair',advisor='grok')
        self.assertEqual((len(result['files']),calls.call_count,paint.call_count),(3,2,2))
        self.assertEqual(bp.read_page(self.base,'1'),initial)
        mem=json.loads((self.base/'Memory.json').read_bytes())
        self.assertEqual(mem['outline']['provider'],'codex')
        self.assertEqual([r['provider'] for r in mem['pages']],['codex','grok','grok'])
        self.assertEqual(mem['palette_index']['locations'][0]['tone'],'mint')
        self.assertEqual(mem['pages'][1]['observations'][1]['prior_number'],1)
        self.assertIsNone(book_context.best(bp.edition_folder(self.book,'B'),rows=self.rows,selected=[0]))
        changed=list(self.rows)
        changed[1]=dict(changed[1],scan=dict(changed[1]['scan'],sha256='a'*64))
        self.assertIsNone(book_context.best(self.base,rows=changed,selected=[0]))
        saved=next((self.base/'.context').glob('*.json'))
        saved.write_bytes(saved.read_bytes().replace(b'cafe',b'park'))
        with self.assertRaises(ValueError):
            ai_memory.rebuild(self.base)

    def test_refused_page_has_a_marker_and_is_not_forwarded(self):
        def ask(provider,task,data,imgs):
            self.assertEqual(provider,'codex')
            if task=='overview':
                return dict(status='ok',reason='',summary='walk',cast=[],continuity='')
            if data['number']==2:
                raise ai.AnalysisRefused('refusal')
            if data['number']==3:
                self.assertEqual(data['images'],['current original'])
                self.assertEqual(data['story'],[])
                self.assertEqual(data['memory']['story'],[])
                self.assertEqual(len(data['memory']['nearby']),1)
            return answer(surface())
        with patch.object(ai,'ask',side_effect=ask),patch.object(ai_color,'render',return_value=self.raw) as render:
            out=moss_editions.run(self.book,self.rows,[0,1,2],'pair',advisor='codex',edition='v2')
        self.assertEqual(out['skipped'],[1])
        self.assertEqual(render.call_count,2)
        base=bp.edition_folder(self.book,'v2')
        self.assertFalse((base/'Original/2.png').exists())
        self.assertEqual(ai_memory.snapshot(base)['attention'][0]['name'],'2')
        self.assertIsNone(book_context.best(base,rows=self.rows,selected=[0,2]))
        self.assertNotIn('outline',ai_memory.snapshot(base))
        with self.assertRaises(ValueError):
            bp.activate(self.book,'v2')
        self.assertEqual(bp.activate(self.book,'v2',acknowledge_skips=True),base)
        with patch.object(ai,'ask',side_effect=AssertionError('unexpected transfer')):
            again=moss_editions.run(self.book,self.rows,[1],'pair',advisor='grok')
            self.assertEqual(again['skipped'],[1])
            self.assertEqual(again['files'],{})

    def test_cache_only_and_pause(self):
        with patch.object(ai,'ask') as called:
            self.assertEqual(moss_editions.run(self.book,self.rows,[1],'pair',cached_only=True,
                                               advisor='codex')['skipped'],[1])
            self.assertTrue(moss_editions.run(self.book,self.rows,[1],'pair',
                                             advisor='codex',stop=lambda:True)['paused'])
            called.assert_not_called()

    def test_preview_click_and_undo(self):
        rec=bp.publish(self.rows[0]['scan'],self.raw)
        studio=fix_studio.Studio(self.base)
        req=dict(view='Remake',index=0,before=rec['Remake'],text='cup',point=[160,175])
        with self.assertRaises(ValueError):
            studio.handle('preview',req)
        req['provider']='codex'
        mask=np.zeros((350,320),bool)
        mask[128:188,120:195]=True
        with (patch.object(ai,'ask',return_value=decision()) as asked,
              patch.object(fx,'weights',return_value={'sample':'synthetic'}),
              patch.object(fx,'select',return_value=(mask,dict(score=.92,segmenter='sample')))):
            pre=studio.handle('preview',req)[0]
            asked.assert_called_once()
            self.assertEqual(pre['provider'],'codex')
            self.assertEqual(asked.call_args.args[2]['point'],[500,500])
        def changes():
            return studio.handle('memory',None)[0]['pages'][0]['accepted_fixes']
        self.assertFalse(changes())
        rec=studio.commit(dict(req,token=pre['token']))
        self.assertEqual(changes()[0]['provider'],'codex')
        self.assertEqual(studio.undo(dict(req,before=rec['key']))['key'],req['before'])
        self.assertFalse(changes())

    def test_book_index_has_no_cloud_side_effect(self):
        bp.publish(self.rows[0]['scan'],self.raw)
        with patch.object(ai,'ask') as asked:
            lib=fix_library.Library()
            self.assertIn(self.book.encode(),lib.handle('',None)[0])
            self.assertIn(b'Fix',lib.handle('b/'+next(iter(lib.paths))+'/',None)[0])
            asked.assert_not_called()

    def test_unknown_memory_not_overwritten(self):
        self.base.mkdir(parents=True)
        p=self.base/'Memory.json'
        p.write_bytes(b'{}')
        self.assertTrue(ai_memory.remember(self.base))
        self.assertEqual(p.read_bytes(),b'{}')

    def test_invalid_prior_plan_cache(self):
        p=self.root/'test.json'
        p.write_text('{"value":{}, "sha256":"wrong"}')
        with self.assertRaises(ValueError):
            ai_color.cached(p,lambda:None)

    def test_achromatic_review_happens_once(self):
        ask=Mock(side_effect=[answer(surface(tone='gray')),answer(surface(tone='teal'))])
        result=ai_plan.analyze(self.rows,0,[0],[],dict(pages=[]),'local',ask=ask)
        self.assertEqual(ask.call_count,2)
        self.assertIn('teal',result['prompt'])
