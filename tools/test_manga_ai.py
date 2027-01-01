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
import plan_check
import dialogue_detail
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
    d['rgb']={'blue':'#0000FF','red':'#FF0000','teal':'#008080','gray':'#808080',
              'navy':'#000080'}.get(kw.get('tone','navy'),'#AC8862')
    return dict(d,**kw)


def answer(*objects):
    return dict(status='ok',reason='',names=[],event='visit',synopsis='visit',uncertain='',scene='a visitor',
                frames=[dict(where='left',action='passing by',timeline='now',objects=list(objects),
                             location='',place_evidence='',fixtures=[])])


class Contracts(unittest.TestCase):
    def test_only_mixed_panel_scales_propose_an_independent_setting_read(self):
        sizes=(1000,1200)
        wide=(0,810,480,990)
        large=(480,0,999,720)
        inset=(20,700,140,1100)
        self.assertEqual(plan_check.establishing_views([large,inset],sizes),[])
        self.assertEqual(plan_check.establishing_views([inset,wide],sizes),[])
        views=plan_check.establishing_views([inset,wide,large],sizes)
        self.assertEqual(views,[[462,0,1000,738],[0,792,498,1008],[2,682,158,1118]])
        self.assertEqual(plan_check.establishing_views([],sizes),[])

    def test_long_reading_preserves_the_opening_without_filling_gaps_in_selection(self):
        rows=[dict(mode='native') for i in range(50)]
        groups=[dict(numbers=[i+1],summary='turn '+str(i),
                     cast=[dict(owner='Lead' if i in (0,15) else 'person '+str(i),traits='earring')])
                for i in range(0,40) if i!=6]
        data=ai_plan.group_data(rows,[i for i in range(41) if i!=6],[40],groups)
        self.assertEqual(data['previous'],groups[-2:])
        older=data['earlier']
        self.assertEqual(len(older['cast']),16)
        self.assertEqual(older['cast'][0],dict(first=1,owner='Lead',traits='earring'))
        self.assertEqual(len(older['sections']),12)
        indices=[s['numbers'][0] for s in older['sections']]
        self.assertEqual((indices[0],indices[-1]),(1,38))
        self.assertNotIn(7,indices)
        self.assertNotIn('earlier',ai_plan.group_data(rows,[0,1,2],[2],groups[:2]))
        self.assertNotIn('earlier',ai_plan.group_data(rows,[40],[40],[]))

    def test_closeups_compare_two_angles_on_the_same_scan_only(self):
        img=Image.new('RGB',(140,200),'black')
        img.putpixel((0,0),(255,0,0))
        img.putpixel((0,199),(0,255,0))
        ans=answer(surface(owner='guest',part='hair',at='top left'))
        ans['frames'][0]['where']='upper wide'
        ans['frames'].extend([dict(ans['frames'][0],where=loc,objects=[surface(owner=actor,part='eyes')])
                              for loc,actor in [('center','guest'),('lower left','Lead')]])
        data=dict(number=6,images=['current original'],memory=dict(base_tones=[],nearby=[],
                  people=[dict(owner='Lead')]),cast=[])
        query=plan_check.questions(ans,data)
        self.assertEqual(query['corners'],[(0,0),(0,1)])
        focus=plan_check.focus_images(query,[img])
        self.assertEqual(len(query['images']),len(focus))
        pair=focus[1]
        self.assertEqual(pair.size,(148,80))
        self.assertEqual(pair.getpixel((0,0)),(255,0,0))
        self.assertEqual(pair.getpixel((78,79)),(0,255,0))
        self.assertEqual(img.getpixel((0,0)),(255,0,0))
        self.assertNotIn('corners',query)
        self.assertEqual(len(plan_check.focus_images(plan_check.questions(ans,data),[img]*4)),4)
        data['images'].append('context 5')
        query=plan_check.questions(ans,data)
        def verify(packet,detail):
            self.assertEqual(len(detail),2)
            self.assertEqual(len(packet['images']),2)
            self.assertNotIn('context 5',packet['images'])
            self.assertNotIn('guest',str(packet))
            self.assertEqual(packet['allowed_by_candidate'],{'figure 1':['Lead']})
            return dict(owners=[dict(candidate='figure 1',match='Lead',evidence='same face')])
        imgs=[img,Image.new('RGB',(26,53))]
        answer2,full=plan_check.compare(query,imgs,verify)
        self.assertIs(full,imgs)
        self.assertEqual(query['images'],data['images'])
        self.assertEqual(answer2['owners'][0]['candidate'],'guest')
        with self.assertRaises(ValueError):
            plan_check.compare(query,imgs,Mock(return_value=dict(owners=[dict(candidate='guest')])))
        ans['frames'][0]['where']='center'
        ans['frames'][0]['objects'][0]['at']='hair above brow'
        self.assertEqual(plan_check.questions(ans,data)['corners'],[])

    def test_caption_lines_stay_on_their_own_balloon_and_preserve_pixels(self):
        boxes=dialogue_detail.group_boxes([((30,15,82,28),.92),((214,16,292,55),.86),
             ((32,32,78,50),.73),((78,140,126,180),.66),((120,180,180,218),.18)],1)
        self.assertEqual(boxes,[(214,16,292,55),(30,15,82,50),(78,140,126,180)])
        src=Image.new('RGB',(320,240),'#123456')
        before=src.tobytes()
        self.assertIsNone(dialogue_detail.sheet(src,boxes[:2]))
        detail,coords=dialogue_detail.sheet(src,boxes)
        self.assertEqual(src.tobytes(),before)
        self.assertEqual(len(coords),3)
        self.assertEqual(coords[0],[791,148])
        self.assertEqual(detail.size,(1170,390))
        with patch.object(dialogue_detail,'available') as check:
            self.assertIsNone(dialogue_detail.prepare(Path('.'),'grok',[src]*4))
            check.assert_not_called()

    def test_effort_is_set_and_confirmed_before_sending_anything(self):
        opts=[dict(id='model',currentValue='grok-4.7'),
              dict(id='reasoning_effort',currentValue='high',
                   options=[dict(value='high'),dict(value='xhigh')])]
        s=dict(sessionId='new',configOptions=opts)
        call=Mock(return_value=dict(configOptions=[opts[0],dict(opts[1],currentValue='xhigh')]))
        grok_transport.configure(s,call)
        call.assert_called_once_with(11,'session/set_config_option',sessionId='new',
                                     configId='reasoning_effort',value='xhigh')
        with self.assertRaises(ValueError):
            grok_transport.configure(s,Mock(return_value=s))
        with self.assertRaises(ValueError):
            grok_transport.configure(dict(sessionId='test'),Mock())

    def test_candidate_check_requires_unique_evidence_and_never_guesses_a_colour(self):
        ans=answer(surface(owner='Person',state='partial',tone='purple'))
        ans['frames'].append(dict(ans['frames'][0],where='right',objects=[
            surface(owner='Person'),surface(owner='Visitor',part='tunic')]))
        data=dict(number=1,images=['current original'],memory=dict(base_tones=[],nearby=[]),
                  cast=[dict(owner='Lead'),dict(owner='Person')])
        request=plan_check.questions(ans,data,data['cast'][:1])
        self.assertEqual(request['candidates'],['person'])
        self.assertEqual(request['allowed'],['Lead'])
        change=dict(index=0,state='worn',zone='upper',evidence='seam')
        link=dict(candidate='person',match='Lead',evidence='same face and jacket')
        reply=dict(status='ok',reason='',synopsis='Waiting at the door',owners=[link],garments=[change])
        corrected=plan_check.reconcile(ans,request,reply)
        obj=corrected['frames'][0]['objects'][0]
        self.assertEqual((obj['owner'],obj['state'],obj['tone']),('Lead','worn','purple'))
        self.assertEqual(ans['frames'][0]['objects'][0]['state'],'partial')
        self.assertEqual(corrected['frames'][1]['objects'][1]['owner'],'Visitor')
        for bad in (dict(owners=[dict(link,match='Guest')]),dict(owners=[link,link]),
                    dict(owners=[]),dict(garments=[dict(change,index=4)]),
                    dict(garments=[dict(change,evidence='')]),dict(status='refused')):
            with self.assertRaises(ValueError):
                plan_check.reconcile(ans,request,dict(reply,**bad))

    def test_actor_may_reappear_at_another_angle_but_not_in_the_same_frame(self):
        ans=answer(surface(owner='Turned'),surface(owner='Witness'))
        ans['frames'].extend([dict(ans['frames'][0],where=loc,objects=[surface(owner=actor)])
                              for loc,actor in [('center','Turned'),('right','Lead')]])
        data=dict(number=6,images=['current original'],memory=dict(base_tones=[],nearby=[]),
                  cast=[dict(owner='Lead'),dict(owner='Witness')])
        query=plan_check.questions(ans,data)
        self.assertEqual(query['allowed_by_candidate'],dict(turned=['Lead']))
        self.assertEqual(query['panel_ids'][0]['owners'],['turned','witness'])
        link=dict(candidate='turned',match='Lead',evidence='same badge and action')
        reply=dict(status='ok',reason='',synopsis='The visitor turns',owners=[link],garments=[])
        checked=plan_check.reconcile(ans,query,reply)
        self.assertEqual(checked['frames'][0]['objects'][0]['owner'],'Lead')
        with self.assertRaises(ValueError):
            plan_check.reconcile(ans,query,dict(reply,owners=[dict(link,match='Witness')]))
        self.assertEqual(ans['frames'][0]['objects'][0]['owner'],'Turned')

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

    def test_story_keeps_people_by_id_without_reviving_future_or_conflicting_claims(self):
        seen=dict(owner='Guest A',part='hair',kind='body',tone='teal')
        name=dict(owner='Guest_A',panel=1,name='Мира',quote='Мира!',evidence='direct address')
        rows=[dict(number=n,event='event '+str(n),observations=[seen],names=[],accepted_fixes=[],
                   synopsis='someone arrives',palette='',panels='') for n in range(1,51)]
        rows[0]['names']=[name]
        rows[-1]['names']=[dict(name,name='Лида',quote='Лида')]
        memory=ai_memory.compact(dict(pages=rows),45)
        self.assertEqual(len(memory['events']),20)
        self.assertEqual(memory['events'][0]['number'],1)
        self.assertEqual([r['number'] for r in memory['events'][-6:]],list(range(39,45)))
        self.assertNotIn(1,[p['number'] for p in memory['nearby']])
        self.assertEqual(len(memory['people']),1)
        self.assertEqual(memory['people'][0]['name'],'Мира')
        self.assertEqual(memory['people'][0]['last_seen'],44)
        self.assertEqual(memory['people'][0]['source'],'page_reading')
        self.assertEqual(memory['name_conflicts'],[])
        doubtful=ai_memory.narrative(rows,51)
        self.assertEqual(doubtful['people'],[])
        self.assertEqual([x['number'] for x in doubtful['name_conflicts'][0]['readings']],[1,50])
        self.assertEqual(ai_memory.narrative(rows[1:],45)['people'],[])

    def test_same_name_on_two_ids_is_not_an_identity_proof(self):
        def page(n,person):
            return dict(number=n,observations=[dict(owner=person)],
                        names=[dict(owner=person,panel=2,name='Аня',quote='Аня!',evidence='address')])
        rows=[page(1,'Lead'),page(2,'Visitor')]
        self.assertEqual(ai_memory.narrative(rows,2)['people'][0]['owner'],'Lead')
        result=ai_memory.narrative(rows,3)
        self.assertEqual(result['people'],[])
        self.assertEqual(result['name_conflicts'][0]['other_owners'],['lead'])

    def test_name_requires_person_and_text_panel_and_never_enters_palette(self):
        doc=answer(surface())
        before=ai_plan.compile_page(doc,dict(base_tones=[]),{},False)[0]
        link=dict(owner='A',name='Мира',panel=1,quote='Мира, постой!',evidence='обращение')
        doc['names']=[link,dict(link,owner='X'),dict(link,owner='scene'),
                      dict(link,panel=2),dict(link,quote=' '),dict(link,evidence='')]
        ai.validate(doc,ai.SCHEMAS['page'])
        ctx=ai_plan.compile_page(doc,dict(base_tones=[]),{},False)[0]
        self.assertEqual(ai_plan.page_reading(doc,ctx['observations'])['names'],[link])
        self.assertEqual(before['prompt'],ctx['prompt'])
        self.assertNotIn('Мира',ctx['prompt'])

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

    def test_optional_location_uncertainty_is_not_an_assertion_or_a_refusal(self):
        im=Image.new('RGB',(800,1120),'gray')
        boxes=[(0,0,780,560),(10,600,410,739)]
        raw=dict(status='uncertain',reason='Фон не виден',uncertain='',setting='cafe',
                 evidence=[dict(where='left',visible='counter',meaning='cafe')])
        grok=Mock(return_value=raw)
        with patch.dict(ai.TRANSPORTS,dict(grok=grok)),patch.object(bp.layout,'layout',return_value=(boxes,[])),patch.object(bp,'detector',return_value=None):
            obs=plan_check.setting_check(im,lambda data,imgs:ai.ask('grok','source_scene',data,imgs))
            self.assertEqual(obs['reading'],dict(setting='',evidence=[],uncertain='Фон не виден'))
            grok.return_value=dict(raw,status='refused')
            with self.assertRaises(ai.AnalysisRefused):
                ai.ask('grok','source_scene',{},[im])
            self.assertEqual(grok.call_count,2)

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
            message(id=2,result=dict(sessionId='test',configOptions=[
                dict(id=k,currentValue=v) for k,v in grok_transport.profile().items()])),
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

    def test_inline_grok_rejects_shell_without_aborting_the_answer(self):
        opts=[dict(kind='allow_once',optionId='never'),dict(kind='reject_once',optionId='deny')]
        feed=[dict(id=1,result=dict(agentCapabilities=dict(promptCapabilities=dict(image=True)))),
              dict(id=2,result=dict(sessionId='test',configOptions=[
                  dict(id=k,currentValue=v) for k,v in grok_transport.profile().items()])),
              dict(id=44,method='session/request_permission',params=dict(options=opts)),
              dict(method='session/update',params=dict(update=dict(sessionUpdate='agent_message_chunk',
                  content=dict(type='text',text='{"status":"ok"}')))),
              dict(id=3,result=dict(stopReason='end_turn'))]
        p=Mock(stdin=io.BytesIO(),stdout=io.BytesIO(b''.join(json.dumps(m).encode()+b'\n' for m in feed)))
        with TemporaryDirectory() as folder:
            path=Path(folder)
            (path/'test.png').write_bytes(b'local')
            self.assertEqual(grok_transport.conversation(p,path,['test.png'],'data')['status'],'ok')
        sent=[json.loads(line) for line in p.stdin.getvalue().splitlines()]
        self.assertEqual(sent[-1]['result']['outcome'],dict(outcome='selected',optionId='deny'))
        self.assertEqual([x['type'] for x in sent[2]['params']['prompt']],['image','text'])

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

    def test_setting_check_is_unprimed_and_does_not_change_identity_or_retry_a_refusal(self):
        frame=Image.new('RGB',(800,1120),'gray')
        boxes=[(0,0,780,560),(10,600,410,739)]
        call=[]
        def read(who,task,data,imgs):
            call.append(task)
            if task=='source_scene':
                self.assertEqual(set(data),{'source_size','boxes','images'})
                self.assertEqual(data['source_size'],list(frame.size))
                self.assertEqual(len(imgs),3)
                self.assertEqual(imgs[0].size,frame.size)
                return dict(status='ok',reason='',setting='cafe',uncertain='',
                            evidence=[dict(where='left',visible='counter',meaning='cafe')])
            self.assertEqual(data['setting_check']['setting'],'cafe')
            self.assertEqual(data['images'],['current original','context 2'])
            self.assertNotIn('cafe',data['memory']['story'])
            return answer(surface())
        with patch.object(ai_plan,'source',return_value=frame),patch.object(bp.layout,'layout',return_value=(boxes,[])):
            result=ai_color.describe(self.rows,0,[0,1],[],dict(pages=[]),'grok',ask=read)
            self.assertEqual(call,['source_scene','page'])
            self.assertEqual(result['setting_check']['reading']['setting'],'cafe')
            self.assertEqual(result['observations'][0]['owner'],'A')
            self.assertNotIn('cafe',result['prompt'])
            refusal=Mock(side_effect=ai.AnalysisRefused('stopped'))
            with self.assertRaises(ai.AnalysisRefused):
                ai_color.describe(self.rows,0,[0,1],[],dict(pages=[]),'grok',ask=refusal)
            refusal.assert_called_once()
            main=Mock(return_value=answer(surface()))
            ai_color.describe(self.rows,0,[0,1],[],dict(pages=[]),'codex',ask=main)
            main.assert_called_once()
            self.assertNotIn('setting_check',main.call_args.args[2])

    def test_solace_never_consumes_the_moss_prompt_or_changes_the_palette(self):
        response=answer(surface())
        chosen=dict(kind='action',speed=20,depth=7,reason='Fast and shallow.')
        for provider in ai.LABELS:
            baseline=Mock(return_value=response)
            actual=Mock(return_value=dict(response,solace=chosen))
            args=(self.rows,0,[0,1],[],dict(pages=[]),provider)
            before=ai_color.describe(*args,ask=baseline)
            after=ai_color.describe(*args,ask=actual)
            self.assertEqual(actual.call_count,baseline.call_count)
            self.assertEqual(after.pop('solace'),chosen)
            self.assertEqual(before,after)

    def test_caption_sheet_is_context_only_with_no_extra_request(self):
        self.assertEqual(dialogue_detail.available(self.root,'grok'),'')
        self.assertEqual(dialogue_detail.available(self.root,'codex'),'')
        ask=Mock(return_value=answer(surface()))
        detail=(Image.new('RGB',(90,140)),[[100,200],[600,700],[750,870]])
        with patch.object(dialogue_detail,'prepare',return_value=detail):
            ctx=ai_color.describe(self.rows,1,[0,1,2],[],dict(pages=[]),'grok',ask=ask)
        ask.assert_called_once()
        _,task,payload,imgs=ask.call_args[0]
        self.assertEqual((task,len(imgs),len(payload['images'])),('page',4,4))
        self.assertEqual(payload['xy_1000'],ctx['dialogue_detail']['xy_1000'])
        self.assertIs(imgs[-1],detail[0])
        self.assertEqual(len(ctx['analysis']['frames']),1)

    def test_new_provider_receives_named_actor_across_memory_rebuild(self):
        name=dict(owner='A',panel=1,name='Мира',quote='Мира!',evidence='direct address')
        first=dict(answer(surface()),names=[name],event='Мира входит в кафе.')
        ctx=ai_color.describe(self.rows,0,[0,1],[],dict(pages=[]),'codex',ask=Mock(return_value=first))
        page=dict(name='1',scan=self.rows[0]['scan'],context=ctx,cover=False)
        data=ai_memory.snapshot(self.base,pages=[page])
        def ask(provider,task,payload,imgs):
            self.assertEqual((provider,task),('grok','page'))
            self.assertEqual(payload['memory']['people'][0]['name'],'Мира')
            self.assertEqual(payload['memory']['events'],[dict(number=1,event=first['event'])])
            self.assertEqual(payload['memory']['base_tones'][0]['owner'],'A')
            return dict(answer(surface(tone='red')),synopsis='Мира садится.')
        next_page=ai_color.describe(self.rows,1,[0,1],[],data,'grok',ask=ask)
        self.assertEqual(next_page['observations'][0]['tone'],'navy')
        self.assertEqual(next_page['names'],[])
        self.assertEqual(next_page['linked_people'][0]['number'],1)
        self.assertEqual(next_page['linked_people'][0]['name'],'Мира')
        self.assertEqual(next_page['synopsis'],'Мира садится.')
        self.assertEqual(ai_memory.snapshot(self.base,pages=[])['pages'],[])
        later=ai_memory.snapshot(self.base,pages=[dict(page,context=next_page),
                                  dict(page,name='2',scan=self.rows[1]['scan'])])
        self.assertEqual(later['name_index']['people'][0]['number'],2)
        self.assertEqual(ai_memory.compact(later,1)['people'],[])
        self.assertEqual(ai_memory.compact(later,1,view='Original')['people'][0]['number'],2)
        self.assertEqual(ai_memory.compact(later,1,review=True)['people'][0]['name'],'Мира')

    def test_name_swap_rechecks_once_before_render_without_moving_a_palette(self):
        import book_quality
        name=dict(owner='A',panel=1,name='Алёна',quote='Алёна!',evidence='direct address')
        initial=dict(answer(surface()),names=[name])
        first=ai_color.describe(self.rows,0,[0,1],[],dict(pages=[]),'codex',ask=Mock(return_value=initial))
        page=dict(name='1',scan=self.rows[0]['scan'],context=first,cover=False)
        history=ai_memory.snapshot(self.base,pages=[page])
        pair=answer(surface(tone='red'),surface(owner='B',tone='green'))
        error=dict(pair,names=[dict(name,name='АЛЕНА',owner='B')])
        for last,expected in [(dict(pair,names=[name]),False),(pair,True),(error,True)]:
            calls=[]
            def read(provider,task,data,imgs):
                self.assertEqual((provider,task),('grok','page'))
                calls.append(data)
                if len(calls)==1:
                    self.assertNotIn('address_check',data)
                    return error
                self.assertEqual(data['address_check'][0]['earlier'],'A')
                self.assertEqual(data['address_check'][0]['candidate'],'B')
                self.assertIn('адресата',data['review'])
                return last
            ctx=ai_color.describe(self.rows,1,[0,1],[],history,'grok',ask=read)
            self.assertEqual(len(calls),2)
            self.assertEqual({o['owner']:o['tone'] for o in ctx['observations']},{'A':'navy','B':'green'})
            self.assertTrue(ctx['name_check']['rechecked'])
            self.assertEqual(bool(ctx['name_check']['unresolved']),expected)
            self.assertEqual(book_quality.needs_review(dict(context=ctx),dict(vision=dict(status='ok'),decisions=[])),expected)
            if last is error:
                latest=dict(name='2',scan=self.rows[1]['scan'],context=ctx,cover=False)
                index=ai_memory.snapshot(self.base,pages=[page,latest])['name_index']
                self.assertEqual(index['people'],[])
                self.assertEqual(len(index['name_conflicts']),2)

    def test_no_extra_call_when_previous_name_matches_or_looks_unrelated(self):
        p=dict(owner='one',name='Мира',number=2)
        self.assertEqual(ai_plan.address_conflicts([dict(owner='ONE',name='мира',panel=1)],[p]),[])
        self.assertEqual(ai_plan.address_conflicts([dict(owner='two',name='Мила',panel=1)],[p]),[])

    def test_detection_precedes_overview_and_no_change_means_no_second_frame(self):
        import scan_restore
        import scan_regions
        (self.root/'engine').mkdir(exist_ok=True)
        (self.root/'engine/restore_moss.py').touch()
        calls=[]
        def ask(provider,task,data,imgs):
            self.assertEqual(len(imgs),1)
            self.assertNotIn('restored_pages',data)
            if task=='overview':
                calls.append('overview')
                return dict(status='ok',reason='',summary='book',cast=[],continuity='')
            calls.append('analysis')
            return answer(surface())
        def predict(session,gray):
            calls.append('detect')
            return []
        def render(job,row,ctx):
            calls.append('render')
            self.assertEqual(ctx['analysis']['status'],'ok')
            self.assertEqual(ctx['restoration']['plan']['mode'],'auto')
            return self.raw
        with (patch.object(ai,'ask',side_effect=ask),
              patch.object(ai_color,'render',side_effect=render),
              patch.object(scan_restore,'settings',return_value={}),
              patch.object(scan_restore,'model_file'),
              patch.object(scan_regions,'model'),
              patch.object(scan_regions,'predict',side_effect=predict)):
            for mode in ('auto','off'):
                result=moss_editions.run(self.book,self.rows,[0],'pair',advisor='codex',restore=mode)
                self.assertEqual(len(result['files']),1)
        self.assertEqual(calls,['detect','overview','analysis','render'])
        self.assertEqual(bp.read_page(self.base,'1')['context']['restoration']['changed'],0)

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

    def test_preflight_has_no_publication_and_reuses_identical_history(self):
        def ask(provider,task,data,imgs):
            if task=='overview':
                return dict(status='ok',reason='',summary='book',cast=[],continuity='')
            return answer(surface(tone='navy' if data['number']==1 else 'red'))
        ids=[0,1,2]
        with (patch.object(ai,'ask',side_effect=ask) as called,
              patch.object(ai_color,'render',return_value=self.raw) as paint):
            self.assertFalse(ai_color.produce(self.base,self.rows,ids,ids,'grok',None,
                                              lambda *_:None,lambda:False,plan_only=True))
            self.assertEqual(called.call_count,4)
            self.assertFalse(paint.called)
            self.assertEqual(ai_memory.snapshot(self.base)['pages'],[])
            self.assertEqual(len(moss_editions.run(self.book,self.rows,ids,'pair',advisor='grok')['files']),3)
            self.assertEqual((called.call_count,paint.call_count),(4,3))
        self.assertIn('#000080',bp.read_page(self.base,'3')['context']['prompt'])

    def test_identity_change_rechecks_actions_and_materials_from_scan(self):
        preliminary=answer(surface(owner='Stranger',tone='red'))
        preliminary['frames'].append(dict(preliminary['frames'][0],where='right'))
        original=dict(preliminary,synopsis='passer-by')
        outline=[dict(numbers=[1],summary='A visitor',cast=[dict(owner='Lead')])]
        steps=[]
        def ask(provider,task,data,imgs):
            self.assertEqual(provider,'grok')
            steps.append(task)
            if len(steps)==1:
                self.assertEqual(len(imgs),2)
                return original
            self.assertEqual(len(imgs),3)
            self.assertEqual(imgs[-1].size,(144,184))
            self.assertIn('detail',data['images'][-1])
            if task=='check_plan':
                self.assertNotIn('synopsis',data)
                self.assertEqual(data['candidates'],['stranger'])
                return dict(status='ok',reason='',synopsis='A visitor',
                            owners=[dict(candidate='stranger',match='Lead',evidence='same badge')],
                            garments=[])
            self.assertEqual(data['scan_check']['owners'][0]['match'],'Lead')
            return dict(answer(surface(owner='Lead',tone='blue')),synopsis='Lead is waiting')
        with patch.object(bp.layout,'layout',return_value=[[(0,0,132,172),(175,0,320,350)],[]]):
            ctx=ai_color.describe(self.rows,0,[0,1],outline,dict(pages=[]),'grok',ask=ask)
        self.assertEqual(steps,['page','check_plan','page'])
        self.assertEqual(ctx['synopsis'],'Lead is waiting')
        self.assertEqual(ctx['plan_checks'][0]['original']['synopsis'],'passer-by')
        self.assertEqual(ctx['observations'][0]['tone'],'blue')
        self.assertIn('#0000FF',ctx['prompt'])
        self.assertNotIn('#FF0000',ctx['prompt'])
        self.assertEqual(ctx['assistant_profile'],grok_transport.profile())

    def test_unknown_garment_in_valid_check_reopens_plan_once(self):
        steps=[]
        def ask(provider,task,data,imgs):
            steps.append(task)
            if task=='check_plan':
                return dict(status='ok',reason='',synopsis='visitor',owners=[],
                            garments=[dict(index=0,state='unknown',zone='upper',evidence='no visible seam')])
            if 'scan_check' not in data:
                return answer(surface(state='partial'))
            return answer(surface(part='bench',owner='scene',tone='oak',zone='',kind='prop',state='visible'))
        ctx=ai_color.describe(self.rows,0,[0],[],dict(pages=[]),'grok',ask=ask)
        self.assertEqual(steps,['page','check_plan','page'])
        self.assertEqual(ctx['observations'][0]['part'],'bench')
        self.assertNotIn('jacket',ctx['prompt'])

    def test_compiler_retry_can_check_a_new_partial_garment_once(self):
        steps=[]
        def ask(provider,task,data,imgs):
            steps.append(task)
            if task=='page':
                return answer(surface(state='partial',bare='upper' if len(steps)==1 else ''))
            return dict(status='ok',reason='',synopsis='visitor',owners=[],
                        garments=[dict(index=0,state='worn',zone='upper',evidence='collar')])
        ctx=ai_color.describe(self.rows,0,[0],[],dict(pages=[]),'grok',ask=ask)
        self.assertEqual(steps,['page','check_plan','page','check_plan'])
        self.assertEqual(len(ctx['plan_checks']),2)
        self.assertEqual(ctx['observations'][0]['state'],'worn')

    def test_bad_garment_uses_only_a_narrow_check_with_same_provider(self):
        def ask(provider,task,data,imgs):
            self.assertEqual(provider,'grok')
            if task=='page':
                return answer(surface(state='visible'))
            self.assertEqual(task,'check_plan')
            self.assertEqual(len(data['garments']),1)
            return dict(status='ok',synopsis='visitor',reason='',owners=[],
                        garments=[dict(index=0,state='worn',zone='upper',evidence='collar')])
        ctx=ai_color.describe(self.rows,0,[0],[],dict(pages=[]),'grok',ask=ask)
        self.assertEqual(ctx['observations'][0]['state'],'worn')
        self.assertEqual(ctx['plan_checks'][0]['original']['frames'][0]['objects'][0]['state'],'visible')

    def test_coloured_insert_provides_context_without_rendering_or_recolouring(self):
        src=self.root/'input'/self.book/'1.png'
        src.write_bytes((self.root/self.raw['file']).read_bytes())
        rows=bp.inventory(self.root/'input',self.book)
        self.assertEqual(rows[0]['mode'],'preserve')
        def ask(provider,task,data,imgs):
            if task=='overview':
                return dict(status='ok',reason='',summary='book',cast=[],continuity='')
            if data['number']==1:
                return answer(surface(tone='teal',cover='lapel'))
            self.assertEqual(data['memory']['base_tones'][0]['source'],'cover')
            return answer(surface(tone='red'))
        with (patch.object(ai,'ask',side_effect=ask) as called,
              patch.object(ai_color,'render',return_value=self.raw) as paint):
            moss_editions.run(self.book,rows,[0,1],'pair',advisor='codex')
            self.assertEqual((paint.call_count,called.call_count),(1,3))
            self.assertIn('#008080',bp.read_page(self.base,'2')['context']['prompt'])
            for view in bp.VIEWS:
                with Image.open(self.base/view/'1.png') as out, Image.open(src) as original:
                    self.assertTrue(np.array_equal(out,original))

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
        self.assertIn('#008080',result['prompt'])
