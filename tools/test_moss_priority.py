"""Synthetic plan contracts. No book, image renderer, external provider or credentials."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_manga_ai import answer, surface
import ai_color
import ai_memory
import ai_plan
import book_context
import book_quality
import manga_ai as ai
import moss_priority as priority


def material(part,kind='prop',**kw):
    return surface(**dict(dict(kind=kind,part=part,state='visible',zone='',tone='copper',
                               at='upper rim',focus='detail'),**kw))


def compile_text(doc,prior=(),number=2):
    return ai_plan.compile_page(doc,book_context.palette(prior,number),{},False)[0]


class Priority(unittest.TestCase):
    def test_hex_shared_by_all_advisers_and_preserves_every_location(self):
        from PIL import Image
        objects=[material('tile '+str(n),owner='scene',at='on the back wall beside the clock',
                          rgb='#%06X'%(0x314256+n)) for n in range(31)]
        doc=answer(*objects,material('key',at='in right hand',focus='action',rgb='#fed123'))
        doc['scene']='A holds a key'
        doc['synopsis']='This sentence belongs in memory only'
        prompts=[]
        with patch.object(ai_plan,'source',return_value=Image.new('L',(16,16))), \
                patch.object(ai_color.dialogue_detail,'prepare',return_value=None), \
                patch.object(ai,'settings',return_value=dict(ai.settings(),moss_palette='B')):
            for provider in ('codex','grok','local'):
                def advise(name,task,data,images):
                    self.assertEqual((name,task),(provider,'page'))
                    return doc
                ctx=ai_color.describe([dict(mode='native')],0,[0],[],dict(pages=[]),provider,ask=advise)
                priority.verify(ctx)
                prompts.append(ctx['prompt'])
                self.assertEqual(ctx['prompt_plan']['variant'],'B')
                self.assertGreater(len(ctx['prompt']),1024)
                self.assertLessEqual(ctx['prompt_plan']['tokens'],1024)
                self.assertEqual([o['delivery'] for o in ctx['observations']],['present']*32)
                self.assertIn('#FED123 key in right hand',ctx['prompt'])
                self.assertNotIn('copper',ctx['prompt'])
                self.assertNotIn(doc['synopsis'],ctx['prompt'])
                self.assertEqual(ctx['synopsis'],doc['synopsis'])
        self.assertEqual(len(set(prompts)),1)

    def test_hex_is_bound_to_book_identity_across_pages(self):
        first,_=ai_plan.compile_page(answer(surface()),dict(base_tones=[]),{},False,variant='B')
        previous=book_context.palette([dict(number=1,observations=first['observations'])],2)
        next_page=answer(surface(tone='red'),surface(owner='B',tone='red'))
        ctx,_=ai_plan.compile_page(next_page,previous,{},False,variant='B')
        a,b=ctx['observations']
        self.assertEqual((a['rgb'],a['tone'],a['requested_rgb']),('#000080','navy','#FF0000'))
        self.assertEqual(b['rgb'],'#FF0000')
        self.assertIn('A #000080 jacket worn',ctx['prompt'])
        self.assertIn('B #FF0000 jacket worn',ctx['prompt'])
        with self.assertRaises(ValueError):
            priority.verify(dict(ctx,prompt=ctx['prompt'].replace('#000080','#FF0000')))
        for word in ('#345','#GG0022','blue',''):
            with self.assertRaises(ValueError):
                ai_plan.compile_page(answer(surface(rgb=word)),dict(base_tones=[]),{},False,variant='B')

    def test_hex_reduces_dense_pages_before_discarding_critical_bindings(self):
        doc=answer(*(material('wall tile '+str(n),owner='scene',at='near left edge of rear wall',
                               rgb='#%06X'%(0xCAB410+n)) for n in range(125)),
                   material('key',focus='action',at='in right hand',rgb='#FFCC33'))
        doc['scene']='A holds a key'
        ctx,_=ai_plan.compile_page(doc,dict(base_tones=[]),{},False,variant='B')
        self.assertEqual(len(ctx['observations']),126)
        self.assertIn('#FFCC33 key in right hand',ctx['prompt'])
        self.assertEqual(ctx['observations'][-1]['delivery'],'present')
        self.assertLessEqual(ctx['prompt_plan']['tokens'],1024)
        self.assertTrue(any(o['delivery']!='present' for o in ctx['observations']))
        priority.verify(ctx)

    def test_roomy_command_and_archived_wire_formats(self):
        doc=answer(surface(focus='lead'))
        ai.validate(doc,ai.SCHEMAS['page'])
        ctx=compile_text(doc)
        self.assertEqual(ctx['prompt_plan']['mode'],'original')
        self.assertEqual(ctx['prompt'],'comic. '+ctx['palette']+' '+ctx['story'])
        del doc['frames'][0]['objects'][0]['rgb']
        ai.validate(doc,ai.PAGE_V3)
        del doc['frames'][0]['objects'][0]['focus']
        ai.validate(doc,ai.PAGE_V2)
        with self.assertRaises(ValueError):
            ai.validate(doc,ai.SCHEMAS['page'])
        del doc['names'],doc['event']
        ai.validate(doc,ai.ARCHIVE_PAGE)

    def test_inset_beats_earlier_decoration_with_complete_book_record(self):
        doc=answer(*(material('tile '+str(n),owner='scene',at='on the back wall') for n in range(60)))
        doc['scene']='A holds a key'
        doc['frames'].append(dict(doc['frames'][0],where='bottom inset',objects=[
            material('key',focus='action',at='between fingers'),
            material('hair','body',tone='orange',focus='lead',at='near ear'),
            material('areola','intimate',state='partial',at='oval below ring',tone='rose brown'),
            material('ring',focus='contact',at='outer edge'),
            material('urine','fluid',tone='',at='inside bowl')]))
        prior=[dict(number=1,observations=[dict(owner='A',part='hair',kind='body',tone='auburn')])]
        ctx=compile_text(doc,prior)
        text=ctx['prompt']
        self.assertEqual(len(ctx['observations']),65)
        self.assertEqual(ctx['prompt_plan']['used'],len(text))
        self.assertLessEqual(len(text),1024)
        for term in (doc['scene'],'bottom inset','key between fingers','auburn hair',
                     'rose brown areola oval below ring','ring outer edge','pale straw urine inside bowl'):
            self.assertIn(term,text)
        rows=book_quality.coverage(dict(ctx,analysis=doc))
        omitted=[r for r in rows if r['status']=='memory_only']
        self.assertTrue(omitted)
        self.assertTrue(all(r['panel']==1 and r['priority']==5 for r in omitted))
        self.assertIn(omitted[0]['part'],ctx['story'])
        self.assertEqual([o['priority'] for o in rows[-5:]],[1,2,1,1,1])
        self.assertEqual((rows[-4]['requested_tone'],rows[-4]['tone']),('orange','auburn'))
        self.assertEqual(rows[-1]['requested_tone'],'')
        self.assertTrue(all(o['status']=='present' for o in rows if o['priority']==1))
        with self.assertRaises(ValueError):
            priority.verify(dict(ctx,prompt=text.replace('auburn','scarlet')))

    def test_named_trace_is_not_a_permanent_or_future_skin_colour(self):
        trace=material('feces','prop',tone='umber',state='partial',at='inside bowl')
        first=compile_text(answer(trace,material('skin','body',tone='ivory')))
        rows=[dict(number=3,observations=first['observations'])]
        past=book_context.palette(rows,4)
        self.assertEqual([x['part'] for x in past['base_tones']],['skin'])
        self.assertEqual(past['substance_tones'][0]['tone'],'umber')
        cards=ai_memory.colour_cards(past,[dict(owner='A',name='Мира')])
        self.assertEqual(cards,[dict(owner='A',name='Мира',base_tones=[0],substance_tones=[0])])
        for owner,timeline,n,expected in [('A','now',4,'umber'),('A','past',4,'earth brown'),
                                          ('B','now',4,'earth brown'),('A','now',2,'earth brown')]:
            doc=answer(dict(trace,owner=owner,tone=''))
            doc['frames'][0]['timeline']=timeline
            result=compile_text(doc,rows,n)['observations'][0]
            self.assertEqual(result['tone'],expected)
            self.assertEqual(result['priority'],1)
            self.assertEqual(result['prior_number'],3 if expected=='umber' else None)
        self.assertIsNone(book_context.substance_key('scene','urine','fluid','now'))
        self.assertIsNone(book_context.substance_key('A','drops','fluid','now'))

    def test_attachment_has_its_own_tone_without_promoting_unrelated_jewellery(self):
        body=material('nipple','body',tone='rose',state='partial',at='oval above clasp')
        attached=material('clasp',owner='scene',tone='brass',at='on nipple rim')
        separate=material('ring',owner='scene',tone='silver',at='on finger')
        ctx=compile_text(answer(body,attached,separate))
        self.assertEqual([(o['priority'],o['tone']) for o in ctx['observations']],
                         [(1,'rose'),(1,'brass'),(5,'silver')])
        self.assertEqual(ctx['observations'][1]['required'],'address')

    def test_hidden_and_mentioned_materials_do_not_create_bindings(self):
        obj=material('hair','body',state='occluded',tone='red')
        doc=answer(obj,material('watch'))
        doc['frames'].append(dict(doc['frames'][0],where='right',objects=[
            dict(obj,state='visible',tone='auburn')]))
        doc['synopsis']='Реплика о крови'
        ctx=compile_text(doc)
        self.assertNotIn('red',ctx['prompt'])
        self.assertIn('auburn',ctx['prompt'])
        self.assertNotIn('blood',ctx['prompt'])
        doc['scene']='A sees urine'
        with self.assertRaisesRegex(ValueError,'urine'):
            compile_text(doc)

    def test_old_lead_survives_large_recent_crowd(self):
        rows=[dict(number=1,observations=[dict(owner='A',part='hair',kind='body',
                                               tone='auburn',priority=2)])]
        rows.append(dict(number=2,observations=[
            dict(owner='Guest '+str(n),part='coat',kind='garment',tone='ink',priority=4)
            for n in range(80)]))
        samples=book_context.palette(rows,3)['base_tones']
        selected=ai_memory.tone_window(rows,3,samples)
        self.assertEqual(len(selected),36)
        self.assertEqual(selected[0]['owner'],'A')
        self.assertEqual(selected[-12:],samples[-12:])

    def test_wardrobe_does_not_reset_on_provider_spelling_change(self):
        state={('main room','Guest A','upper'):'bare'}
        doc=answer(surface(owner='guest_a',focus='lead'))
        doc['frames'][0]['timeline']='Main_room'
        with self.assertRaisesRegex(ValueError,'wardrobe transition'):
            ai_plan.compile_page(doc,dict(base_tones=[]),state,False)
        obj=doc['frames'][0]['objects'][0]
        obj.update(return_basis='visual',change='sleeve and collar now visible')
        ctx,after=ai_plan.compile_page(doc,dict(base_tones=[]),state,False)
        self.assertNotIn(('main room','Guest A','upper'),after)
        self.assertEqual(ctx['observations'][0]['owner'],'Guest A')
        self.assertEqual(ctx['observations'][0]['required'],'address')
        obj.update(return_basis='',change='')
        doc['frames'][0]['timeline']='earlier'
        _,past=ai_plan.compile_page(doc,dict(base_tones=[]),state,False)
        self.assertEqual(past[('main room','Guest A','upper')],'bare')

    def test_returning_cast_prefers_old_evidence_without_creating_a_new_name(self):
        rows=[]
        for n in range(1,51):
            owner='Visitor '+str(n)
            rows.append(dict(number=n,synopsis='',palette='',panels='',accepted_fixes=[],
                             observations=[dict(owner=owner,kind='body',part='hair',tone='umber',priority=2)],
                             names=[dict(owner=owner,name='Guest '+str(n),quote='Hi',evidence='call',panel=1)]))
        brief=ai_memory.compact(dict(pages=rows),51,cast=[dict(owner='visitor_1'),dict(owner='Stranger')])
        self.assertIn('Visitor 1',[p['owner'] for p in brief['people']])
        self.assertIn('Visitor 1',[p['owner'] for p in brief['base_tones']])
        self.assertNotIn('Stranger',[p['owner'] for p in brief['people']])
        self.assertEqual(brief['events'],[])
        self.assertEqual(len(brief['people']),20)
        self.assertEqual(len(brief['base_tones']),36)

    def test_budget_retry_only_shortens_the_same_address(self):
        long='round key below '+('the little '*110)+'handle'
        doc=answer(material('key',focus='action',at=long),material('scarf',focus='lead'))
        doc['scene']='A turns the key'
        calls=[]
        def fake(name,task,data,images):
            calls.append((name,task))
            if task=='page':
                return doc
            self.assertEqual(data['addresses'][0]['part'],'key')
            self.assertEqual(len(images),1)
            reply=dict(status='ok',reason='',addresses=[dict(
                panel=1,owner='A',part='key',kind='prop',at='round key below handle')])
            ai.validate(reply,ai.SCHEMAS['shorten'])
            return reply
        with patch.object(ai,'settings',return_value=dict(ai.settings(),moss_palette='A')), \
                patch.object(ai_plan,'source',return_value=object()), \
                patch.object(ai_color.dialogue_detail,'prepare',return_value=None):
            ctx=ai_color.describe([dict(mode='native')],0,[0],[],dict(pages=[]),'codex',ask=fake)
        self.assertEqual(calls,[('codex','page'),('codex','shorten')])
        self.assertEqual(ctx['analysis'],doc)
        self.assertIn(long,ctx['story'])
        self.assertIn('round key below handle',ctx['prompt'])
        self.assertIn('scarf',ctx['prompt'])
        self.assertEqual(book_quality.coverage(ctx)[0]['moss_at'],'round key below handle')

    def test_no_silent_removal_inversion_or_transfer_on_overflow(self):
        doc=answer(material('key',focus='action',at='left handle '+('inside '*170)+'rim'))
        candidate=dict(panel=1,owner='A',kind='prop',part='key',at='left handle inside rim')
        for bad in ([],[dict(candidate,owner='B')],[dict(candidate,at='right handle inside rim')],
                    [dict(candidate,at='rim inside left handle')],[candidate,candidate]):
            with self.assertRaises(ValueError):
                ai_plan.compile_page(doc,dict(base_tones=[]),{},False,addresses=bad)


if __name__=='__main__':
    unittest.main()
