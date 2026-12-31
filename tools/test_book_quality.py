"""Book QA unit and publication tests with no real provider or GPU."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parent))
import book_quality as q
import book_pairs as bp
import manga_ai as ai
import ai_memory
from mip import ink_guard,quality_patch


class Print(unittest.TestCase):
    def test_material_links_require_the_actual_owner_tone_and_location(self):
        first=dict(owner='Guest A',part='hair',kind='body',tone='brown',panel=1)
        lamp=dict(owner='scene',location='studio',part='lamp',kind='prop',tone='gold',panel=1)
        records={3:[first,dict(first,panel=2),lamp]}
        hair=dict(first,owner='guest_a',prior_number=3,panel=3)
        new=[hair,dict(hair,panel=4),dict(hair,tone='black'),dict(hair,owner='B'),
             dict(lamp,prior_number=3,location='kitchen'),dict(hair,prior_number=2),first]
        data=q.colour_origins(new,records)
        self.assertEqual((data['prior'],data['total'],data['unresolved']),(2,7,4))
        self.assertEqual(len(data['links']),1)
        self.assertEqual(data['links'][0]['source_panels'],[1,2])
        self.assertEqual(data['links'][0]['panels'],[3,4])
        self.assertEqual(q.colour_origins(new,{})['links'],[])

    def test_audit_links_only_sources_in_visible_selection_without_rewriting_history(self):
        rows=[dict(page=n,name=str(n)) for n in (1,2,3)]
        pages=[dict(name=str(n),context=dict(synopsis='Visitor',observations=[dict(owner='A')]))
               for n in (1,2,3)]
        name=dict(name='Мира',owner='A',panel=1,quote='Мира!',evidence='address')
        pages[1]['context']['names']=[name]
        pages[2]['context']['names']=[dict(name,name='Лида',quote='Лида!')]
        part=q.report_readings(rows[:1],pages)
        self.assertEqual(part[0]['reading']['linked_people'],[])
        more=q.report_readings(rows[:2],pages)
        self.assertEqual(more[0]['reading']['linked_people'][0]['number'],2)
        self.assertEqual(more[1]['reading']['linked_people'],[])
        whole=q.report_readings(rows,pages)
        self.assertEqual(whole[0]['reading']['linked_people'],[])
        self.assertTrue(whole[0]['reading']['name_conflicts'])
        self.assertEqual(whole[0]['reading']['synopsis'],'Visitor')
        self.assertNotIn('reading',rows[0])

    def test_story_flags_visible_unlinked_actor_even_when_colour_passes(self):
        actor=dict(candidate='short_hair',match='',evidence='angle changed')
        ctx=dict(observations=[dict(owner='short hair')],plan_checks=[dict(reply=dict(owners=[actor]))])
        item=dict(context=ctx)
        row=dict(vision=dict(status='ok'),decisions=[])
        self.assertTrue(q.needs_review(item,row))
        self.assertEqual(q.unresolved_people(item)[0]['evidence'],'angle changed')
        actor['match']='lead'
        self.assertTrue(q.needs_review(item,row))
        ctx['observations']=[dict(owner='Lead')]
        self.assertFalse(q.needs_review(item,row))
        actor['match']=''
        ctx['observations']=[]
        self.assertFalse(q.needs_review(item,row))

    def test_balloon_clipped_by_the_page_edge(self):
        scan=np.full((640,490),131,'uint8')
        cv2.ellipse(scan,(66,179),(91,96),0,0,360,0,-1)
        cv2.ellipse(scan,(66,179),(89,94),0,0,360,255,-1)
        for y in range(125,231,31):
            for x in range(28,114,24):
                scan[y:y+13,x:x+6]=0
        guard=np.zeros_like(scan,bool)
        guard[92:266,6:167]=True
        locked=np.zeros_like(guard)
        clipped=np.zeros_like(guard)
        inside,exterior=ink_guard.speech_regions(scan,guard,locked,clipped=clipped)
        self.assertTrue(inside[180,101] and exterior[253,159])
        self.assertTrue(clipped[253,159])
        self.assertFalse((inside&exterior).any())
        donor=np.full((*scan.shape,3),(196,129,91),'uint8')
        view=donor.copy()
        view[guard]=scan[guard,None]
        result,diff,_=ink_guard.restore(scan,view,donor,guard,locked)
        self.assertTrue(diff[253,159])
        self.assertFalse((diff & (inside|~guard|(scan<83))).any())
        self.assertTrue(np.array_equal(result[inside],view[inside]))
        locked[225,8]=True
        self.assertFalse(ink_guard.speech_regions(scan,guard,locked)[1].any())
        locked.fill(False)
        scan[:150,:90]=255  # Page gutter merged with the bubble on two sides.
        self.assertFalse(ink_guard.speech_regions(scan,guard,locked)[1].any())

    def test_clipped_illustration_needs_matching_surface(self):
        scan=np.full((480,360),165,'uint8')
        donor=np.full((*scan.shape,3),(205,150,119),'uint8')
        allowed=np.zeros_like(scan,bool)
        allowed[120:136,40:51]=True
        allowed[120:136,54:65]=True
        allowed[120:136,27:37]=True
        allowed[100:115,40:51]=True
        donor[120:136,27:37]=(46,71,144)
        scan[100:115,40:51]=255
        fixed=np.zeros_like(allowed)
        fixed[120:136,40:51]=True
        ink_guard._close_folds(scan,donor,allowed,fixed)
        self.assertTrue(fixed[130,58])
        self.assertFalse(fixed[130,32] or fixed[105,45])
        self.assertFalse((fixed&~allowed).any())

    def test_sky_between_two_speech_balloon_lobes(self):
        scan=np.full((640,490),109,'uint8')
        # A single detector box over two balloons and a printed diagonal.
        for x,y in [(204,186),(141,289)]:
            cv2.ellipse(scan,(x,y),(53,76),0,0,360,0,-1)
            cv2.ellipse(scan,(x,y),(50,73),0,0,360,255,-1)
        for x,y in [(204,186),(141,289)]:
            for dx in range(-27,28,12):
                for dy in (-30,-6,16):
                    cv2.rectangle(scan,(x+dx,y+dy),(x+dx+6,y+dy+12),10,-1)
        cv2.line(scan,(86,131),(132,201),12,2)
        guard=np.zeros_like(scan,bool)
        guard[138:332,95:238]=True
        lock=np.zeros_like(guard)
        donor=np.full((*scan.shape,3),(28,55,104),'uint8')
        current=donor.copy()
        current[guard]=scan[guard,None]
        result,diff,proof=ink_guard.restore(scan,current,donor,guard,lock)
        self.assertTrue(diff[176,109])
        self.assertTrue(np.all(result[176,109]==donor[176,109]))
        self.assertGreater(proof['exterior'],100)
        self.assertFalse((diff&((scan!=109)|~guard)).any())
        self.assertTrue(ink_guard.respects_print(scan,guard,lock,diff))
        bad=diff.copy()
        bad[156,177]=True
        self.assertFalse(ink_guard.respects_print(scan,guard,lock,bad))
        lock[176,109]=True
        self.assertFalse(ink_guard.respects_print(scan,guard,lock,diff))
        self.assertFalse(ink_guard.restore(scan,current,donor,guard,lock)[1].any())
        no_type=scan.copy()
        no_type[scan==10]=255
        self.assertFalse(ink_guard.speech_regions(no_type,guard,np.zeros_like(guard))[1].any())

    def test_open_background_not_text(self):
        scan = np.full((220,230),205,'uint8')
        # A hollow white glyph, a period and a hard polygon intersect a gray box.
        scan[91:123,95:117]=0
        scan[95:119,98:114]=255
        scan[119:123,124:128]=52
        guard = np.zeros_like(scan,bool)
        guard[70:142,80:150]=True
        lock = np.zeros_like(guard)
        lock[75:82,89:134]=True
        donor = np.full((*scan.shape,3),(211,130,80),dtype='uint8')
        current = donor.copy()
        current[guard]=scan[guard,None]
        result,diff,proof = ink_guard.restore(scan,current,donor,guard,lock)
        self.assertTrue(diff[130,138])
        self.assertFalse(diff[91:123,95:117].any())
        self.assertEqual(proof['changed'],int(diff.sum()))
        self.assertFalse((diff & ((scan<=122)|lock|~guard)).any())
        np.testing.assert_array_equal(result[~diff],current[~diff])
        # An isolated coloured hallucination inside a white balloon cannot seed a patch.
        blank = current.copy()
        blank[~guard]=255
        self.assertFalse(ink_guard.restore(scan,blank,donor,guard,lock)[1].any())
        self.assertFalse(ink_guard.restore(scan,current,donor,guard,guard)[1].any())
        lock[1,2]=True
        with self.assertRaises(ValueError):
            ink_guard.restore(scan,current,donor,guard,lock)

    def test_small_coloured_corner_of_large_ocr_box(self):
        scan=np.full((330,370),255,dtype='uint8')
        # A thin dark outline cuts a tiny coloured corner off a white page.
        scan[164:167,175:235]=0
        scan[164:220,175:178]=0
        guard=np.zeros_like(scan,bool)
        guard[70:180,60:200]=True
        lock=np.zeros_like(guard)
        donor=np.stack([scan]*3,axis=-1)
        donor[167:220,178:235]=[255,199,90]
        current=donor.copy()
        current[guard]=np.stack([scan]*3,axis=-1)[guard]
        result,mask,proof=ink_guard.restore(scan,current,donor,guard,lock)
        self.assertTrue(proof['regions'][0]['corner'])
        self.assertTrue(mask[174,187])
        self.assertFalse((mask & ((scan==0)|~guard)).any())
        self.assertTrue(np.all(result[80,61]==255))
        donor[~guard]=255
        self.assertFalse(ink_guard.restore(scan,current,donor,guard,lock)[1].any())

    def test_prompt_audit(self):
        o=dict(owner='Anne',part='hat',tone='red',at='on the head',panel=1)
        def result(s):
            return q.coverage(dict(observations=[o],prompt=s))[0]['status']
        self.assertEqual(result('Anna red hat on the head'),'present')
        self.assertEqual(result('Anne red hat'),'short_address')
        self.assertEqual(result('Anne red hatband'),'part_absent')
        self.assertEqual(result('Anne red shawl. Green hat.'),'check_binding')
        self.assertEqual(result('Anne blue hat'),'tone_absent')


class Patches(unittest.TestCase):
    def setUp(self):
        self.rgb=np.full((200,200,3),(211,140,111),'uint8')
        self.rgb[90:130,90:130]=244
        self.scan=np.full((200,200),243,'uint8')
        self.scan[103:105,91:105]=10
        self.guard=np.zeros((200,200),bool)
        self.guard[116:118,91:105]=True
        self.note=dict(panel=1,owner='Anne',part='skin',view='both',issue='missed',kind='skin',
                       color='#d38c6f',certainty='high',evidence='visible arm',target='wrist',location='near cuff',
                       point_2d=[535,535],bbox_2d=[450,450,650,650],sample_2d=[250,250])
        self.item=dict(context=dict(observations=[dict(panel=1,owner='Anne',kind='body',part='skin')]))

    def test_anchors_and_consensus(self):
        def segmentation(im,pt,box):
            l,t,r,b=box
            mask=np.zeros(im.shape[:2],bool)
            mask[t:b,l:r]=True
            return mask,dict(score=.91,agreement=.88)
        result,mask,proof=quality_patch.propose('Original',self.rgb,self.scan,self.guard,
                                                self.note,segment=segmentation)
        self.assertTrue(mask[107,107])
        self.assertFalse((mask & (self.guard|(self.scan<=32))).any())
        np.testing.assert_array_equal(result[~mask],self.rgb[~mask])
        self.assertLess(proof['after_distance'],proof['before_distance'])
        def bad(im,pt,box):
            m,a=segmentation(im,pt,box)
            if im.ndim==2:
                m[:]=False
            return m,a
        with self.assertRaises(ValueError):
            quality_patch.propose('Original',self.rgb,self.scan,self.guard,self.note,segment=bad)
        for update in (dict(sample_2d=[]),dict(sample_2d=[540,535]),dict(color='#000099'),
                       dict(certainty='review'),dict(issue='composition')):
            with self.assertRaises(ValueError):
                quality_patch.anchor(dict(self.note,**update),self.rgb,self.guard)

    def test_contained_screentone_under_type(self):
        guard=np.zeros_like(self.guard)
        guard[83:135,83:135]=True
        scan=self.scan.copy()
        scan[40:61,40:61]=175
        scan[91:124,91:124]=15
        scan[96:120,96:120]=175
        current=self.rgb.copy()
        current[guard]=scan[guard,None]
        locked=np.zeros_like(guard)
        note=dict(self.note,view='Original',bbox_2d=[465,465,615,615])
        def segment(im,pt,box):
            l,t,r,b=box
            mask=np.zeros(im.shape[:2],bool)
            mask[t+4:b-4,l+4:r-4]=True
            return mask,dict(score=.96,agreement=.89)
        def trial():
            return quality_patch.printed_island(current,scan,guard,locked,note,segment)
        result,mask,proof=trial()
        self.assertTrue(mask[107,107])
        self.assertFalse((mask & (~guard|locked|(scan!=175))).any())
        np.testing.assert_array_equal(result[~mask],current[~mask])
        self.assertGreaterEqual(mask.sum(),proof['print_island']*.88)
        verdict=dict(status='ok',reason='ok',decision='accept',bounds='clean',material='same')
        with patch.object(quality_patch,'printed_island',return_value=(result,mask,proof)) as island,\
             patch.object(q,'verify_patch',return_value=verdict):
            views,rows,diffs=q.review_materials(self.item,dict(pages=[]),scan,
                dict(Original=current,Remake=current),guard,[dict(note,view='both')],'codex',None,locked=locked)
            island.assert_called_once()
            self.assertEqual([row['state'] for row in rows],['accepted','review'])
            self.assertFalse(diffs['Remake'].any())
            np.testing.assert_array_equal(views['Original'],result)
            np.testing.assert_array_equal(views['Remake'],current)
        locked[106:110,106:110]=True
        with self.assertRaises(ValueError):
            trial()
        locked[:]=False
        scan[40:61,40:61]=212
        with self.assertRaises(ValueError):
            trial()
        scan[40:61,40:61]=175
        note['bbox_2d']=[490,490,580,580]
        with self.assertRaises(ValueError):
            trial()

    def test_light_stroke_through_screened_shadow(self):
        bounds=np.zeros_like(self.guard)
        bounds[50:150,50:150]=True
        scan=np.full_like(self.scan,15)
        scan[60:140,60:140]=245
        scan[60:140,60:75]=174
        scan[60:140,75:77]=255
        scan_mask=(scan>0)&bounds
        scan_mask[:,:76]=False
        scan_mask[scan<120]=False
        colour_mask=scan>120
        colour_mask[70:136,75:77]=False
        pic=np.full_like(self.rgb,(103,36,64))
        pic[87:126:3,63:73:2]=(43,13,38)
        pic[60:140,75:77]=(173,162,183)
        changed,mask,proof=quality_patch._screened_skin('Original',scan,pic,bounds,
                                                   scan_mask,colour_mask,(104,92),'#E7B499')
        self.assertTrue(mask[87:126,65:132].all())
        self.assertFalse((mask & ((scan<=32)|~bounds)).any())
        np.testing.assert_array_equal(changed[~mask],pic[~mask])
        self.assertLess(int(changed[87,65,0]),int(changed[88,65,0]))
        self.assertGreater(int(changed[87,65,0]),int(pic[87,65,0]))
        bounds[:,78:90]=False
        with self.assertRaises(ValueError):
            quality_patch._screened_skin('Original',scan,pic,bounds,scan_mask,colour_mask,
                                         (104,92),'#E7B499')

    def test_identity(self):
        with self.assertRaises(ValueError):
            q.consistent(dict(self.note,owner='Bob'),self.item,dict(pages=[]))
        with self.assertRaises(ValueError):
            q.consistent(dict(self.note,issue='wardrobe'),self.item,dict(pages=[]))
        self.assertFalse(q.consistent(self.note,self.item,dict(pages=[])))
        other=dict(self.note,kind='object',part='water',issue='material',sample_2d=[])
        with self.assertRaises(ValueError):
            q.consistent(other,self.item,dict(pages=[]))
        self.item['context']['observations'][0].update(kind='fluid',part='liquid')
        self.assertTrue(q.consistent(other,self.item,dict(pages=[])))
        with self.assertRaises(ValueError):
            q.consistent(dict(other,part='coat'),self.item,dict(pages=[]))

    def test_second_check_can_veto(self):
        proposal=self.rgb.copy()
        proposal[108,108]=0
        patch_mask=(proposal!=self.rgb).any(axis=2)
        answer=dict(status='ok',reason='edge',decision='accept',bounds='spill',material='same')
        with patch.object(quality_patch,'propose',return_value=(proposal,patch_mask,{})),\
             patch.object(q,'verify_patch',return_value=answer):
            new,decisions,_=q.review_materials(self.item,dict(pages=[]),self.scan,
                dict(Original=self.rgb,Remake=self.rgb),self.guard,[self.note],'codex',None)
        self.assertEqual([x['state'] for x in decisions],['review','review'])
        np.testing.assert_array_equal(new['Original'],self.rgb)
        self.assertTrue(q.accepted(dict(answer,bounds='clean')))


class Audit(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root=Path(temp.name).resolve()
        self.enterContext(patch.object(bp,'ROOT',root))
        self.enterContext(patch.object(bp,'detector',return_value=None))
        self.enterContext(patch.object(bp.layout,'layout',return_value=([[]],[(16,25,55,48)])))
        f=root/'input/Test/01.png'
        f.parent.mkdir(parents=True)
        scan=np.random.default_rng(42).integers(50,218,(350,320),dtype='uint8')
        Image.fromarray(scan).save(f)
        self.scan=dict(book='Test',name='01',position=0,size=[320,350],
                       file='Test/01.png',sha256=bp.digest(f))
        path=root/'Logs/raw.png'
        path.parent.mkdir()
        Image.fromarray(np.stack([scan+20,scan,scan-15],axis=2)).save(path)
        self.base=bp.folder('Test')
        self.page=bp.publish(self.scan,dict(file='Logs/raw.png',sha256=bp.digest(path)))

    def test_replay_and_integrity(self):
        before=bp.catalog(self.base,verify=True)
        with patch.object(ai,'ask',side_effect=AssertionError('online')):
            result=q.review(self.base,[0])
            self.assertEqual(result['checked'],1)
            with patch.object(q,'review_page',side_effect=AssertionError('repeat')):
                self.assertEqual(result,q.review(self.base,[0]))
        self.assertEqual(bp.catalog(self.base,verify=True),before)
        self.assertFalse((self.base/'Fixed').exists())
        self.assertIn('Контроль цвета',(self.base/'Quality.html').read_text('utf8'))
        dest=self.base/'Quality'/result['run']
        self.assertIn('<base href="../../">',(dest/'Report.html').read_text('utf8'))
        self.assertNotIn('<base href="../../">',(self.base/'Quality.html').read_text('utf8'))
        (dest/'Remake/01.png').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            q.review(self.base,[0])
        self.assertTrue(q.review(self.base,[0],stop=lambda:True)['paused'])

    def test_scope_and_refusal(self):
        self.assertEqual(q.neighbours([self.page],self.page),[])
        with patch.object(ai,'ask',side_effect=ai.AnalysisRefused('no')) as call:
            data=q.review(self.base,[0],provider='codex')
            self.assertEqual(data['uncertain'],1)
            self.assertEqual(data['adjusted'],0)
            self.assertEqual(call.call_count,1)
            self.assertEqual(call.call_args.args[0],'codex')
            self.assertEqual(len(call.call_args.args[-1]),3)
            self.assertEqual(q.review(self.base,[0],provider='codex'),data)
            self.assertEqual(call.call_count,1)

    def test_user_report_is_preserved(self):
        path=self.base/'Quality.html'
        path.write_text('personal','utf8')
        with self.assertRaises(ValueError):
            q.review(self.base,[0])
        self.assertEqual(path.read_text('utf8'),'personal')

    def test_archive_survives_subsequent_checks(self):
        run=q.review(self.base,[0])
        report=self.base/'Quality'/run['run']/'Report.html'
        original=report.read_bytes()
        with patch.object(ai,'ask',side_effect=ai.AnalysisRefused('no')):
            again=q.review(self.base,[0],provider='codex')
        self.assertNotEqual(run['run'],again['run'])
        self.assertEqual(original,report.read_bytes())
        self.assertIn(again['run'],(self.base/'Quality.html').read_text('utf8'))

    def test_saved_report_access_after_reopening_the_book(self):
        import moss_shelf
        self.assertFalse(moss_shelf.has_quality_report(self.base))
        q.review(self.base,[0])
        self.assertTrue(moss_shelf.has_quality_report(self.base))
        self.assertFalse(moss_shelf.has_quality_report(bp.edition_folder('Test','B')))
        page=bp.catalog(self.base)[0]
        versions=[dict(pair=True)]
        scans=[dict(scan=page['scan'])]
        moss_shelf.add_checked(self.base,scans,versions)
        self.assertTrue(versions[0]['checked'].is_file())
        versions[0]['checked-remake'].write_bytes(b'invalid')
        fresh=[dict(pair=True)]
        moss_shelf.add_checked(self.base,scans,fresh)
        self.assertEqual(fresh,[dict(pair=True)])
