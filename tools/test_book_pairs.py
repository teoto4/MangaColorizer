"""Synthetic fixtures only. No manga, GPU or model downloads needed."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parent))
import book_pairs as bp
import fix_studio
from mip import fix_local as fx
import moss_editions


class ReadingPair(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.enterContext(patch.object(bp,'ROOT',self.root))
        self.enterContext(patch.object(bp,'detector',return_value=None))
        self.enterContext(patch.object(bp.layout,'layout',return_value=[[(0,0,320,350)],[(10,10,40,26)]]))
        self.src = self.root/'input'/'Sample'/'01.png'
        self.src.parent.mkdir(parents=True)
        self.gray = np.random.default_rng(42).integers(50,218,(350,320),dtype=np.uint8)
        Image.fromarray(self.gray).save(self.src)
        self.scan = dict(book='Sample',name='01',position=0,size=[320,350],
                         file='Sample/01.png',sha256=bp.digest(self.src))
        self.rgb = np.stack([self.gray+25,self.gray,self.gray-20],axis=2)
        self.raw = self.asset('source.png',self.rgb)
        self.base = bp.folder('Sample')

    def asset(self,name,pixels):
        path = self.root/'Logs'/name
        path.parent.mkdir(exist_ok=True)
        Image.fromarray(pixels).save(path)
        return dict(file='Logs/'+name,sha256=bp.digest(path))

    def test_pair_and_reopen_no_render(self):
        item=bp.publish(self.scan,self.raw)
        self.assertEqual(item['Remake'],self.raw['sha256'])
        self.assertNotEqual(item['Remake'],item['Original'])
        self.assertEqual(bp.publish(self.scan,self.raw),item)
        with patch.object(moss_editions,'EditionFlow',side_effect=AssertionError('unexpected render')):
            result=bp.run_paired('Sample',[dict(scan=self.scan,mode='native')],[0],
                                 False,True,False,lambda *a:None,lambda:False)
        self.assertEqual(result['files'][0],self.base/'Original/01.png')
        self.assertTrue((self.base/'Review.html').is_file())
        self.assertTrue((self.base/'Fix 3.0.cmd').is_file())

    def test_production_worker_sink(self):
        from unittest.mock import Mock
        self.enterContext(patch.object(moss_editions,'ROOT',self.root))
        flow=Mock(book='Sample',rows=[dict(scan=self.scan,mode='native')],mode='original')
        with patch.object(moss_editions,'entry',return_value=dict(sha256=self.scan['sha256'])):
            worker=moss_editions.Edition(flow,[0],True)
            record=dict(raw=self.raw,source=self.scan,record={'checked':True},scan=self.scan)
            worker.ready[0]=record
            worker.emit(0,record)
            flow.pair_sink.assert_called_once_with(0,self.raw)
        self.assertFalse((self.root/'Result/Sample/Original').exists())

    def test_mask_and_translation(self):
        m=np.zeros_like(self.gray);m[15:21,14:35]=255
        data=self.rgb.copy();data[m>0]=[0,30,35]
        item=bp.publish(self.scan,self.raw,translation=self.asset('ru.png',data),
                        translation_mask=self.asset('mask.png',m))
        s=fix_studio.Studio(self.base)
        self.assertTrue(s.protection(item)[m>0].all())
        orig=bp.pixels(s.current(item,'Original')[1],'RGB')
        self.assertTrue(np.array_equal(orig[m>0],data[m>0]))
        self.assertTrue(np.array_equal(orig[10,12],np.repeat(self.gray[10,12],3)))

    def test_wrong_mask_fails_before_output(self):
        with self.assertRaises(ValueError):
            bp.publish(self.scan,self.raw,translation=self.asset('bad.png',255-self.rgb),
                       translation_mask=self.asset('mask.png',np.zeros_like(self.gray)))
        self.assertFalse((self.base/'Original/01.png').exists())

    def test_cover(self):
        result=bp.publish(self.scan,None,cover=True)
        self.assertEqual(result['Original'],result['Remake'])
        self.assertRaises(ValueError,fix_studio.Studio(self.base).preview,
                          dict(index=0,view='Original',text='Изменить цвет'))

    def test_isolated_edition_activates_only_on_full_coverage(self):
        first=bp.publish(self.scan,self.raw)
        name='2026-03-05 11-05'
        fresh=bp.edition_folder('Sample',name)
        self.assertEqual(bp.current_folder('Sample'),self.base)
        with self.assertRaises(ValueError):
            bp.activate('Sample',name)
        other=self.asset('second.png',self.rgb[...,::-1].copy())
        second=bp.publish(self.scan,other,edition=name)
        self.assertNotEqual(first['Remake'],second['Remake'])
        self.assertEqual(bp.current_folder('Sample'),self.base)
        self.assertEqual(bp.activate('Sample',name),fresh)
        self.assertEqual(bp.current_folder('Sample'),fresh)
        self.assertEqual(bp.read_page(self.base,'01'),first)
        self.assertEqual(fix_studio.Studio(fresh).pages,[second])
        res=bp.run_paired('Sample',bp.inventory(self.root/'input','Sample'),[0],
                          True,False,False,lambda *a:None,lambda:False,'codex')
        self.assertEqual(res['files'][0],fresh/'Original/01.png')
        self.assertEqual(bp.activate('Sample',''),self.base)
        with self.assertRaises(ValueError):
            bp.edition_folder('Sample','../bad')
        with self.assertRaises(ValueError):
            bp.read_page(fresh,'01',dict(self.scan,book='Another'))

    def test_shelf_tab_keeps_one_edition_until_reload(self):
        import moss_shelf
        self.enterContext(patch.object(moss_shelf,'ROOT',self.root))
        bp.publish(self.scan,self.raw)
        session=moss_shelf.Session()
        key=session.choose('Sample')['key']
        other=self.asset('second.png',self.rgb[...,::-1].copy())
        bp.publish(self.scan,other,edition='v2')
        new=bp.activate('Sample','v2')
        self.assertEqual(session.path(key,0,'remake').parent.parent,self.base)
        self.assertEqual(session.studio(key).base,self.base)
        key2=session.choose('Sample')['key']
        self.assertEqual(session.path(key2,0,'remake').parent.parent,new)
        self.assertEqual(session.studio(key2).base,new)
        self.assertEqual(session.studio(key).base,self.base)

    def test_desktop_shortcuts_keep_source_and_receipts_local(self):
        import desktop_books as db
        bp.publish(self.scan,self.raw)
        bp.refresh(self.base)
        desktop=self.root/'Desktop'
        links=db.shortcuts(desktop,self.base,'Sample','')
        self.assertEqual(len(links),5)
        for pair in links:
            dest=Path(pair['dest'])
            self.assertTrue(dest.is_relative_to(desktop))
            self.assertEqual(dest.suffix,'.lnk')
            self.assertTrue(Path(pair['source']).is_relative_to(self.base))
        with self.assertRaises(ValueError):
            db.directory(desktop,'Sample','../escape')
        with patch.object(db,'desktop_path',side_effect=AssertionError('not enabled')):
            self.assertEqual(db.link_if_enabled(self.root,self.base,'Sample',''),'')

    def test_collection_sources_do_not_alias_other_books(self):
        source=self.root/'input'/'Set'/'Volume'/self.src.name
        source.parent.mkdir(parents=True)
        source.write_bytes(self.src.read_bytes())
        scan=bp.collection_inventory('Set','Volume')[0]['scan']
        self.assertEqual(scan['file'],'Set/Volume/01.png')
        info=bp.publish(scan,self.raw,edition='v2')
        self.assertEqual(info['scan'],scan)
        with self.assertRaises(ValueError):
            bp.publish(dict(scan,file='Sample/01.png'),self.raw,edition='v3')
        with self.assertRaises(ValueError):
            bp.collection_inventory('..','Sample')

    def test_import_plan_preflight(self):
        manifest=Path('source.json')
        target=self.root/'Logs'/manifest
        one=dict(scan=self.scan,raw=self.raw)
        target.write_bytes(bp.serialize([one,one]))
        self.assertRaises(ValueError,bp.import_plan,manifest)
        self.assertFalse(self.base.exists())
        target.write_bytes(bp.serialize([one]))
        self.assertEqual(bp.import_plan(manifest),1)
        self.assertEqual(bp.import_plan(manifest),1)
        self.assertRaises(ValueError,bp.import_plan,Path('../source.json'))

    def test_no_overlapping_sessions_and_no_stale_scan(self):
        bp.publish(self.scan,self.raw)
        editor=fix_studio.Studio(self.base)
        with editor.busy:
            self.assertRaises(ValueError,editor.handle,'commit',{})
        self.assertRaises(ValueError,editor.handle,'__init__',{})
        self.assertRaises(ValueError,bp.read_page,self.base,'01',dict(self.scan,position=1))
        f=self.base/'.pages/01.png'
        f.write_bytes(b'changed')
        self.assertRaises(ValueError,editor.protection,editor.pages[0])

    def test_pair_stops_before_new_work(self):
        with patch.object(moss_editions,'EditionFlow',side_effect=AssertionError('unexpected render')):
            result=bp.run_paired('Sample',[dict(scan=self.scan,mode='native')],[0],
                                 False,True,False,lambda *a:None,lambda:True)
        self.assertTrue(result['paused'])
        self.assertFalse(result['files'])
        self.assertFalse(self.base.exists())

    def test_legacy_is_opt_in_never_resizes_scan(self):
        raw=self.asset('legacy.png',self.rgb[::2,::2])
        with self.assertRaisesRegex(ValueError,'размера'):
            bp.publish(self.scan,raw)
        with patch.object(bp.ink_color,'transfer',return_value=(self.rgb,self.gray>255,{})) as transfer:
            item=bp.publish(self.scan,raw,legacy_size=True)
        self.assertEqual(item['raw_size'],[160,175])
        self.assertTrue(np.array_equal(transfer.call_args.args[0],self.gray))
        self.assertEqual(transfer.call_args.args[1].shape,self.rgb.shape)

    def test_tamper_no_overwrite(self):
        bp.publish(self.scan,self.raw)
        f=self.base/'Original/01.png'
        f.write_bytes(b'manual')
        self.assertRaises(ValueError,bp.publish,self.scan,self.raw)
        self.assertEqual(f.read_bytes(),b'manual')

    def test_sidecar_is_bound_and_escaped(self):
        path=self.root/'Config/Story/Sample/01.json'
        path.parent.mkdir(parents=True)
        path.write_text('{}')
        self.assertRaises(ValueError,bp.context_for,self.scan)
        bad='</script><script>leak()</script>'
        path.write_bytes(bp.serialize(dict(sha256=self.scan['sha256'],synopsis=bad)))
        item=bp.publish(self.scan,self.raw,context=bp.context_for(self.scan))
        self.assertNotIn(bad.encode(),bp.reader_html(self.base,[item]))

    def test_edit_lifecycle(self):
        item=bp.publish(self.scan,self.raw)
        studio=fix_studio.Studio(self.base)
        key=item['Original']
        req=dict(index=0,view='Original',before=key,text='плащ синий')
        before=studio.current(item,'Original')[1]
        pixels=bp.pixels(before,'RGB')
        m=np.zeros(self.gray.shape,bool);m[78:102,72:100]=True
        new=fx.recolor(pixels,m,'3c71a0')
        with patch.object(fx,'propose',return_value=(new,m,{})):
            one=studio.preview(req)
            two=studio.preview(req)
        self.assertFalse((self.base/'Fixed').exists())
        self.assertRaises(ValueError,studio.commit,dict(req,token=one['token'],view='Remake'))
        accepted=studio.commit(dict(req,token=one['token']))
        self.assertRaises(ValueError,studio.commit,dict(req,token=two['token']))
        self.assertTrue(accepted['undo'])
        self.assertTrue(np.array_equal(bp.pixels(studio.current(item,'Original')[1],'RGB')[~m],pixels[~m]))
        self.assertEqual(studio.current(item,'Remake')[0],item['Remake'])
        self.assertEqual(studio.undo(dict(req,before=accepted['key'])),dict(key=key,undo=False))
        self.assertEqual(studio.current(item,'Original')[1],before)
        self.assertEqual((self.base/'Original/01.png').read_bytes(),before)
        self.assertTrue((self.base/'.history/Original/01'/(accepted['key']+'-mask.png')).is_file())
        work=self.base/'Fixed/Original/01.png'
        work.write_bytes(b'manual edit')
        self.assertRaises(ValueError,studio.current,item,'Original')
        self.assertEqual(work.read_bytes(),b'manual edit')

    def test_local_preview_uses_normal_history_and_rejects_bad_masks(self):
        self.rgb[77,58] = [23,21,32]
        self.raw = self.asset('source-with-ink.png',self.rgb)
        item = bp.publish(self.scan, self.raw)
        studio = fix_studio.Studio(self.base)
        req = dict(index=0, view='Remake', before=item['Remake'], text='проверка цвета ткани')
        mask = np.zeros(self.gray.shape, bool)
        mask[70:125, 45:105] = True
        edited = fx.recolor(self.rgb, mask, '67418a')
        protected = studio.protection(item)
        self.assertTrue(protected.any())
        with patch.object(fx, 'propose', side_effect=AssertionError('unexpected model call')):
            damaged = edited.copy()
            damaged[77,58] = [71,65,41]
            self.assertRaisesRegex(ValueError,'штрих',studio.preview_local,req,damaged,mask)
            for pixels, bad in [(edited, mask | protected), (edited, ~mask & ~protected),
                                (edited, mask[:-1]), (edited, mask.astype('uint8')),
                                (self.rgb, mask), (edited[::-1], mask)]:
                self.assertRaises(ValueError, studio.preview_local, req, pixels, bad)
            self.assertRaises(ValueError, studio.handle, 'preview_local', req)
            self.assertFalse(studio.pending)
            draft = studio.preview_local(req, edited, mask)
            self.assertEqual(draft['changed'], int((edited != self.rgb).any(axis=2).sum()))
            self.assertEqual(draft['mask_pixels'], int(mask.sum()))
            self.assertFalse((self.base/'Fixed').exists())
            applied = studio.commit(dict(req, token=draft['token']))
            self.assertTrue(np.array_equal(edited, bp.pixels(studio.current(item,'Remake')[1], 'RGB')))
            self.assertRaises(ValueError, studio.preview_local, req, edited, mask)
            self.assertEqual(studio.undo(dict(req, before=applied['key']))['key'], item['Remake'])

    def test_refuse_leak_and_text(self):
        item=bp.publish(self.scan,self.raw)
        studio=fix_studio.Studio(self.base)
        req=dict(index=0,view='Remake',before=item['Remake'],text='сменить цвет')
        m=np.zeros(self.gray.shape,bool);m[80:140,80:140]=True
        with patch.object(fx,'propose',return_value=(255-self.rgb,m,{})):
            self.assertRaises(ValueError,studio.preview,req)
        with patch.object(fx,'propose',return_value=(255-self.rgb,~m,{})):
            self.assertRaises(ValueError,studio.preview,req)
        self.assertFalse(studio.pending)
        self.assertRaises(ValueError,studio.handle,'image/-1/Original',None)
        self.assertRaises(ValueError,studio.handle,'image/0/..',None)


class Understanding(unittest.TestCase):
    def test_explicit_material_over_landmark(self):
        phrase = 'Под краем платья должна быть кожа.'
        self.assertEqual(fx.material(phrase, {'point':[40,55]}), 'skin')
        self.assertEqual(fx.material(phrase, {'part':'dress'}), 'clothing')
        self.assertEqual(fx.material('На плече должна быть майка.', {}), 'clothing')
        self.assertEqual(fx.material('У юбки не должна быть кожа.', {}), 'clothing')
        self.assertEqual(fx.material('На рукаве должны быть волосы.', {}), 'hair')
        self.assertEqual(fx.material('Рядом с ногой должно быть платье.', {}), 'clothing')

    def test_interrupted_edge_reconnects_only_attached_strips(self):
        rgb = np.full((260,240,3),[95,128,165],'uint8')
        mask = np.zeros(rgb.shape[:2],bool)
        mask[128:150,42:208] = True
        mask[:,85:115] = False
        guard = np.zeros_like(mask)
        guard[157:163,146:160] = True
        wider = mask.copy()
        wider[150:172] = mask[149]
        wider[180:184,60:140] = True  # detached object of the same colour
        meta = dict(crop=[0,0,240,150],segmenter='test')
        with patch.object(fx,'select',return_value=(wider,{})) as again:
            result, info = fx._recover_edge(rgb,guard,dict(point=[119,145]),'skin',
                                            [meta['crop']],mask,meta)
        again.assert_called_once()
        self.assertTrue(result[166,53] and result[166,184])
        self.assertFalse(result[181].any() or result[guard].any())
        self.assertEqual(info['added'], (result&~mask).sum())
        self.assertEqual(info['recovered_side'], 'bottom')
        self.assertFalse((mask&~result).any())

    def test_uncertain_edges_retain_first_proposal(self):
        rgb = np.full((260,240,3),[95,128,165],'uint8')
        mask = np.zeros(rgb.shape[:2],bool)
        mask[128:150,42:208] = True
        guard = np.zeros_like(mask)
        wider = mask.copy()
        wider[150:172] = mask[149]
        meta = dict(crop=[0,0,240,150],segmenter='test')
        def verify(panels=1,kind='skin',y=145):
            result, info = fx._recover_edge(rgb,guard,dict(point=[119,y]),kind,
                                            [meta['crop']]*panels,mask,meta)
            self.assertIs(result,mask)
            self.assertNotIn('added',info)
        with patch.object(fx,'select') as again:
            verify(panels=0)
            verify(panels=2)
            verify(kind='clothing')
            verify(y=130)
            for value in (0,255):
                rgb[151,42:208] = value
                verify()
            again.assert_not_called()
        rgb[150:] = [202,103,84]
        with patch.object(fx,'select',return_value=(wider,{})):
            verify()
        rgb[:] = [95,128,165]
        for invalid in (~mask, ~guard, np.roll(wider,19,axis=0)):
            with patch.object(fx,'select',return_value=(invalid,{})):
                verify()
        with patch.object(fx,'select',side_effect=ValueError('no alternate')):
            verify()

    def test_edge_orientation_and_stop_on_protected_divider(self):
        rgb = np.full((220,220,3),[119,134,193],'uint8')
        mask = np.zeros(rgb.shape[:2],bool)
        mask[110:130,55:175] = True
        wider = mask.copy()
        wider[130:150] = mask[129]
        guard = np.zeros_like(mask)
        guard[138] = True
        expected = wider.copy()
        expected[138:] = False
        locations = [
            ('bottom',[0,0,220,130],[110,126]),
            ('right',[0,0,130,220],[126,109]),
            ('top',[0,90,220,220],[109,93]),
            ('left',[90,0,220,220],[93,110]),
        ]
        for i,(side,crop,point) in enumerate(locations):
            def rotate(a):
                return np.ascontiguousarray(np.rot90(a,i))
            meta = dict(crop=crop,segmenter='test')
            with self.subTest(side=side), patch.object(fx,'select',return_value=(rotate(wider),{})):
                result, info = fx._recover_edge(rgb,rotate(guard),dict(point=point),'skin',
                                                [crop],rotate(mask),meta)
                self.assertEqual(info['recovered_side'],side)
                self.assertTrue(np.array_equal(result,rotate(expected)))

    def test_book_hypothesis_requires_repeat_agreement_and_owner(self):
        pages = [dict(name=str(i),context=dict(palette="Ida's hair brown. Ida's cape blue. "
                    "Man's hair brown. Ida's skin "+color+'.')) for i,color in enumerate(
                    ['peach','peach','peach','beige'])]
        found=fx.recurring_palette(pages)
        self.assertEqual(found,{"ida's hair brown":['0','1','2','3']})
        ctx=[(0,dict(palette='. '.join(found),inferred=found))]
        self.assertRaises(ValueError,fx.color_plan,'Волосы',{},ctx)
        color,why=fx.color_plan('волосы',dict(key="Ida's hair"),ctx)
        self.assertEqual(color,fx.COLORS['brown'])
        self.assertIn('гипотеза',why)
        self.assertEqual(fx.recurring_palette(pages[:2]),{})

    def test_fragments_protect_other_panel_and_face(self):
        rgb=np.full((220,230,3),200,'uint8')
        ids=np.zeros(rgb.shape[:2],'uint8')
        anchor=np.zeros_like(ids,dtype=bool)
        anchor[55:160,42:177]=True
        rgb[80:120,25:67]=[178,23,56]
        rgb[80:120,145:195]=[178,23,56]
        rgb[80:120,86:120]=[178,23,56]
        ids[80:120,86:120]=2
        rgb[172:207,60:145]=[178,23,56]
        m=fx.cloth_fragments(rgb,ids,anchor,'bd2345')
        self.assertTrue(m[97,29] and m[94,192])
        self.assertFalse(m[97,98] or m[180,91])
        self.assertIsNone(fx.cloth_fragments(rgb,ids,anchor,'bbbbaa'))

    def test_reject_empty_and_invalid_masks(self):
        rgb=np.zeros((80,100,3),'uint8')
        bad=np.zeros(rgb.shape[:2],bool)
        self.assertRaises(ValueError,fx.recolor,rgb,bad,'aa3366')
        self.assertRaises(ValueError,fx.recolor,rgb,~bad,'red')
        self.assertRaises(ValueError,fx.propose,rgb,bad,[],[(0,{})],'#aa3366',[100,80])
        self.assertRaises(ValueError,fx.propose,rgb,bad,[],[(0,{})],'#aa3366',[4,3],.9,[-1,4])

    def test_skin_retains_local_blush(self):
        rgb=np.full((32,54,3),[199,166,142],'uint8')
        rgb[:,25:]=[224,153,154]
        m=np.ones(rgb.shape[:2],bool)
        out=fx.recolor(rgb,m,'f9c5a1',skin=True)
        self.assertGreater(int(out[15,33,0])-int(out[15,33,1]),
                           int(out[15,11,0])-int(out[15,11,1])+8)

    def test_grounding_contract(self):
        good={'bbox_2d':[65,100,410,660],'point_2_d':[280,500]}
        self.assertEqual(fx.parse_box(json.dumps(good),(200,300,3))['point'],[84,100])
        for bad in [{},dict(good,point_2d=[30,999]),dict(good,bbox_2d=[1,2,-1,50]),
                    dict(good,point_2d=['50',7]),dict(good,bbox_2d=[0,0,1000,1000])]:
            self.assertRaises(ValueError,fx.parse_box,json.dumps(bad),(200,300,3))

    def test_target_vs_error(self):
        self.assertIsNone(fx.explicit('В нижнем кадре диадема ошибочно серебристая. Верни цвет из описания.'))
        self.assertIsNone(fx.explicit('В верхнем кадре у матери красные волосы. Верни оттенок по сюжету.'))
        self.assertEqual(fx.explicit('Сейчас она зелёная. Сделай золотой.'),fx.COLORS['gold'])
        self.assertEqual(fx.explicit('В синей комнате перекрась плащ в бордовый.'),fx.COLORS['burgundy'])
        self.assertEqual(fx.explicit('Используй #12ABcc'),'12abcc')

    def test_no_owner_leak(self):
        plan=[(0,dict(palette="B, Ida's hair brown.")),(-1,dict(palette="L, Mira's hair black."))]
        loc=dict(part='hair',key="Mira's hair")
        self.assertEqual(fx.color_plan('волосы',loc,plan)[0],fx.COLORS['black'])
        self.assertRaises(ValueError,fx.color_plan,'волосы',dict(loc,key="Another's hair"),plan)
        plan[0][1]['palette']+=" Mira's hair blond."
        self.assertRaises(ValueError,fx.color_plan,'волосы',{},plan)
        self.assertEqual(fx.color_plan('волосы',loc,plan)[0],fx.COLORS['blond'])

    def test_local_color_does_not_replace_luma_detail(self):
        g=np.arange(256,dtype='uint8')
        rgb=np.repeat(np.tile(g,(40,1))[:,:,None],3,axis=2)
        mask=np.zeros(rgb.shape[:2],bool);mask[9:31,40:211]=True
        out=fx.recolor(rgb,mask,'c78622')
        self.assertTrue(np.array_equal(out[~mask],rgb[~mask]))
        self.assertGreater(np.ptp(out[mask,1]),95)
        self.assertLess(float(np.max(np.abs((out[mask].astype('f')-rgb[mask])@[.299,.587,.114]))),1)


if __name__=='__main__':
    unittest.main()
