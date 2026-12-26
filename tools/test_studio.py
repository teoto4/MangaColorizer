"""Verify character documents, generation jobs and the Start handoff locally."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))
import guide
from mip import studio_render, studio_layers
from mip.runtime import digest,local_gpu_job
from mip.studio_cards import Studio, work_key
from mip.studio_service import Controller


class StudioTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup((tmp:=tempfile.TemporaryDirectory()).cleanup)
        self.root=Path(tmp.name)
        self.folder=self.root/'input'/'Chapter'
        self.folder.mkdir(parents=True)
        self.repo=Studio(self.root)
        self.work=work_key(self.repo.source,self.folder)
        self.pages=[self.folder/f'p{x}.png' for x in range(3)]
        for i,path in enumerate(self.pages):Image.new('L',(128,128),80*i).save(path)
        self.plan={}
        for i,file in enumerate(self.pages):
            key='C1' if i<2 else 'C2'
            face=[10,20,42,52]
            row=dict(card={'key':key,'name':key,'person':'woman','hair':'каштановые','clothes':'свитер'},
                     panel=0,face=face,view=[4,12,53,67],rect=[3,8,64,122])
            self.plan[file.name]=dict(sha=digest(file),cast=[row],scene={},frames={},areas=[])
        self.repo.import_plan(self.folder,self.plan,'fixture')
        self.first=next(c['id'] for c in self.repo.load(self.work)[1]['cards'].values() if c['name']=='C1')

    def change(self,action,**data):
        r,_=self.repo.load(self.work)
        self.repo.mutate(self.work,r,dict(action=action,id=self.first,**data))

    def test_exact_book_scope_and_stable_links(self):
        self.assertIsNone(self.repo.enrich(self.folder,self.pages,None))
        card=self.repo.load(self.work)[1]['cards'][self.first]
        self.assertEqual(card['palettes']['assumed']['hair'],'каштановые')
        self.assertFalse(card['palettes']['confirmed'])
        revised={name:{**page,'cast':[dict(item,card={**item['card'],'key':'renumbered-'+item['card']['key']})
                                     for item in page['cast']]} for name,page in self.plan.items()}
        _,_,inserted,conflicts=self.repo.import_plan(self.folder,revised,'rescan')
        self.assertEqual((inserted,conflicts),(0,0))
        self.change('edit',name='Renamed',person='woman',features='Side part',
                    palettes={'confirmed':{'hair':'чёрные'},'assumed':{'skin':'#ffffff'},
                              'lighting':{'hair':'violet light'}},approve=True)
        approved=self.repo.enrich(self.folder,self.pages,self.plan)
        item=approved[self.pages[0].name]['cast'][0]
        self.assertEqual(item['card']['hair'],'чёрные')
        self.assertNotIn('skin',item['card'])
        self.assertEqual(item['studio']['character'],self.first)
        self.assertEqual(item['studio']['lighting']['hair'],'violet light')
        self.assertNotIn('studio',approved[self.pages[2].name]['cast'][0])
        self.assertEqual(self.plan[self.pages[0].name]['cast'][0]['card']['hair'],'каштановые')
        unscanned=self.repo.enrich(self.folder,self.pages,None)
        self.assertEqual(set(unscanned),{p.name for p in self.pages[:2]})
        Image.new('L',(128,128),195).save(self.pages[0])
        self.assertNotIn(self.pages[0].name,self.repo.enrich(self.folder,self.pages,None))

    def test_merge_split_version_restore_and_outfits(self):
        _,old=self.repo.load(self.work)
        card=old['cards'][self.first]
        first_ref=next(iter(card['refs']))
        for name,color in [('Sweater','#aa2233'),('Jacket','#334477')]:
            self.change('outfit',name=name,description=name,colors={'clothes':color},
                        refs=[first_ref] if name=='Sweater' else [],chapters=['Chapter'],approve=True)
        revision,state=self.repo.load(self.work)
        self.assertEqual(len(state['cards']),2)
        self.assertEqual(len(state['cards'][self.first]['outfits']),3)
        self.change('split',refs=[first_ref],name='Another person')
        _,state=self.repo.load(self.work)
        other=next(c['id'] for c in state['cards'].values() if c['name']=='Another person')
        self.assertIn(first_ref,state['cards'][other]['refs'])
        self.assertNotIn(first_ref,state['cards'][self.first]['refs'])
        self.change('merge',source=other)
        _,state=self.repo.load(self.work)
        self.assertEqual(state['redirects'][other],self.first)
        self.assertIn(first_ref,state['cards'][self.first]['refs'])
        self.change('restore',version=revision)
        self.assertNotIn(other,self.repo.load(self.work)[1]['redirects'])
        with self.assertRaises(ValueError):
            self.repo.mutate(self.work,revision,dict(action='restore',id=self.first,version=1))
        series=self.repo.source/'Series'
        self.assertEqual(work_key(self.repo.source,series/'Chapter 1'),
                         work_key(self.repo.source,series/'Chapter 2'))

    def test_controller_four_views_and_review(self):
        session=guide.Session(self.repo.source,self.root/'Result',self.root/'Logs/guides')
        ctl=Controller(self.root,session)
        revision,_=self.repo.load(self.work)
        def fake(root,folder,refs,prompt,view,stance,seed,**kw):
            self.assertEqual(len(refs),2)
            self.assertEqual('pose diagram' in prompt,view!='front')
            self.assertEqual(kw['guide_image'],view!='front')
            folder.mkdir(parents=True)
            dest=folder/'candidate.png'
            studio_render.geometry(view,stance,(200,250)).save(dest)
            return dict(image_sha256=digest(dest),seed=seed)
        with patch.object(studio_render,'render',side_effect=fake),patch.object(
            studio_render,'evaluate',return_value={'faces':0,'face_distance':None}
        ):
            ctl.generate('Chapter',dict(id=self.first,revision=revision,view='front',pose='stand',
                                        expression='neutral',seed=42,series=True,count=2))
        card=next(c for c in ctl.collection('Chapter')['cards'] if c['id']==self.first)
        self.assertEqual({c['view'] for c in card['candidates']},{'front','side','back','angle'})
        variant=next(c for c in card['candidates'] if c['view']=='front')
        self.assertTrue(ctl.asset('Chapter',self.first,variant['id']).startswith(b'\x89PNG'))
        def revision_render(root,folder,refs,prompt,view,stance,seed,**kw):
            self.assertEqual(len(refs),3)
            self.assertIn('bring back dark eyebrows',prompt)
            folder.mkdir(parents=True)
            dest=folder/'candidate.png'
            studio_render.geometry(view,stance,(200,250)).save(dest)
            return dict(image_sha256=digest(dest),seed=seed)
        with patch.object(studio_render,'render',side_effect=revision_render),patch.object(
            studio_render,'evaluate',return_value={'faces':0,'face_distance':None}
        ):
            ctl.generate('Chapter',dict(id=self.first,revision=revision,view='front',pose='stand',
                                        expression='neutral',seed=42,count=1,parent=variant['id'],
                                        correction='bring back dark eyebrows'))
        current=next(c for c in ctl.collection('Chapter')['cards'] if c['id']==self.first)
        self.assertEqual(len(current['candidates']),5)
        self.assertTrue(any(v.get('parent')==variant['id'] for v in current['candidates']))
        self.assertIsNone(self.repo.enrich(self.folder,self.pages,None))
        with self.assertRaises(ValueError):self.change('primary',candidate=variant['id'])
        self.change('approve',candidate=variant['id'])
        self.change('primary',candidate=variant['id'])
        plan=self.repo.enrich(self.folder,self.pages,None)
        self.assertEqual(plan[self.pages[0].name]['cast'][0]['studio']['asset'],variant['id'])
        self.change('reject',candidate=variant['id'])
        plan=self.repo.enrich(self.folder,self.pages,None)
        self.assertIsNone(plan[self.pages[0].name]['cast'][0]['studio']['asset'])

    def test_layers_and_invalidation(self):
        session=guide.Session(self.repo.source,self.root/'Result',self.root/'Logs/guides')
        ctl=Controller(self.root,session)
        def fake(root,folder,card,layer,engine,view,stance,expression,outfit,seed,face,body,**kw):
            folder.mkdir(parents=True)
            dest=folder/'candidate.png'
            if layer=='wardrobe':
                self.assertIsNotNone(kw['basis'])
            studio_render.geometry(view,stance,(200,250)).save(dest)
            return dict(image_sha256=digest(dest),seed=seed),'test',[]
        def generate(layer,**params):
            rev,state=self.repo.load(self.work)
            card=state['cards'][self.first]
            spec=dict(revision=rev,id=self.first,layer=layer,engine='snap3',pose='stand',
                      expression='neutral',view='front',count=1)
            ctl.generate('Chapter',{**spec,**params})
            return next(c for c in self.repo.generation_rows(self.work,card) if c['layer']==layer)
        card=self.repo.load(self.work)[1]['cards'][self.first]
        outfit=next(iter(card['outfits']))
        with patch.object(studio_layers,'draw',side_effect=fake),patch.object(
            studio_render,'evaluate',return_value={'faces':0,'bodies':1,'observations':[]}
        ):
            with self.assertRaises(ValueError):
                generate('base',camera='high',pin=True)
            base=generate('base')
            opts=dict(basis=base['id'],outfit=outfit)
            with self.assertRaises(ValueError):
                generate('wardrobe',**opts)
            self.change('approve',candidate=base['id'])
            with self.assertRaises(ValueError):
                self.change('primary',candidate=base['id'])
            fitted=generate('wardrobe',view='back',**opts)
            self.assertEqual(fitted['view'],'front')
            self.assertEqual(fitted['basis'],base['id'])
            self.change('approve',candidate=fitted['id'])
            self.change('primary',candidate=fitted['id'])
            self.change('reject',candidate=base['id'])
            result=self.repo.load(self.work)[1]['cards'][self.first]
            self.assertIsNone(result['main'])
            self.assertNotIn(fitted['id'],result['variant_decisions'])
            with self.assertRaises(ValueError):self.change('approve',candidate=fitted['id'])

    def test_preserve_inks_and_mask(self):
        import numpy as np
        gray=np.tile(np.arange(256,dtype='uint8'),(240,1))
        src=Image.fromarray(gray)
        result,stats=studio_layers.lock_ink(src,Image.new('RGB',src.size,'#ffd3c5'))
        self.assertTrue(np.all(np.asarray(result)[gray<=32]==gray[gray<=32,None]))
        self.assertEqual(stats['protected_pixels'],33*240)
        base=src.convert('RGB')
        mask=Image.new('L',base.size,0)
        mask.paste(255,(24,50,186,225))
        points=np.ones((17,3))
        with patch.object(studio_layers,'pose_points',return_value=points):
            out,meta=studio_layers.fitted(base,Image.new('RGB',base.size,'#123456'),mask,50)
        self.assertEqual(meta['outside_changed'],0)
        self.assertFalse(np.array_equal(out,base))
        shifted=points.copy()
        shifted[:,0]+=100
        with patch.object(studio_layers,'pose_points',side_effect=[points,shifted]):
            with self.assertRaises(ValueError):studio_layers.fitted(base,base,mask,50)

    def test_head_source_and_layer_guards(self):
        import numpy as np
        import surfaces
        source=np.zeros((370,250),dtype='uint8')
        alpha=np.zeros_like(source,dtype='float32')
        alpha[24:355,53:192]=1
        with patch.object(
                surfaces,'foreground',return_value=alpha),patch('semantic.session',return_value=None):
            guide,mask,matrix=studio_layers.source_head(Image.fromarray(source),[67,64,174,151])
            self.assertEqual(guide.size,(640,960))
            self.assertEqual(matrix[0][0],matrix[1][1])
            self.assertEqual(mask.getpixel((320,90)),0)
            self.assertEqual(mask.getpixel((320,600)),255)
            with self.assertRaises(ValueError):
                studio_layers.source_head(Image.fromarray(source),[67,0,174,151])
        pieces=np.full((640,480),255,'uint8')
        pieces[26:620,165:296]=12
        self.assertTrue(studio_layers.single_figure(Image.fromarray(pieces)))
        pieces[120:335,340:442]=21
        self.assertFalse(studio_layers.single_figure(Image.fromarray(pieces)))
        original=Image.fromarray(pieces).convert('RGB')
        zone=Image.new('L',original.size,0)
        zone.paste(255,(0,112,480,640))
        converted=studio_layers.clothing_canvas(original,zone)
        self.assertTrue(np.array_equal(np.array(original)[:112],np.array(converted)[:112]))
        self.assertFalse(np.array_equal(original,converted))

    def test_layer_prompts(self):
        card={'person':'woman','guide_clothes':'red sweater'}
        outfit={'name':'white short sleeve shirt','description':''}
        _,clothes,_=studio_layers.describe(card,'wardrobe','front','stand','neutral',outfit)
        self.assertIn('short sleeve',clothes)
        self.assertNotIn('long sleeves',clothes)
        _,base,pose=studio_layers.describe(card,'base','angle','stand','neutral',None)
        self.assertNotIn('sweater',base)
        self.assertIn('front of torso clearly visible',pose)

    def test_adapter_scope_and_holdout(self):
        from mip import studio_library as library
        import json
        card=self.repo.load(self.work)[1]['cards'][self.first]
        ref=next(iter(card['refs'].values()))
        entry=dict(id='sample',kind='character',owner=card['id'],anchors=[ref['id']],
                   book_pages=[ref['page_sha']],strength=.8)
        self.repo.db.append(self.work,library.KIND,'sample',entry,dict(source='test'))
        request=dict(character_adapter='sample')
        self.assertEqual(library.resolve(self.repo,self.work,card,request)[0]['strength'],.8)
        for work,other in [('other',card),(self.work,dict(card,id='another')),
                          (self.work,dict(card,refs={}))]:
            with self.assertRaises(ValueError):
                library.resolve(self.repo,work,other,request)
        with self.assertRaises(ValueError):
            library.resolve(self.repo,self.work,card,dict(style_adapter='sample'))
        for i in range(4):
            path=self.folder/f'big{i}.png'
            Image.new('L',(180,300),i+34).save(path)
            key='big'+str(i)
            card['refs'][key]=dict(ref,id=key,page_sha=digest(path),
                     path='Chapter/'+path.name,portrait=[20,20,115,125],body=[0,0,180,300])
        folder=self.root/'corpus'
        folder.mkdir()
        data=json.loads(library.prepare(self.repo,card,card['refs'],'character',folder,[]).read_text('utf8'))
        self.assertTrue(data['holdout'])
        self.assertFalse(set(data['holdout']).intersection(s['page_sha256'] for s in data['samples']))

    def test_move_training_evidence_revokes_candidate(self):
        card=self.repo.load(self.work)[1]['cards'][self.first]
        face,other=card['refs']
        key='b'*32
        image=self.root/'Logs'/'character-studio'/key/'candidate.png'
        image.parent.mkdir(parents=True)
        Image.new('L',(80,80),120).save(image)
        self.repo.db.append(self.work,'studio.adapter','test',
                            dict(id='test',kind='character',anchors=[other]),dict(source='test'))
        self.repo.db.append(self.work,'character.candidate',key,
            dict(id=key,character=self.first,inputs=[face],slot='front',
                 recipe=dict(profiles=[dict(id='test')],image_sha256=digest(image))),dict(source='test'))
        self.change('approve',candidate=key)
        self.change('split',refs=[other],name='Other')
        card=self.repo.load(self.work)[1]['cards'][self.first]
        self.assertNotIn(key,card['variant_decisions'])
        with self.assertRaises(ValueError):
            self.change('approve',candidate=key)

    def test_turn_advisory(self):
        import numpy as np
        im=Image.new('L',(640,960))
        front=np.ones((17,3))
        front[[5,11],0]=[170,110]
        side=front.copy()
        side[:,0]*=.45
        with patch.object(studio_layers,'pose_points',side_effect=[front,front,front,side,front,None]):
            self.assertTrue(studio_layers.turn_check(im,im,'angle')['possible_front'])
            self.assertFalse(studio_layers.turn_check(im,im,'side')['possible_front'])
            self.assertIsNone(studio_layers.turn_check(im,im,'side'))
        self.assertIsNone(studio_layers.turn_check(im,im,'back'))

    def test_gpu_job_excludes_competitor(self):
        with local_gpu_job(self.root):
            with self.assertRaises(ValueError):
                with local_gpu_job(self.root):pass
        with local_gpu_job(self.root):pass

    def test_feature_matte_hides_occluded_eye_and_locks_outside(self):
        from mip import studio_acting as act
        import numpy as np
        p=np.zeros((28,3),dtype='f')
        p[:5,:2]=[(40,95),(55,138),(101,162),(145,140),(158,92)]
        p[11:17,:2]=[(53,85),(70,76),(81,85),(58,89),(69,93),(75,88)]
        p[17:23,:2]=p[11:17,:2]+(60,0)
        p[23:,:2]=[(97,107),(81,135),(102,130),(117,134),(103,140)]
        p[11:,2]=.87
        p[17:23,2]=.09
        mask,visible=act.matte((200,200),[40,50,160,169],p)
        self.assertEqual(visible,['left','mouth'])
        self.assertEqual(mask.getpixel((130,86)),0)
        self.assertEqual(mask.getpixel((101,162)),0)
        self.assertEqual(mask.getpixel((66,85)),255)
        before=Image.new('RGB',(310,502),'brown')
        after,alpha=act.reinsert(before,(22,9,119,106),Image.new('RGB',mask.size,'white'),mask)
        changed=np.any(np.array(after)!=np.array(before),axis=2)
        self.assertGreater(changed.sum(),0)
        self.assertFalse(changed[np.array(alpha)==0].any())
        p[24:,2]=.11
        with self.assertRaises(ValueError):act.matte((200,200),[40,50,160,169],p)

    def test_acting_queue_and_reuse_require_confirmation(self):
        from mip import studio_acting as act
        card=self.repo.load(self.work)[1]['cards'][self.first]
        self.assertNotIn('ahegao',act.SERIES)
        self.assertNotIn('tears',act.SERIES)
        tasks=act.queue(self.root,card,[],self.pages[0],(512,576),act.SERIES,710,2)
        self.assertEqual(len(tasks),10)
        self.assertEqual(len({t['output'] for t in tasks}),10)
        self.assertEqual(len({t['text'] for t in tasks}),5)
        self.assertEqual({t['seed'] for t in tasks},{710,711})
        self.assertTrue(all('smile' in t['negative'] for t in tasks if t['expression']!='smile'))
        with self.assertRaises(ValueError):
            act.confirmed(self.repo,card,[dict(id='x',layer='expression')],'x')
        with self.assertRaises(ValueError):
            act.merge(Image.new('RGB',(40,40)),Image.new('RGB',(40,40)),Image.new('L',(12,12)))

    def test_special_expression_is_an_explicit_single_request(self):
        from mip import studio_acting as act
        from types import SimpleNamespace
        card=self.repo.load(self.work)[1]['cards'][self.first]
        for value in (False,None,'true',1):
            with self.assertRaisesRegex(ValueError,'взрослого'):
                act.create(SimpleNamespace(repo=self.repo),'Chapter',dict(engine='snap3',adult=value),
                           self.work,1,card,'ahegao',710,1)
        task,=act.queue(self.root,card,[],self.pages[0],(512,576),['tears'],710,1)
        self.assertIn('crying',task['text'])
        self.assertEqual(task['seed'],710)
        self.assertFalse((self.root/'Logs/studio-acting').exists())

    def test_study_does_not_feed_start_or_unpack_archives(self):
        import batch,study,zipfile
        src=self.root/'input'
        folder=src/'Study'/'mixed'
        folder.mkdir(parents=True)
        data=self.pages[0].read_bytes()
        (folder/'a.png').write_bytes(data)
        with zipfile.ZipFile(folder/'test.cbz','w') as archive:
            archive.writestr('meta.json','{"tags":[{"type":"artist","name":"A"},{"type":"group","name":"B"}]}')
            archive.writestr('../outside.png',data)
            archive.writestr('story/10.png',data)
            archive.writestr('story/2.png',data)
            archive.writestr('x.exe',b'ignored')
            archive.writestr('<x>.png',b'not png')
        self.assertEqual(batch.inputs(src,True),self.pages)
        self.assertEqual(batch.inputs(src,False),self.pages)
        rows=study.inventory(src/'Study')
        credits=rows[-1]['credit']
        self.assertEqual((credits['artist'],credits['circle'],credits['confirmed']),('A','B',False))
        self.assertEqual(study.summarize(rows)[-1]['pages'],2)
        study.compare_input(rows,src)
        self.assertEqual(sum('also_in_input' in r for r in rows),3)
        self.assertEqual(sum('duplicate_of' in r for r in rows),2)
        self.assertEqual(sum('error' in r for r in rows),2)
        self.assertTrue(rows[-2]['source'].endswith('/2.png'))
        self.assertFalse((folder.parent/'outside.png').exists())
        out=self.root/'report'
        study.report(rows,out)
        self.assertNotIn('<x>',(out/'index.html').read_text('utf8'))

    def test_study_pairs_require_single_match_and_stable_files(self):
        import study,study_pairs
        from PIL import ImageDraw
        root=self.root/'input'/'Study'
        pair=root/'pair'
        pair.mkdir(parents=True)
        image=Image.new('RGB',(180,240),'#e9b899')
        ImageDraw.Draw(image).ellipse((22,20,159,165),outline='black',width=4)
        image.save(pair/'1.png')
        image.convert('L').save(pair/'1.webp',lossless=True)
        image.save(pair/'2.png')
        rows=study.inventory(root)
        first,missing=study_pairs.inspect_pairs(root,rows)
        self.assertIn('error',missing)
        self.assertEqual(first['bw'],'pair/1.webp')
        self.assertLess(first['mean_gray_delta'],2)
        self.assertGreater(first['registration']['raw'],.95)
        self.assertFalse(first['confirmed'])
        (pair/'1.png').write_bytes(b'changed')
        self.assertIn('error',study_pairs.inspect_pairs(root,rows)[0])

    def test_paired_zip_ignores_resource_forks_and_rejects_unpaired_pages(self):
        import zipfile
        import importlib.util
        spec=importlib.util.spec_from_file_location('audit_pairs',ROOT/'tools/audit_pairs.py')
        audit_pairs=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(audit_pairs)
        bw,color=self.root/'in.zip',self.root/'out.zip'
        for path,folder in [(bw,'input'),(color,'output')]:
            with zipfile.ZipFile(path,'w') as archive:
                archive.writestr('__MACOSX/._page.png',b'resource fork')
                archive.writestr(folder+'/._page.png',b'resource fork')
                archive.writestr(folder+'/page.png',self.pages[0].read_bytes())
        result=audit_pairs.audit([('test',audit_pairs.zip_rows(bw,color))])
        self.assertEqual((result['count'],result['unique']),(1,1))
        with zipfile.ZipFile(color,'a') as archive:
            archive.writestr('another.png',self.pages[1].read_bytes())
        with self.assertRaises(ValueError):list(audit_pairs.zip_rows(bw,color))

    def test_credit_fallback_ignores_invalid_metadata(self):
        import study,zipfile
        with zipfile.ZipFile(self.root/'sample.zip','w') as z:
            z.writestr('meta.json','not a document')
            credit=study.attribution('123 - [Circle (Artist)] Book.zip',z)
            self.assertEqual((credit['artist'],credit['circle'],credit['source']),('Artist','Circle','filename'))
            self.assertEqual(study.attribution('123 - Title.zip',z)['source'],'unknown')


if __name__=='__main__':
    unittest.main(verbosity=2)
