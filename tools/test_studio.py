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
from mip import studio_render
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

    def test_gpu_job_excludes_competitor(self):
        with local_gpu_job(self.root):
            with self.assertRaises(ValueError):
                with local_gpu_job(self.root):pass
        with local_gpu_job(self.root):pass


if __name__=='__main__':
    unittest.main(verbosity=2)
