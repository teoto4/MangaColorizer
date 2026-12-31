"""Synthetic batch, real archive, pipeline contracts and receipts. No service or device."""
import io
import json
from pathlib import Path
import stat
import sys
import unittest
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parent))
import clean_books as batch
import book_pairs as bp
import sync_export
from test_manga_ai import answer, surface
import test_large_native as fixture


class CleanBatch(unittest.TestCase):
    def setUp(self):
        fixture.LargeNative.setUp(self)
        self.enterContext(patch.object(bp,'detector',return_value=None))
        self.enterContext(patch.object(bp.layout,'layout',return_value=([],[])))
        self.enterContext(patch.object(bp.ink_color,'transfer',side_effect=lambda g,d,m:
                          (d.copy(),np.zeros_like(g,dtype=bool),{})))
        self.archive=self.root/'input/Shelf/Volume.zip'
        self.archive.parent.mkdir()
        self.requests=[]
        self.enterContext(patch.object(batch.ai,'ask',side_effect=self.adviser))
        self.write()

    fake_moss=fixture.LargeNative.fake_moss

    def write(self):
        with ZipFile(self.archive,'w') as archive:
            for n,size in ((10,(344,2355)),(2,(456,500)),(1,(450,450))):
                b=io.BytesIO()
                Image.new('RGB',size,'blue' if n==1 else '#ababab').save(b,'PNG')
                archive.writestr('folder/'+str(n)+'.png',b.getvalue())

    def adviser(self,provider,task,data,images):
        self.requests.append((task,data.get('number')))
        self.assertEqual(provider,'codex')
        self.assertTrue(images)
        if task=='overview':
            return dict(status='ok',reason='',summary='A walk.',cast=[],continuity='daytime')
        self.assertEqual(task,'page')
        self.assertIn('zone=accessory',data['zone_guide'])
        return answer(surface())

    def load(self):
        return batch.load_zip('Shelf','Volume.zip','Volume','Edition')

    def plan(self):
        args=self.load()
        batch.plan_book(*args,provider='codex',notify=lambda msg:None)
        return args

    def test_import_plan_resume_release_and_export(self):
        base,job,rows=self.plan()
        self.assertEqual([r['mode'] for r in rows],['preserve','native','oversize'])
        self.assertEqual(self.requests,[('overview',None),('page',1),('page',2),('page',3)])
        self.assertFalse((base/'Memory.json').exists())
        self.plan()
        self.assertEqual(len(self.requests),4)
        cb=dict(notify=lambda msg:None)
        self.assertIsNone(batch.render_book(base,job,rows,stop=lambda:len(self.calls)>=1,**cb))
        self.assertFalse((job/'rendered.json').exists())
        self.assertEqual(len(batch.ai_memory.snapshot(base)['pages']),2)
        with self.assertRaises(FileNotFoundError):
            batch.audit_book(base,job,rows,provider=None,**cb)
        a=batch.render_book(base,job,rows,**cb)
        self.assertEqual(a['completed'],3)
        self.assertEqual(batch.render_book(base,job,rows,**cb),a)
        self.assertEqual(len(self.calls),3)
        summary=batch.audit_book(base,job,rows,provider=None,**cb)
        self.assertEqual(summary['checked'],3)
        result=sync_export.export_book(base,summary['run'],library_dir=self.root/'Site',
                                       zip_dir=self.root/'Archives',rows=rows)
        self.assertEqual(result['pages'],3)
        self.assertEqual(result['speeds'][0],0)
        self.assertEqual(len(self.requests),4)

    def test_change_draft_rejected_before_render(self):
        args=self.plan()
        path=args[1]/'plans/002.json'
        data=json.loads(path.read_bytes())
        data['value']['context']['prompt']='wrong'
        path.write_text(json.dumps(data),encoding='utf8')
        with self.assertRaises(ValueError):
            batch.render_book(*args)
        self.assertFalse(self.calls)

    def test_stop_plan_resumes_without_future_memory(self):
        args=self.load()
        batch.plan_book(*args,provider='codex',stop=lambda:len(self.requests)==2,notify=lambda s:None)
        self.assertFalse((args[1]/'planned.json').exists())
        self.assertEqual(bp.catalog(args[0]),[])
        self.plan()
        self.assertEqual(len(self.requests),4)

    def test_accessory_keeps_bare_area_and_does_not_authorise_a_shirt(self):
        state={('now','A','upper'):'bare'}
        memory=dict(base_tones=[])
        item=surface(part='arm band',zone='accessory',evidence='cuff around the forearm')
        ctx,state=batch.ai_plan.compile_page(answer(item),memory,state,False)
        self.assertIn('arm band',ctx['prompt'])
        self.assertEqual(state[('now','A','upper')],'bare')
        with self.assertRaisesRegex(ValueError,'wardrobe transition'):
            batch.ai_plan.compile_page(answer(surface()),memory,state,False)

    def test_wardrobe_window_keeps_guard_and_finds_rejected_item(self):
        bare=[['today','Ada','lower'],'bare']
        belt=[['today','ada.belt.garment'],'worn']
        off=[['today','ada.coat.garment'],'removed']
        extra=[[['today',f'guest{i}.cap.garment'],'worn'] for i in range(35)]
        past=[bare,belt,off]+extra
        record=dict(pages=[dict(number=2,wardrobe=past),
                           dict(number=4,wardrobe=[[['later','Ada','upper'],'bare']])])
        first=batch.ai_color.wardrobe_window(record,3,[dict(owner='Ada')])
        self.assertEqual(len(first),28)
        self.assertEqual(first[:3],[bare,belt,off])
        self.assertEqual(batch.ai_color.wardrobe_window(record,2,[]),[])
        retry=batch.ai_color.wardrobe_window(record,3,[],'transition for ada.belt.garment',2)
        self.assertEqual(retry,[bare,belt])
        self.assertEqual(len(past),38)

    def test_short_addresses_only_after_length_error(self):
        requests=[]
        def fake_analyze(*_,ask):
            for why in ('','Сократи адреса смены одежды в кадре.'):
                ask('codex','page',dict(cast=[],review=why,memory=dict(base_tones=[])),[])
            return dict(prompt='full')
        with patch.object(batch.ai_plan,'analyze',side_effect=fake_analyze):
            result=batch.ai_color.describe([],0,[],[],dict(pages=[]),'codex',
                ask=lambda name,task,data,imgs:requests.append(data['zone_guide']) or dict(frames=[]))
        self.assertNotIn('1–3',requests[0])
        self.assertIn('1–3',requests[1])
        self.assertEqual(result['zone_guide'],requests[1])

    def test_refusal_prevents_resume_under_different_provider(self):
        args=self.load()
        with patch.object(batch.ai,'ask',side_effect=batch.ai.AnalysisRefused('stop')):
            with self.assertRaises(batch.ai.AnalysisRefused):
                batch.plan_book(*args,provider='codex',notify=lambda msg:None)
        with self.assertRaises(ValueError):
            batch.plan_book(*args,provider='grok')
        self.assertEqual(self.requests,[])
        self.assertFalse(self.calls)

    def test_reject_foreign_source_or_extras(self):
        self.load()
        (self.root/'input/Shelf/Volume/2.png').write_bytes(b'changed')
        with self.assertRaises(FileExistsError):
            self.load()
        self.assertEqual((self.root/'input/Shelf/Volume/2.png').read_bytes(),b'changed')

    def test_unsafe_archives_are_never_extracted(self):
        link=ZipInfo('link.jpg')
        link.external_attr=(stat.S_IFLNK|0o777)<<16
        for other in ['../bad.jpg',r'..\bad.jpg','C:/bad.jpg','a.jpg:bad','A.PNG','NUL.jpg',
                      'inner/b.jpg','inner.zip',link]:
            with self.subTest(other=other):
                with ZipFile(self.archive,'w') as z:
                    z.writestr('a.jpg',b'abc')
                    z.writestr(other,b'abc')
                with self.assertRaises(ValueError):
                    self.load()
                self.assertFalse((self.archive.parent/'Volume').exists())


if __name__=='__main__':
    unittest.main()
