"""Rectangle Fix regression tests. Synthetic images only. No cloud, SAM weights or GPU."""
import json
from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parent))
import book_pairs as bp
import ai_memory
import ai_patch
import fix_studio
import manga_ai as ai
from mip import fix_patch as fp


def reply(**changes):
    answer=dict(status='ok',reason='Visible',owner='Mira',part='ribbon',kind='clothing',
                palette_basis='visible',color='#31508F',point_2d=[500,500],
                bbox_2d=[50,90,940,920],evidence='Under collar.',moss_prompt='Keep a deep blue ribbon.')
    answer.update(changes)
    return answer


class CropTests(unittest.TestCase):
    def test_corner_expands_read_only(self):
        for rect in ((0,0,45,65),(714,772,750,800),(120,80,440,428)):
            read,inner=fp.bounds((800,750,3),rect,160)
            self.assertGreaterEqual(min(read[2]-read[0],read[3]-read[1]),320)
            page=np.zeros((800,750,3),np.uint8)
            guard=np.zeros(page.shape[:2],bool)
            patch=np.full_like(fp.rectangle(page,rect),197)
            result=fp.paste(page,rect,patch,guard)
            np.testing.assert_array_equal(fp.rectangle(fp.rectangle(result,read),inner),patch)
            self.assertEqual(int(result.sum()),int(patch.sum()))
            self.assertFalse(page.any())
            guard[rect[1],rect[0]]=True
            self.assertRaises(ValueError,fp.paste,page,rect,patch,guard)

    def test_invalid_coordinates_and_scale(self):
        for r in ((0,0,320,341),(-1,0,320,340),(0,0,0,320),(False,0,320,320),(0,0,3.8,320)):
            self.assertRaises(ValueError,fp.bounds,(340,320),r,160)
        self.assertRaises(ValueError,fp.bounds,(340,320),[0,0,120,110])
        self.assertRaises(ValueError,fp.bounds,(340,320),[0,0,320,330],-5)
        self.assertRaises(ValueError,fp.anchors,reply(point_2d=[5,5]),(90,160))
        self.assertEqual(fp.anchors(reply(),(90,160))[0],(80,45))
        self.assertRaises(ValueError,fp.pick,[],(2,2))
        self.assertRaises(ValueError,fp.pick,[(np.ones((4,4),bool),.7,'seed',.1)],(2,2))

    def test_direct_and_object_limits(self):
        old=np.full((120,112,3),50,np.uint8)
        proposal=np.full_like(old,224)
        guard=np.zeros(old.shape[:2],bool)
        guard[57:65,:]=True
        mask=np.zeros_like(guard)
        mask[:80,:80]=True
        raw=fp.composite(old,proposal,guard)
        soft=fp.composite(old,proposal,guard,mask)
        self.assertTrue((raw[~guard]==224).all())
        self.assertTrue((soft[~mask|guard]==50).all())
        self.assertTrue((soft[0]==50).all())
        self.assertTrue((soft[21,21]==224).all())
        self.assertRaises(ValueError,fp.composite,old,proposal,guard,~np.ones_like(mask))
        self.assertRaises(ValueError,fp.composite,old,proposal,guard,mask.astype('uint8'))

    def test_transfer_never_trusts_foreign_image(self):
        a=np.random.default_rng(16).integers(0,255,(320,352),np.uint8)
        page=np.repeat(a[...,None],3,axis=2)
        guard=np.zeros_like(a,bool)
        for v in bp.VIEWS:
            start=page.copy()
            self.assertRaises(ValueError,fp.prepare,v,a,page,255-page,guard)
            self.assertRaises(ValueError,fp.prepare,v,a,page,page[1:],guard)
            prepared,info=fp.prepare(v,a,page,page,guard)
            self.assertEqual(prepared.shape,page.shape)
            self.assertTrue(np.array_equal(page,start))
            self.assertFalse(info['aligned'])

    def test_chroma_of_a_black_scan_and_light_edges(self):
        gray=np.zeros((100,100),np.uint8)
        col=np.full((100,100,3),[119,40,67],np.uint8)
        col[:10]=[3,3,3]
        guard=gray>0
        guard[:,56:59]=True
        mask=~(gray>0)
        ref=fp.reference(gray,col,~guard,'214788')
        self.assertTrue((ref[guard]==col[guard]).all())
        for donor in (None,ref):
            out,area,stats=fp.finish('Original',col,gray,guard,mask,'214788',donor)
            self.assertGreater(int(out[42,20,2]),int(out[42,20,0]))
            self.assertFalse(area[guard].any())
            self.assertTrue((out[:10]==3).all())
            self.assertTrue((out[guard]==col[guard]).all())
            self.assertTrue((out[:1]==col[:1]).all())
            self.assertEqual(stats['pixels'],int((out!=col).any(2).sum()))
        col[:]=18
        col[20:81,20:81]=200
        col[39:70,81:]=[224,161,137]
        mask[:]=False
        mask[21:80,21:80]=True
        out,area,_=fp.finish('Remake',col,gray,guard,mask,'138080')
        self.assertTrue(area[20,30])
        self.assertFalse(area[:,81:].any())
        self.assertTrue((out[:,81:]==col[:,81:]).all())

    def test_lock_requires_matching_owner_and_material(self):
        a=reply(palette_basis='confirmed')
        pins=[dict(owner='MIRA',part='ribbon',kind='clothing',color='834552',view='Remake',strength=1.)]
        self.assertEqual(fp.resolve_color('same',a,[],'Original',pins),('834552','pinned'))
        self.assertEqual(fp.resolve_color('use #124ADD',a,[],'Original',pins),('124add','user'))
        self.assertEqual(fp.resolve_color('same',a,pins,'Remake'),('834552','confirmed'))
        self.assertRaises(ValueError,fp.resolve_color,'same',a,pins,'Original')
        self.assertRaises(ValueError,fp.resolve_color,'same',dict(a,part='jacket'),[],'Original',pins)
        self.assertRaises(ValueError,fp.resolve_color,'same',dict(a,owner='Other'),[],'Original',pins)
        self.assertRaises(ValueError,fp.resolve_color,'same',a,[],'Original',pins+[dict(pins[0],color='000000')])
        self.assertRaises(ValueError,fp.resolve_color,'#FFFFFF #123456',a,[],'Original',pins)


class EditTests(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root=Path(temp.name).resolve()
        self.enterContext(patch.object(bp,'ROOT',root))
        self.enterContext(patch.object(bp,'detector',return_value=None))
        self.enterContext(patch.object(bp.layout,'layout',return_value=[[(0,0,400,420)],[(10,10,40,26)]]))
        src=root/'input'/'Sample'
        src.mkdir(parents=True)
        gray=np.random.default_rng(141).integers(65,218,(420,400),np.uint8)
        for name in ('01','02'):
            Image.fromarray(gray).save(src/(name+'.png'))
        rgb=np.stack([gray+25,gray,gray-20],axis=2)
        pic=root/'Logs'/'rgb.png'
        pic.parent.mkdir()
        Image.fromarray(rgb).save(pic)
        for s in bp.inventory(root/'input','Sample'):
            bp.publish(s['scan'],dict(file='Logs/rgb.png',sha256=bp.digest(pic)))
        self.studio=fix_studio.Studio(bp.folder('Sample'))
        self.item=self.studio.pages[0]
        self.req=dict(index=0,view='Remake',before=self.item['Remake'],provider='codex',
                      text='The ribbon',rectangle=[50,70,200,215],patch_mode='tone')
        self.src=src/'01.png'
        self.ask=self.enterContext(patch.object(ai,'ask',return_value=reply()))
        def segment(rgb,plan):
            a=np.zeros(rgb.shape[:2],bool)
            a[7:-7,7:-7]=True
            return a,dict(point=[75,73],score=.94,agreement=.94)
        self.enterContext(patch.object(fp,'silhouette',side_effect=segment))

    def test_request_validation_and_stale_scan(self):
        for change in (dict(rectangle=[0,0,2,2]),dict(exclude=[55,74]),dict(patch_mode='x'),
                       dict(strength=True),dict(point=[1,30]),dict(rectangle=None),dict(before='stale')):
            self.assertRaises(ValueError,self.studio.preview,dict(self.req,**change))
        self.src.write_bytes(b'changed')
        self.assertRaises(ValueError,self.studio.preview,self.req)
        self.ask.assert_not_called()

    def test_preview_commit_undo_no_implicit_render(self):
        s=self.studio
        ai.validate(reply(),ai.SCHEMAS['patch'])
        with patch.object(ai_patch,'generate',side_effect=AssertionError('unexpected render')):
            first=s.handle('preview',self.req)[0]
            args=self.ask.call_args.args
            self.assertEqual(args[1],'patch')
            self.assertEqual([im.size for im in args[3]][:3],[(150,145),(400,420),(360,375)])
            self.assertEqual(len(args[3]),4)
            self.assertIn('memory',args[2])
            self.assertFalse(ai_memory.swatches(s.handle('memory',None)[0]))
            self.assertRaises(ValueError,s.commit,dict(self.req,token=first['token'],pin_color='yes'))
            rec=s.commit(dict(self.req,token=first['token'],pin_color=True))
            self.assertEqual(ai_memory.swatches(s.handle('memory',None)[0])[0]['color'],'31508f')
            self.ask.return_value=reply(color='#aa3545',palette_basis='visible')
            other=dict(self.req,index=1,before=s.pages[1]['Original'],view='Original')
            second=s.preview(other)
            self.assertEqual((second['color'],second['palette_basis']),('31508f','pinned'))
            self.assertEqual(s.undo(dict(self.req,before=rec['key']))['key'],self.req['before'])
            self.assertFalse(ai_memory.swatches(s.handle('memory',None)[0]))
            self.assertRaises(ValueError,s.commit,dict(other,token=second['token']))
            third=s.preview(other)
            self.assertEqual(third['color'],'aa3545')
            s.commit(dict(other,token=third['token']))
            self.assertFalse(ai_memory.swatches(s.handle('memory',None)[0]))

    def test_reuse_one_render_and_no_change_outside(self):
        def generate(scan,hint,prompt,job):
            return np.repeat(scan[...,None],3,axis=2),dict(tag='fixture')
        s=self.studio
        with patch.object(ai_patch,'generate',side_effect=generate) as called:
            s.preview(self.req)
            d=s.preview(dict(self.req,patch_mode='moss'))
            e=s.preview(dict(self.req,patch_mode='moss',strength=.5))
            self.assertNotEqual(d['after'],e['after'])
            called.assert_called_once()
            self.ask.assert_called_once()
            png,mask=s.pending[d['token']][2:4]
            old=bp.pixels(s.current(self.item,'Remake')[1],'RGB')
            change=(bp.pixels(png,'RGB')!=old).any(2)
            self.assertTrue(change.any())
            self.assertEqual(change.sum(),fp.rectangle(change,self.req['rectangle']).sum())
            self.assertFalse((change&(bp.pixels(mask,'L')==0)).any())
            self.assertEqual(s.pending[d['token']][-1]['outside'],0)
