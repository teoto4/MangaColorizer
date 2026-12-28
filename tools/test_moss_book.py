"""Fast checks for local book planning, independent of the large weights."""
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from PIL import Image
from mip import cloth_book as bk
import moss_author_set as base
import moss_book_flow as app
import moss_book_finish as finish


class Planning(unittest.TestCase):
    def setUp(self):
        cache=tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.root=Path(cache.name).resolve()
        self.input=self.root/'input'
        self.home=self.input/'Новые страницы'
        self.home.mkdir(parents=True)
        s=np.full((497,356),249,'u1')
        s[6::8]=19
        t=np.repeat(s[:,:,None],3,axis=2)
        t[:115,:,0]=170
        for n in ('p_02','p_4','p_10'):
            Image.fromarray(s).save(self.home/(n+'.png'))
        Image.fromarray(t).save(self.home/'p_1.png')
        self.rows=bk.inventory(self.input,self.home.name)

    def test_scoped_natural_order(self):
        self.assertEqual(bk.books(self.input),[self.home.name])
        self.assertEqual([r['scan']['name'] for r in self.rows],['p_1','p_02','p_4','p_10'])
        self.assertEqual([r['mode'] for r in self.rows],['preserve','native','native','native'])
        self.assertEqual(bk.selection(self.rows,'2,3-4'),[1,2,3])
        self.assertEqual(bk.selection(self.rows,files=['P_10.PNG','p_02']),[1,3])
        self.assertEqual(bk.variants(self.rows,[0,3]),{3:1})

    def test_limits_and_invalid_request(self):
        for v in ['','-1','1,0','2 3','4-7','3-2','5','3,','1.2']:
            with self.assertRaises(ValueError):
                bk.selection(self.rows,v)
        with self.assertRaises(ValueError):
            bk.selection(self.rows,files=['нет'])
        with self.assertRaises(ValueError):
            bk.selection(self.rows,'*',['p_1'])
        for key in ('','.','..','../X','a:b','a\\b',' book','a.'):
            with self.assertRaises(ValueError):
                bk.child(self.input,key)
        Image.fromarray(np.full((1200,2499),241,'u1')).save(self.home/'zz.png')
        self.assertEqual(bk.inventory(self.input,self.home.name)[-1]['mode'],'oversize')

    def test_no_overwriting_colliding_names_or_alpha(self):
        Image.new('RGBA',(400,400),(0,0,0,180)).save(self.home/'u.png')
        with self.assertRaisesRegex(ValueError,'прозрачность'):
            bk.inventory(self.input,self.home.name)
        Image.new('RGB',(480,480)).save(self.home/'p_1.jpg')
        with self.assertRaisesRegex(ValueError,'Совпадают'):
            bk.inventory(self.input,self.home.name)

    def test_changed_input_or_profile_creates_distinct_keys(self):
        first=bk.route(self.rows,'X')
        self.assertNotEqual(first,bk.route(self.rows,'Y'))
        self.rows[0]['scan']['sha256']='0'*64
        self.assertNotEqual(first,bk.route(self.rows,'X'))

    def test_coverage_counts_after_padding(self):
        label=np.zeros((63,47),'u1')
        self.assertFalse(bk.usable(label,[]))
        label[:32]=1
        self.assertFalse(bk.usable(label,[dict(key=1,pixels=32*47)]))
        label[32:48,:9]=1
        target=dict(key=1,pixels=32*47+144)
        self.assertTrue(bk.usable(label,[target]))
        with self.assertRaises(ValueError):
            bk.usable(label,[target,target])
        with self.assertRaises(ValueError):
            bk.usable(label,[])
        with self.assertRaises(ValueError):
            bk.usable(label,[dict(key=1,pixels=1)])

    def test_only_own_stop_can_be_archived(self):
        f=app.Flow.__new__(app.Flow)
        f.job=self.root
        f.stop=f.job/'STOP'
        f.book='work'
        f.profile=f.adapter='mock'
        f.rows=self.rows
        f.events=self.root/'none'
        f.pause()
        with self.assertRaisesRegex(ValueError,'паузе'):
            f.initialize(False)
        f.initialize(True)
        self.assertFalse(f.stop.exists())
        self.assertEqual(len(list(self.root.glob('paused-*'))),1)
        f.stop.write_bytes(b'other')
        with self.assertRaisesRegex(ValueError,'внешний STOP'):
            f.initialize(True)
        self.assertEqual(f.stop.read_bytes(),b'other')

    def test_published_colour_is_exact_and_edit_is_retained(self):
        f=app.Flow.__new__(app.Flow)
        f.job=self.root/'Logs'
        f.job.mkdir()
        (self.root/'Result').mkdir()
        f.book=self.home.name
        f.adapter='X'
        f.rows=self.rows
        with patch.object(finish,'ROOT',self.root),patch.object(base,'ROOT',self.root):
            result=finish.export(f,[0],{},{},{},{})
            self.assertEqual(result,finish.export(f,[0],{},{},{},{}))
            saved=result/'Готовые/p_1.png'
            self.assertEqual(saved.read_bytes(),(self.home/'p_1.png').read_bytes())
            saved.write_bytes(b'user edit')
            with self.assertRaisesRegex(ValueError,'отредактирована'):
                finish.export(f,[0],{},{},{},{})
            self.assertEqual(saved.read_bytes(),b'user edit')

    def test_disagreeing_masks_do_not_override_each_other(self):
        old=np.full((100,100,3),23,'u1')
        first=old.copy()
        first[9:20,9:20,0]=24
        second=first.copy()
        second[9:20,9:20,0]=22
        with patch.object(finish.hb,'paint',return_value=(first,np.any(first!=old,2),{})):
            rgb,mask,stats=finish.combine(1,old,{'seen':True},{},{},{},second)
        self.assertEqual(stats['conflicts'],121)
        self.assertFalse(mask.any())
        np.testing.assert_array_equal(rgb,old)


if __name__=='__main__':
    unittest.main()
