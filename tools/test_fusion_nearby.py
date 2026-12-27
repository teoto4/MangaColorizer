"""Synthetic tests of local material recovery and preservation of the accepted print."""
from pathlib import Path
import tempfile
import json
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import fusion_release as release
from mip import fusion_nearby as near


class LocalReference(unittest.TestCase):
    def setUp(self):
        shape=(244,318)
        self.gray=np.full(shape,175,'uint8')
        self.image=np.full((*shape,3),[206,147,132],np.uint8)
        self.image[89:148,105:185]=[145,119,190]
        self.moss=self.image.copy()
        self.fg=np.ones(shape,'f')
        self.lock=np.zeros(shape,bool)
        self.seg=np.zeros((2,*shape),'uint8')
        self.hair=np.zeros_like(self.gray)
        self.tags={'nipples':.82}
        self.calls=[]

    def detect(self,gray,box):
        self.assertIs(gray,self.gray)
        self.calls.append(box)
        return self.tags.copy()

    def evaluate(self):
        old=self.image.copy()
        after,kinds,notes=near.restore(self.gray,self.image,self.moss,self.fg,
                                      self.lock,self.seg,self.hair,self.detect)
        np.testing.assert_array_equal(self.image,old)
        np.testing.assert_array_equal(near.ml.luma(after),near.ml.luma(old))
        np.testing.assert_array_equal((old!=after).any(2),kinds!=0)
        return after,kinds,notes

    def test_two_incorrect_donors_and_local_skin(self):
        out,kinds,notes=self.evaluate()
        self.assertEqual(len(self.calls),2)
        self.assertEqual(notes[0]['role'],'surrounding')
        self.assertEqual(notes[0]['arcs'],12)
        self.assertGreater((kinds==1).sum(),4200)
        self.assertGreater(out[113,135,0],out[113,135,2])
        self.assertFalse(kinds[:86].any())

    def test_no_enclosing_skin(self):
        self.moss[0:124,:]=80
        self.assertFalse(self.evaluate()[1].any())

    def test_no_anatomy_or_veto_tag(self):
        for tags in ({},{'nipples':.29},{'nipples':.86,'green_hair':.67},{'nipples':.9,'shirt':.89}):
            self.tags=tags
            self.assertFalse(self.evaluate()[1].any())

    def test_preserve_deliberate_light(self):
        self.image[:]=[134,125,195]
        self.moss[:]=self.image
        self.assertFalse(self.evaluate()[1].any())

    def test_protect_hair_text_ink_and_clothing(self):
        self.hair[95:102,122:130]=1
        self.gray[109,125:132]=30
        self.lock[130,138:142]=True
        self.seg[1,123:131,110:126]=10
        out,mask,proof=self.evaluate()
        self.assertGreater(mask.sum(),3000)
        self.assertFalse(mask[(self.hair>0)|self.lock|(self.gray<50)|(self.seg[1]==10)].any())

    def test_fluid_only_on_neutral_surface(self):
        self.image[89:148,105:185]=[180,225,172]
        self.moss[89:148,105:185]=[225,227,226]
        self.tags['saliva']=.69
        out,kinds,notes=self.evaluate()
        self.assertGreater((kinds==2).sum(),3800)
        self.assertLess(np.ptp(out[113,135]),7)
        self.tags['water']=.38
        self.assertFalse(self.evaluate()[1].any())
        self.tags.pop('water')
        self.tags['pee']=.78
        self.assertFalse(self.evaluate()[1].any())
        self.tags.pop('pee')
        self.moss=self.image.copy()
        self.assertFalse(self.evaluate()[1].any())

    def test_dark_gap_and_weak_support(self):
        self.image[89:148,105:185]=[60,70,100]
        self.moss=self.image.copy()
        self.assertFalse(self.evaluate()[1].any())
        self.image[:]=[225,180,159]
        self.image[93:126,112:185]=[121,98,173]
        self.fg[:]=.23
        self.assertFalse(self.evaluate()[1].any())


class FlatSurface(unittest.TestCase):
    def setUp(self):
        self.gray=np.full((204,291),215,'uint8')
        self.image=np.full((*self.gray.shape,3),[229,177,154],'uint8')
        self.other=self.image.copy()
        self.image[49:122,67:161]=252
        self.gray[49:122,67:161]=254
        self.body=np.ones_like(self.gray,'f')
        self.lock=np.zeros_like(self.gray,bool)

    def evaluate(self):
        return near.broad(self.gray,self.image,self.other,self.body,self.lock)

    def test_preserve_void_shape_and_no_foreign_details(self):
        self.other[79:85,79:90]=0
        self.lock[112,120:136]=True
        self.body[72:76,135:151]=.2
        after,notes=self.evaluate()
        self.assertEqual(len(notes),1)
        np.testing.assert_array_equal(after[82,80],after[82,113])
        np.testing.assert_array_equal(after[self.lock],self.image[self.lock])
        np.testing.assert_array_equal(after[self.body<.4],self.image[self.body<.4])
        self.assertGreater(after[82,80,0],after[82,80,2])
        self.assertTrue(np.all(after[82,80]>135))

    def test_wrong_size_or_weak_agreement(self):
        self.other[:]=90
        self.assertFalse(self.evaluate()[1])
        self.other=self.other[:99]
        self.assertFalse(self.evaluate()[1])

    def test_nearby_pigment_required(self):
        self.image[:]=252
        self.assertFalse(self.evaluate()[1])


class FinalReview(unittest.TestCase):
    def test_escape_labels_and_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)
            data=[dict(folder='1',name='a</script>',colour=False,book='M #1')]
            def asset(name):
                return dict(file=str(target/name),sha256=name)
            state={'1':dict(kind='hybrid',origin='native',review=[],status='adjusted',
                            original=asset('A #1.png'),best=asset('B ?2.png'))}
            release.index(target,data,state)
            page=(target/'Библиотека.html').read_text('utf8')
            self.assertNotIn('a</script>',page)
            published=json.JSONDecoder().raw_decode(page.split('const data=')[1])[0]
            self.assertEqual(published[0]['url'],'B%20%3F2.png')
            self.assertEqual(published[0]['prior'],'A%20%231.png')
            self.assertEqual(release.summary(state,2)['different'],1)
            state['1']['best']=asset('../outside.png')
            with self.assertRaises(ValueError):
                release.index(target,data,state)

    def test_fail_if_ink_or_exposure_changes(self):
        gray=np.full((162,240),212,'uint8')
        image=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
        changed=image.copy()
        changed[20:40,140:162]=213
        with self.assertRaises(ValueError):
            release.verify(gray,image,changed,gray==212,[],True)
        with self.assertRaises(ValueError):
            release.verify(gray,image,changed,gray==0,[])


if __name__=='__main__':
    unittest.main()
