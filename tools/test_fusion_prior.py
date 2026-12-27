"""Contract tests on synthetic colour fields. No external weights or images required."""
import json
from pathlib import Path
import tempfile
import unittest
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import fusion_finish as finish
from mip import fusion_prior as choice


class Evidence(unittest.TestCase):
    def test_require_the_same_detail(self):
        self.assertEqual(choice.decide({'nipples':.71},{'nipples':.34}),'anatomy')
        self.assertIsNone(choice.decide({'nipples':.86},{'penis':.85}))
        self.assertIsNone(choice.decide({'nipples':.94},{}))
        self.assertIsNone(choice.decide({'shirt':.99},{'dress':.92}))

    def test_veto_colour_clothing_and_empty_scenes(self):
        for t in ('green_theme','shirt','colored_skin','no_humans','blue_skin'):
            with self.subTest(t):
                self.assertIsNone(choice.decide({'nipples':.96,t:.85},{'nipples':.94}))

    def test_surface_requires_evidence(self):
        weak={'thighs':.88}
        self.assertIsNone(choice.decide(weak,weak))
        self.assertEqual(choice.decide(dict(weak,nipples=.29),weak),'surface')

    def test_centres_and_borders(self):
        x=np.zeros((182,197),bool)
        x[:46,0:31]=True
        x[156:169,177:190]=True
        clusters=list(choice.groups(x))
        self.assertEqual([q['count'] for q,_ in clusters],[1426,169])
        for z,area in clusters:
            px,py=z['center']
            self.assertTrue(area[py,px])
            l,t,r,b=choice.window(x.shape,z['center'],.58)
            self.assertTrue(0<=l<=px<r<=197 and 0<=t<=py<b<=182)

    def test_reject_partial_connected_folds(self):
        g=np.full((150,210),170,'uint8')
        current=np.full((*g.shape,3),[90,144,210],'uint8')
        other=np.full_like(current,160)
        vote=np.zeros_like(g,'f')
        vote[:,:31]=1
        self.assertFalse(choice.whole_islands(current,other,vote,g,g<0,g*0).any())
        vote[:,:182]=1
        np.testing.assert_array_equal(choice.whole_islands(current,other,vote,g,g<0,g*0),vote)


class Arbitration(unittest.TestCase):
    def setUp(self):
        self.gray=np.full((240,300),156,'uint8')
        self.moss=np.full((*self.gray.shape,3),[213,164,151],'uint8')
        self.flux=self.moss.copy()
        self.flux[74:134,36:96]=[111,182,79]
        self.image=self.flux.copy()
        self.fg=np.ones_like(self.gray,'f')
        self.body=self.fg.copy()
        self.seg=np.zeros((2,*self.gray.shape),'uint8')
        self.lock=self.gray<0
        self.hair=self.gray*0
        self.fields=[self.fg,self.body,self.seg,self.lock,self.hair]
        self.calls=[]
        self.faces=[]
        self.panels=[]
        self.detail={'nipples':.91}
        self.cloth={'shirt':.91}

    def detect(self,g,rect):
        self.assertIs(g,self.gray)
        self.calls.append(rect)
        return self.cloth if rect in self.panels else self.detail

    def observe(self):
        return choice.discover(self.gray,self.moss,self.flux,*self.fields,self.detect)

    def run_case(self,records=None):
        out,mask,proof=choice.arbitration(self.gray,self.moss,self.flux,self.image,*self.fields,
                             self.observe() if records is None else records,self.detect,self.panels,self.faces)
        np.testing.assert_array_equal(choice.ml.luma(self.image),choice.ml.luma(out))
        np.testing.assert_array_equal(np.any(out!=self.image,axis=2),mask!=0)
        return out,mask,proof

    def test_moss_pigment_at_exact_current_light(self):
        original=self.image.copy()
        out,mask,proof=self.run_case()
        self.assertEqual(len(self.calls),2)
        self.assertGreater(proof['body_pixels'],3000)
        self.assertTrue(out[92,71,0]>out[92,71,1])
        self.assertFalse(mask[:74].any())
        np.testing.assert_array_equal(self.image,original)

    def test_already_safe_stays_byte_exact(self):
        self.image[:]=self.moss
        result,mask,proof=self.run_case()
        self.assertFalse(mask.any())
        np.testing.assert_array_equal(result,self.moss)
        self.assertEqual(proof['body_pixels'],0)

    def test_hypothesis_alone_does_not_transfer(self):
        self.detail={'shirt':.91}
        self.assertFalse(self.run_case()[1].any())
        self.detail={'nipples':.91}
        self.fg[:]=.3
        self.assertFalse(self.run_case()[1].any())

    def test_locked_hair_eyes_fabric_text_and_ink(self):
        for i,k in enumerate((3,4,5,6,7,8,9,10)):
            self.seg[i%2,76+i:77+i,51:65]=k
        self.lock[99:103,48:67]=True
        self.gray[103:107,48:67]=25
        self.hair[107:109,48:67]=1
        _,mask,_=self.run_case()
        self.assertGreater(mask.sum(),1900)
        self.assertFalse(mask[76:84,51:65].any())
        self.assertFalse(mask[99:109,48:67].any())

    def test_neutral_centre_and_isolated_neighbour(self):
        self.moss[91:104,49:60]=[135,127,137]
        self.image[91:104,146:160]=[99,141,111]
        out,mask,_=self.run_case()
        self.assertTrue(mask[97,52])
        self.assertFalse(mask[97,150])

    def test_no_screen_wide_overwrite(self):
        self.flux[:]=[99,142,88]
        self.image[:]=self.flux
        self.assertFalse(self.run_case()[1].any())

    def test_shared_colour_and_missing_conflicts(self):
        self.moss[:]=self.flux
        self.assertFalse(self.run_case()[1].any())
        self.assertEqual(self.calls,[])

    def test_stale_evidence_rejected(self):
        records=self.observe()
        for case in ([],records+records,[dict(records[0],count=193)],[dict(records[0],role=None)]):
            with self.assertRaises(ValueError):
                self.run_case(case)

    def test_disputed_face_is_reported_only(self):
        self.image[:]=self.moss
        self.faces=[dict(head=[45,99,67,118],score=s) for s in (.50,.94)]
        _,mask,proof=self.run_case()
        self.assertFalse(mask.any())
        self.assertEqual(len(proof['recheck_faces']),1)
        self.assertEqual(len(self.faces),2)

    def textile(self):
        self.panels=[[148,35,262,142]]
        self.gray[50:120,165:245]=np.linspace(123,239,80,dtype='uint8')[None,:]
        self.moss[50:120,165:245]=[219,214,222]
        self.seg[1,50:120,165:245]=10
        self.flux[50:120,165:245]=[139,197,98]
        self.image[50:120,165:245]=[154,182,121]

    def test_independent_textile_review(self):
        self.textile()
        out,mask,proof=self.run_case()
        self.assertGreater(proof['textile_pixels'],3000)
        self.assertEqual(mask[72,202],2)
        self.assertTrue(out[72,202,0]>out[72,202,1])

    def test_veto_legitimate_green_and_missing_context(self):
        self.textile()
        self.cloth['green_shirt']=.48
        self.assertEqual(self.run_case()[2]['textile_pixels'],0)
        self.cloth.pop('green_shirt')
        self.moss[50:120,165:245]=[100,176,77]
        self.assertEqual(self.run_case()[2]['textile_pixels'],0)
        self.textile()
        self.panels=[]
        self.assertEqual(self.run_case()[2]['textile_pixels'],0)

    def test_blue_clothing_is_not_transferred(self):
        self.textile()
        self.flux[74:134,36:96]=[98,110,202]
        self.flux[50:120,165:245]=[98,110,202]
        self.image[:]=self.flux
        _,mask,proof=self.run_case()
        self.assertEqual(proof['textile_pixels'],0)
        self.assertFalse(mask[:,148:].any())


class Edition(unittest.TestCase):
    def test_relative_urls_and_correct_before_after(self):
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)
            data=[dict(folder='1',name='1',colour=False,book='A #</script>'),
                  dict(folder='2',name='2',colour=False,book='B')]
            def asset(name):
                return dict(file=str(target/name))
            state={'1':(dict(kind='hybrid'),dict(status='adjusted',original=asset('A.png')),
                        dict(status='adjusted',best=asset('C 2.png'),original=asset('B.png')))}
            finish.index(target,data,state)
            page=(target/'Итог.html').read_text('utf8')
            self.assertNotIn('A #</script>',page)
            published=json.JSONDecoder().raw_decode(page.split('const data=')[1])[0]
            self.assertEqual(published[0]['url'],'C%202.png')
            self.assertEqual(published[0]['prior'],'B.png')
            self.assertNotIn('url',published[1])
            self.assertNotIn(str(target),page)
            self.assertEqual(finish.summary(state,2)['adjusted'],1)
            state['1'][-1]['best']=asset('../outside.png')
            with self.assertRaises(ValueError):
                finish.index(target,data,state)

    def test_preserve_colour_and_reserve_counts(self):
        state={str(i):(dict(kind=kind),{},dict(status='unchanged'))
               for i,kind in enumerate(('colour','fallback'))}
        report=finish.summary(state,5)
        self.assertEqual([report[k] for k in ('colour','fallback','pages','total','adjusted')],[1,1,2,5,0])


if __name__=='__main__':
    unittest.main()
