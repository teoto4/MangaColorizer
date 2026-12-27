"""Synthetic consistency checks for the final offline reader."""
from pathlib import Path
import tempfile
import unittest
import sys
import json

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import fusion_shelf as shelf
from mip import fusion_pair as twin
from mip import moss_light as ml


def candidates():
    rows=[]
    for i in range(4):
        rows.append(dict(zone=i+1,figure=i//2+1,area=2000,purity=.99,support=.97,head=0,hair=.0,crown=.01,
                         skin=.02,warm=[0,0],mono=145,cloth=.99 if i<2 else 0.,moss=[98,99,116]))
    report=dict(palettes={'1':dict(fabric=dict(local=True))},links={'1':[dict(page=3,figure=2,distance=.03)]})
    return rows,report


class Wardrobe(unittest.TestCase):
    def test_require_ink_and_multiple_pieces(self):
        rows,data=candidates()
        self.assertEqual(len(list(twin.views(data,3,rows))),1)
        rows[3]['mono']=203
        self.assertFalse(list(twin.views(data,3,rows)))

    def test_never_follow_unrelated_page_or_weak_face(self):
        rows,data=candidates()
        self.assertFalse(list(twin.views(data,2,rows)))
        data['links']['1'][0]['distance']=.16
        self.assertFalse(list(twin.views(data,3,rows)))

    def test_skin_hair_and_other_outfit_veto(self):
        rows,data=candidates()
        for key in ('hair','skin','crown'):
            altered=rows[:-1]+[dict(rows[3],**{key:.4})]
            self.assertFalse(list(twin.views(data,3,altered)))
        data['palettes']['2']=dict(fabric=dict(pages=[4]))
        self.assertFalse(list(twin.views(data,3,rows)))

    def test_original_shading_and_guards(self):
        rows,report=candidates()
        pairs=list(twin.views(report,3,rows))
        gray=np.full((50,160),145,np.uint8)
        ids=np.broadcast_to(np.arange(160)//40+1,gray.shape)
        fg=np.ones_like(gray,'f')
        seg=np.zeros((2,50,160),np.uint8)
        mask=np.uint8(ids<3)*2
        base=np.full((*gray.shape,3),[98,99,116],np.uint8)
        current=base.copy()
        current[:,:80]=[91,97,135]
        gray[:,100]=12
        seg[1,:,121:123]=1
        fg[:,111:114]=0.
        lock=np.zeros_like(gray,bool)
        lock[5:20,134:142]=True
        image,actions=twin.reconcile(gray,base,current,fg,lock,seg,ids,mask,pairs)
        self.assertEqual(len(actions),1)
        changed=(image!=current).any(2)
        self.assertGreater(changed.sum(),2500)
        self.assertFalse(changed[(mask>0)|(fg==0)|(gray==12)|lock|(seg[1]==1)].any())
        np.testing.assert_array_equal(ml.luma(image),ml.luma(current))
        self.assertGreater(image[28,131,2],current[28,131,2])
        kept,why=twin.reconcile(gray,base,current,fg,lock,seg,ids,mask,pairs+pairs)
        self.assertEqual(why,[])
        np.testing.assert_array_equal(kept,current)


class OfflineList(unittest.TestCase):
    def test_data_are_escaped_and_relative(self):
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)
            spec=dict(folder='1',book='a & b',name='</script><img src=x>',colour=False)
            path={'file':str(target/'a & b'/'page#1.png')}
            ready={'1':(dict(review=['x']),dict(best=path,original=path,status='unchanged'))}
            shelf.reader(target,[spec],ready)
            text=(target/'Читать.html').read_text('utf8')
            self.assertNotIn(spec['name'],text)
            self.assertNotIn(str(target),text)
            data=json.JSONDecoder().raw_decode(text.split('const data=')[1])[0]
            self.assertEqual(data[0]['name'],spec['name'])
            self.assertEqual(data[0]['url'],'a%20%26%20b/page%231.png')
            self.assertTrue(data[0]['review'])


if __name__=='__main__':
    unittest.main()
