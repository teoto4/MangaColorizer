"""Light-key observations cannot create an identity or disclose its training pages."""
from pathlib import Path
import copy
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from mip.runtime import fingerprint
from mip import cloth_clipped as pair,cloth_highkey as keys,cloth_colour as color
import moss_author_light as light


def observations_fixture():
    card=dict(train=list('ABCDEF'),head='palette',adapter='01',study='source')
    contract=dict(adapter='01',schema=keys.VERSION,train=card['train'],palette='palette')
    rows=[dict(page=i,sha256=k,sample=dict(role='black')) for i,k in enumerate(card['train'])]
    rows[0]['sample']=dict(role='light',tone=[45.,0.,4.],values=[30,37,45,51,60])
    d=np.full((4,6,6),.07,'f')
    outcome=keys.measure(rows,d)
    doc=dict(heads=rows,contract=contract,result=outcome)
    return dict(doc,signature=fingerprint(doc)),card


class Observations(unittest.TestCase):
    def test_only_a_summary_and_no_identity(self):
        doc,card=observations_fixture()
        profile=light.condense(doc,card)
        self.assertEqual(profile['source_count'],1)
        self.assertEqual(profile['min_witnesses'],5)
        self.assertNotIn('heads',profile)
        self.assertNotIn('examples',profile)
        light.verify(profile,card)

    def test_other_adapter_or_hidden_page(self):
        doc,card=observations_fixture()
        out=light.condense(doc,card)
        with self.assertRaises(ValueError):
            light.verify(out,dict(card,adapter='02'))
        for kind in ('hash','weak','identity','guess'):
            x=copy.deepcopy(doc)
            x.pop('signature')
            if kind=='hash':
                x['heads'][1]['sha256']='validation'
            if kind=='weak':
                x['result']['examples'][0]['donors']=[1,2,2,3]
            if kind=='identity':
                x['heads'][1]['sample']['role']='other'
            if kind=='guess':
                x['result']['tone']=[36,0,9]
            with self.assertRaises(ValueError):
                light.condense(dict(x,signature=fingerprint(x)),card)

    def test_no_swatches_from_one_panel(self):
        doc,_=observations_fixture()
        rows=doc['heads']
        d=np.full((4,6,6),.07,'f')
        for r in rows[1:]:
            r['page']=1
        self.assertIsNone(keys.measure(rows,d))

    def test_ambiguous_faces_are_not_donors(self):
        doc,_=observations_fixture()
        d=np.full((4,6,6),.06,'f')
        d[1,0,1:4]=.21
        self.assertIsNone(keys.measure(doc['heads'],d))

    def test_values_consistent_with_ink(self):
        grid=np.zeros((160,160,4),'f')
        grid[:,:,2]=1
        dark=np.zeros((160,160,3),'u1')
        self.assertEqual(keys.sample(dark,grid,[0,0,155,150])['role'],'black')
        dark[:]=np.arange(160,dtype='u1')[None,:,None]//3+90
        self.assertEqual(keys.sample(dark,grid,[0,0,155,150])['role'],'light')
        dark[:,:,1]=243
        self.assertEqual(keys.sample(dark,grid,[0,0,155,150])['role'],'other')
        self.assertIsNone(keys.sample(dark,grid*0,[0,0,155,150]))


class Cropped(unittest.TestCase):
    def setUp(self):
        self.face=[7,7,187,209]
        self.meta=dict(figures=[dict(score=.85,rect=[0,0,219,240])],heads=[])
        self.owner=np.ones((250,398),'u1')
        self.gray=np.full(self.owner.shape,224,'u1')
        self.colour=np.zeros((*self.gray.shape,4),'f')
        self.colour[...,2]=1

    def test_multiscale_only_and_no_duplicate(self):
        a,b=[(self.face,.8)],[([12,10,190,214],.85)]
        self.assertEqual(pair.uncovered(self.meta,self.gray,self.owner,self.colour),[1])
        self.assertEqual(len(pair.pair(self.meta,self.owner,[1],[a,b])),1)
        for q in ([a,[]],[a,a+a],[a,[([65,2,248,220],.89)]],[a,[(self.face,.2)]]):
            self.assertFalse(pair.pair(self.meta,self.owner,[1],q))
        self.meta['heads'].append(dict(figure=1,head=self.face))
        self.assertFalse(pair.pair(self.meta,self.owner,[1],[a,b]))
        self.assertFalse(pair.uncovered(self.meta,self.gray,self.owner,self.colour))

    def test_disagreeing_owner_or_scan_or_texture(self):
        self.assertFalse(pair.uncovered(self.meta,self.gray,self.owner*2,self.colour))
        self.assertFalse(pair.uncovered(self.meta,self.gray*0,self.owner,self.colour))
        self.assertFalse(pair.uncovered(self.meta,self.gray,self.owner,self.colour*0))

    def test_avoid_panel_boundaries(self):
        other=[211,15,381,215]
        self.assertTrue(pair.paired(self.gray,self.face,other))
        self.gray[:,196:201]=0
        self.assertFalse(pair.paired(self.gray,self.face,other))

    def test_both_neighbours_and_alternative_required(self):
        links={}
        rows=[]
        for i in range(4):
            for pid in (1,2):
                links[i,pid]=dict(track=pid)
                rows.append(dict(page=i,figure=pid,score=.9,head=[400,100,500,220]))
        dist=np.tile(np.float32([.112,.20]),(4,4))
        visible={i:True for i in range(len(rows))}
        def get(p=1):
            return pair.compare(p,self.face,dist,rows,links,visible)
        self.assertEqual(get()['track'],1)
        self.assertIsNone(get(0))
        for index in (0,1,2,3):
            visible[2*index]=False
            self.assertIsNone(get())
            visible[2*index]=True
        dist[1,0]=.23
        self.assertIsNone(get())
        dist[1,0]=.112
        links[2,1]['track']=3
        self.assertIsNone(get())
        links[2,1]['track']=1
        dist[:,3]=.14
        self.assertIsNone(get())

    def test_do_not_darken_a_false_detection(self):
        x=np.stack([self.gray]*3,axis=2)
        hints=self.colour
        mask=np.zeros(self.gray.shape,'u1')
        self.assertIsNone(pair.region(self.gray,x,self.face,1,self.owner,hints,mask))
        x[...,2]//=3
        self.assertIsNone(pair.region(self.gray,x,self.face,1,self.owner,hints,mask))

    def test_no_new_content_after_relief(self):
        self.gray[:,40:42]=0
        orig=np.repeat(self.gray[...,None],3,axis=2)
        mask=(self.gray>5)&(np.arange(self.gray.shape[1])[None,:]<180)
        adjusted=orig.copy()
        adjusted[mask]=32
        new=pair.relief(self.gray,orig,adjusted,mask)
        self.assertTrue(np.array_equal(new[~mask],orig[~mask]))
        self.assertTrue(np.array_equal(new[:,147:176],adjusted[:,147:176]))
        adjusted[20,40]=33
        with self.assertRaises(ValueError):
            pair.relief(self.gray,orig,adjusted,mask)

    def test_chroma_or_light_without_contrast_is_refused(self):
        im=np.dstack([self.gray]*3)
        lab=color.linear_lab(im)
        self.assertIsNone(pair.rebalance(lab,self.gray>0,dict(tone=[44,2,1],levels=[24,34,44,55,59])))
        self.assertIsNone(pair.highlights(lab,self.gray>0,[77]*9,dict(light=list(range(11,20)))))

    def test_cover_without_multiple_neighbours_or_proof_is_refused(self):
        row=dict(reason='applied',registration=.997,pixels=14000,witness=dict(adjacent=[1,4]),
            identity=dict(pages=list(range(8)),face_pages=[1,3,7],score=.04,alternative=.08))
        self.assertTrue(pair.cover_supported(row))
        self.assertFalse(pair.cover_supported(dict(row,witness=dict(adjacent=[1]))))
        self.assertFalse(pair.cover_supported(dict(row,identity=dict(row['identity'],alternative=.045))))


if __name__=='__main__':
    unittest.main()
