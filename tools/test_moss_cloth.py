"""Independent guard tests for learned garment hints. No model or private files required."""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip import cloth_cast as cast,cloth_memory as cm,cloth_colour as color,cloth_limbs as limb
from moss_context_set import views,colour_hints,weight_map,targets


def page(index,book='a',sha=None):
    return dict(book=book,sha256=sha or str(index),position=index)


def crowd(n):
    rows=[dict(page=i,figure=1,score=.78,frame='x') for i in range(n)]
    dists=np.full((4,n,n),.047,dtype=np.float32)
    for arr in dists:
        np.fill_diagonal(arr,.0)
    return rows,dists


class Identity(unittest.TestCase):
    def test_vote_independent_of_physical_gap(self):
        rows,d=crowd(5)
        rows[-1]['page']=31
        rows[-1]['score']=.47
        d[:,4,:4]=d[:,:4,4]=.086
        found=cast.anchors(rows,d)
        self.assertEqual(len(found[(31,1)]['votes']),4)
        self.assertEqual(found[(31,1)]['track'],found[(2,1)]['track'])
        # Two weak incidental matches alone never change an outfit.
        d[:,4,2:4]=d[:,2:4,4]=.105
        self.assertNotIn((31,1),cast.anchors(rows,d))

    def test_no_chain_or_incidental_face(self):
        rows,d=crowd(6)
        d[:,4:,:4]=d[:,:4,4:]=.156
        d[:,3,4]=d[:,4,3]=.061
        rows[1]['figure']=0
        matches=cast.anchors(rows,d)
        self.assertNotIn((1,0),matches)
        self.assertNotIn((4,1),matches)
        self.assertNotIn((5,1),matches)

    def test_rival_families_and_shared_frame(self):
        rows,d=crowd(9)
        d[:,:4,4:]=d[:,4:,:4]=.159
        d[:,8,:8]=d[:,:8,8]=.083
        self.assertNotIn((8,1),cast.anchors(rows,d))
        rows,d=crowd(5)
        rows[4].update(page=3,figure=2)
        found=cast.anchors(rows,d)
        self.assertFalse((3,1) in found and (3,2) in found)
        d[1,2,0]=np.inf
        self.assertRaises(ValueError,cast.anchors,rows,d)

    def test_visible_receiving_region_required(self):
        rows=[{1:dict(mode='cloth',vector=np.float32([1,0]),tone=value)} for value in (184,210,197,47)]
        rows+=[{1:dict(mode='skin')},{1:dict(mode='unknown')}]
        records=dict(enumerate(rows))
        links={(i,1):dict(track=3) for i in records}
        out=cast.continuity(list(records),records,links)
        self.assertEqual(out[0][1]['garment_proposal'],197)
        for i in (3,4,5):
            self.assertNotIn('garment_proposal',out[i][1])
        for i in (1,2):
            links[i,1]['track']=7
        out=cast.continuity(list(records),records,links)
        self.assertNotIn('garment_proposal',out[0][1])


class SourceEvidence(unittest.TestCase):
    def test_volume_isolation_and_veto(self):
        tokens=np.eye(9,dtype='f').reshape(3,3,9)
        cloth=np.zeros((3,3,4),'f')
        cloth[...,3]=1
        skin=cloth[...,::-1].copy()
        skin[...,0]=0
        skin[...,1]=1
        other=[(page(1,'b'),(tokens,skin)),(page(1,sha='2'),(tokens,skin)),
               (page(9),(tokens,skin)),(page(3),(tokens,skin)),(page(3),(tokens,skin))]
        mixed,log=cm.memory(page(2),(tokens,cloth),other)
        self.assertEqual(len(log['neighbours']),1)
        self.assertTrue(np.array_equal(mixed,cloth))
        bad=cloth.copy()
        bad[1,2,1]=np.inf
        self.assertRaises(ValueError,cm.match,(tokens,cloth),(tokens,bad))

    def test_real_seam_and_ambiguous_gap(self):
        g=np.full((128,128),175,'uint8')
        g[40:76,50:82]=204
        g[0:3]=g[-3:]=0
        g[:,0:3]=g[:,-3:]=0
        for x in (24,72,98):
            g[:,x:x+2]=0
        a=np.zeros((*g.shape,4),'f')
        a[:,:73,1]=.9
        a[:,73:,3]=.83
        a[49:56,56:61,3]=1.01
        mixed,ids,_,valid=color.components(g,a)
        self.assertEqual(np.argmax(mixed[51,58]),1)
        self.assertEqual(np.argmax(mixed[60,86]),3)
        self.assertNotEqual(ids[60,86],ids[51,58])
        self.assertFalse(valid[60,72])

    def test_cuff_only_shields_distal_area(self):
        g=np.zeros((162,98),np.int32)
        g[12:72,14:42]=1
        g[77:140,14:42]=2
        owner=np.ones_like(g)
        owner[:,34:]=2
        stats=np.int32([[0]*5,[14,12,28,60,1680],[14,77,28,63,1764]])
        after=limb.protect(g,stats,owner,[dict(person=1,path=[[26,11],[26,74],[26,145]])])
        self.assertTrue(after[90,22])
        self.assertFalse(after[41,22])
        self.assertFalse(after[90,37])
        self.assertFalse(after[159,22])

    def test_locked_pixels_and_dimensions(self):
        g=np.arange(128,dtype=np.uint8)[None].repeat(110,0)
        tone=np.tile(np.float32([-9,-19]),(*g.shape,1))
        alpha=np.zeros_like(g,'f')
        alpha[:,90:]=.43
        result=color.condition(g,tone,alpha)
        self.assertEqual(result.shape,(*g.shape,3))
        self.assertTrue(np.all(result[:,:90]==g[:,:90,None]))
        self.assertTrue(np.all(result[:,95:,2]>result[:,95:,0]))
        alpha[4,5]=2.
        self.assertRaises(ValueError,color.condition,g,tone,alpha)

    def test_cannot_invent_shirt_from_an_identity(self):
        g=np.full((160,160),174,np.uint8)
        g[:,40:45]=g[:,80:85]=g[:,120:125]=0
        owner=np.ones((40,40),np.uint16)
        scores=np.zeros((12,12,4),np.float32)
        scores[...,1]=1.
        p={k:[dict(ab=[-7,-11] if k=='light' else [7,9],n=99)] for k in ('dark','light','hair','skin')}
        _,_,kind=color.fields(g,scores,owner,{1:dict(mode='cloth',garment_proposal=155)},p)
        self.assertFalse(np.any(kind==3))
        scores[...,3]=2.
        _,_,kind=color.fields(g,scores,owner,{1:dict(mode='skin')},p)
        self.assertFalse(np.any(kind==3))
        _,_,kind=color.fields(g,scores,owner,{1:dict(mode='cloth',garment_proposal=155)},p)
        self.assertTrue(np.any(kind==3))
        self.assertTrue(np.all(kind[:,40:45]==0))


class ContextViews(unittest.TestCase):
    def test_native_sampling_and_repeatable_hints(self):
        label=np.zeros((1100,1088),'uint8')
        label[:330,:370]=3
        label[400:,400:]=1
        areas=views(label)
        self.assertEqual(len(areas),5)
        for x,y,w,h in areas:
            self.assertTrue(x+w<=label.shape[1] and y+h<=label.shape[0])
            self.assertEqual((w%16,h%16),(0,0))
        g=np.full((320,416),203,'uint8')
        rgb=np.tile(np.uint8([142,171,210]),(*g.shape,1))
        labels=label[:320,:416]
        hint=colour_hints(g,rgb,labels,70)
        self.assertTrue(np.array_equal(hint,colour_hints(g,rgb,labels,70)))
        self.assertTrue(np.any(hint[:,:,2]>hint[:,:,0]))
        self.assertTrue(np.all(hint[:,377:]==203))
        self.assertEqual(weight_map(rgb,labels).shape,(20,26))
        self.assertEqual(targets(rgb).shape,(3,20,26))


if __name__=='__main__':
    unittest.main()
