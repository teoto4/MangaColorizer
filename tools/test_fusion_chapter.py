"""Deterministic CPU fixtures. Do not start the renderer or read a user's pages."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import fusion_library as library
import fusion_chapter as chapter
import fusion_donors as donors
import fusion_archive as archive
import fusion_queue
from mip import fusion_materials as mat, fusion_hair as hair
from mip import fusion_people as cast, fusion_montage as montage


def warm(**overrides):
    record=dict(figure=1,zone=1,area=5500,head=.69,mono=190,moss=[242,190,154],flux=[235,174,144],
                warm=[.95,.96],purity=.95,support=.91,cool=0.,rect=[20,0,90,90])
    record.update(overrides)
    return record


def blue(**overrides):
    record=warm(zone=2,head=.02,mono=142,moss=[85,128,169],flux=[101,151,204],
                warm=[.01,.01],cool=.96,rect=[48,91,110,180])
    record.update(overrides)
    return record


def face(page=0,figure=1,frame='a',head=(7,5,21,24)):
    return dict(page=page,figure=figure,frame=frame,head=head,score=.91)


class MaterialTests(unittest.TestCase):
    def test_pigment_independent_of_light(self):
        a=np.float32([139,160,197])
        np.testing.assert_allclose(mat.pigment(a),mat.pigment(a-52),atol=.0001)

    def test_face_only_votes_for_own_body(self):
        rows=[warm(),blue(figure=2)]
        self.assertIsNotNone(mat.anchor(rows,1))
        self.assertIsNone(mat.anchor(rows,2))

    def test_hair_vetoes_warm_skin(self):
        for row in [warm(hair=.19),warm(crown=.70)]:
            self.assertEqual(mat.classify(row),'protected-head')
            self.assertIsNone(mat.anchor([row],1))

    def test_arm_cool_shadow(self):
        conflicting=warm(head=0,zone=3,flux=[113,155,200],warm=[.96,0],cool=.99)
        self.assertEqual(mat.classify(conflicting),'conflict')
        result=mat.resolve([warm(),conflicting],{})
        self.assertIn((3,'skin'),[(r['zone'],r['role']) for r in result])
        self.assertEqual(mat.resolve([conflicting],{}),[])

    def test_missing_skin_requires_same_owner_neighbours(self):
        pale=warm(head=0,zone=4,warm=[0,.97],moss=[143,138,130],rect=[48,105,110,157])
        self.assertEqual(mat.classify(pale),'possible-skin')
        rows=[warm(),warm(head=.01,zone=5),pale]
        for neighbour,expected in [(blue(figure=2),False),(blue(),True),(blue(purity=.25),False)]:
            decision=mat.resolve(rows+[neighbour],{})
            self.assertEqual(any(z['role']=='skin-recovery' for z in decision),expected)

    def test_uncertain_owners_rejected(self):
        for row in [blue(purity=.52),warm(support=.5)]:
            self.assertEqual(mat.classify(row),'uncertain')
        with self.assertRaises(ValueError):
            mat.owners(np.full((1,5,5),np.nan),(10,10))

    def test_one_vote_per_page(self):
        book=[[],[blue(),blue(figure=2)],[blue()]]
        links=[dict(page=1,figure=k,distance=.03) for k in (1,2)]
        self.assertNotIn('fabric',mat.references(book,0,1,{1:links}))
        links.append(dict(page=2,figure=1,distance=.04))
        self.assertEqual(mat.references(book,0,1,{1:links})['fabric']['pages'],[1,2])

    def test_incompatible_outfit(self):
        book=[[blue()],[blue(flux=[183,84,38],moss=[195,87,42],cool=0.)]]
        refs=mat.references(book,0,1,{1:[dict(page=1,figure=1,distance=.015)]})
        self.assertNotIn('fabric',refs)

    def test_colourless_fold_needs_more_than_one_piece(self):
        fold=blue(cloth=.75,skin=.02,moss=[152,153,164])
        self.assertEqual(mat.classify(fold),'textile')
        self.assertNotIn('fabric',mat.references([[fold]],0,1,{}))
        self.assertTrue(mat.references([[fold,dict(fold,zone=3)]],0,1,{})['fabric']['local'])

    def test_ink_separates_cells(self):
        gray=np.full((80,80),190,np.uint8)
        gray[:,40]=23
        labels,_=mat.zones(gray,np.zeros_like(gray,bool),np.ones_like(gray,'f'))
        self.assertNotEqual(labels[20,10],labels[20,70])

    def test_locked_text_background_and_black_ink(self):
        gray=np.full((104,130),166,np.uint8)
        gray[28:30,:]=7
        fg=np.ones_like(gray,'f')
        fg[:18]=.12
        lock=np.zeros_like(gray,bool)
        lock[52:72,61:91]=True
        base=np.repeat(gray[:,:,None],3,axis=2)
        def inject(tint,light,kinds):
            tint[:]=[34,-11,-30]
            light[:]=6
            kinds[:]=2
        image,mask,stats=mat.apply(gray,base,base,fg,lock,[],np.zeros_like(gray),[],{},[],inject)
        self.assertGreater(stats['changed'],500)
        self.assertFalse(mask[lock|(gray<32)|(fg<.54)].any())
        self.assertTrue(np.array_equal(mask>0,np.any(image!=base,axis=2)))
        chapter.changed_report(base,image,gray,fg,lock,[])
        forged=image.copy()
        forged[0,0]=0
        with self.assertRaises(ValueError):
            chapter.changed_report(base,forged,gray,fg,lock,[])

    def test_no_move_on_bad_mask(self):
        g=np.full((128,128),91,np.uint8)
        a=np.repeat(g[...,None],3,axis=2)
        with self.assertRaises(ValueError):
            mat.apply(g,a,a,np.full(g.shape,np.nan),g<32,[],g,[],{},[])

    def test_clothing_cannot_remove_consensus_hair(self):
        g=np.full((100,100),156,np.uint8)
        ids=np.ones_like(g)
        seg=np.zeros((2,100,100),np.uint8)
        seg[0]=3
        seg[1]=10
        seg[1,:18]=3
        revised=hair.resolve_cloth(g,[face()],seg,ids)
        self.assertTrue(np.array_equal(revised,seg))
        seg[1]=10
        self.assertFalse((hair.resolve_cloth(g,[face()],seg,ids)==3).any())


class IdentityTests(unittest.TestCase):
    def test_same_panel_requires_independent_montage_evidence(self):
        rows=[face(),face(figure=2,head=(47,42,110,130))]
        scores=np.full((4,2,2),.07)
        self.assertFalse(any(cast.links(rows,scores)))
        self.assertEqual(len(montage.candidates(0,rows,scores)),1)
        rows[1]['head']=(7,5,80,71)
        self.assertFalse(montage.candidates(0,rows,scores))

    def test_lookalike_veto(self):
        scores=np.full((4,3,3),.038)
        rows=[face(),face(page=1),face(figure=2)]
        self.assertFalse(any(cast.links(rows,scores)))
        self.assertTrue(all(cast.links(rows[:2],scores[:,:2,:2])))

    def test_disagreeing_identity_views(self):
        d=np.full((4,2,2),.03)
        d[0]=.2
        self.assertFalse(any(cast.links([face(),face(page=1)],d)))

    def test_no_distant_links(self):
        self.assertFalse(any(cast.links([face(),face(page=5)],np.full((4,2,2),.02))))

    def test_multiple_heads_on_one_figure(self):
        heads=cast.bind(np.zeros((64,64),np.uint8),[([4,3,17,14],.92),([38,37,48,54],.94)],
                        np.full((1,64,64),6.),[])
        self.assertEqual([r['figure'] for r in heads],[0,0])


class LibraryTests(unittest.TestCase):
    def test_source_canvas_never_scales_any_axis(self):
        for w,h in [(1280,694),(1280,576),(1280,1791),(1807,1280)]:
            u,v=fusion_queue.pad_size((w,h),32)
            self.assertTrue(w<=u<w+32 and h<=v<h+32)
            original=np.arange(w*h,dtype=np.uint8).reshape(h,w)
            prepared=donors.native.pad(original,(u,v))
            np.testing.assert_array_equal(prepared[:h,:w],original)
            self.assertEqual(prepared[-1,-1],original[-1,-1])

    def test_dgl_uses_reference_directly(self):
        program=donors.native.graph(Path('models'),Path('src.png'),Path('pad.png'),1280,1792,'x',42)
        self.assertNotIn('interpolate',program)
        self.assertIn('vae_encode(vae, pixels',program)
        self.assertIn('tensor::shape(reference)',program)
        self.assertIn('tensor::shape(prior)',program)

    def test_large_moss_and_spread(self):
        self.assertEqual(archive.moss_native.full_geometry(1353,1920),(1360,1920))
        self.assertEqual(archive.moss_native.full_geometry(1005,2297),(1008,2304))
        rects=archive.moss_native.tiles(2463,1790)
        self.assertEqual(len(rects),2)
        self.assertEqual(rects[0][2]-rects[1][0],64)
        self.assertEqual(rects[0][:2],(0,0))
        self.assertEqual(rects[1][2:],(2463,1790))

    def test_tile_overlap_preserves_pixel_grid(self):
        ids=np.arange(360*180,dtype=np.uint8).reshape(180,360)
        image=np.repeat(ids[...,None],3,axis=2)
        count=np.zeros_like(ids,'f')
        accum=np.zeros_like(image,'f')
        donors.native.blend_piece(accum,count,(0,0,212,180),image[:,:212])
        donors.native.blend_piece(accum,count,(148,0,360,180),image[:,148:])
        np.testing.assert_allclose(count,1.,atol=.00001)
        np.testing.assert_array_equal(np.rint(accum/count[...,None]),image)

    def test_lettering_at_break_not_identity_evidence(self):
        seq=['1','2','3','4','5']
        docs={k:True for k in seq}
        docs['3']=None
        self.assertEqual(library.unbroken(seq,'4',docs),['4','5'])
        self.assertEqual(library.unbroken(seq,'1',docs),['1','2'])
        self.assertFalse(library.sparse_print(np.full((128,128),134,np.uint8)))

    def test_lettering_fallback_can_resume_after_writing_pixels(self):
        g=np.full((320,340),255,np.uint8)
        g[145:153,50:135]=0
        saved=np.repeat(g[...,None],3,axis=2)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'parts/1'
            path.mkdir(parents=True)
            donors.Image.fromarray(saved).save(path/'checked-fallback.png')
            with patch.object(library.donors,'record',return_value={}), \
                 patch.object(library.donors,'validate',return_value='mock'), \
                 patch.object(library.donors.paint,'read',return_value=g), \
                 patch.object(library.trial.layout,'layout',return_value=[[],[]]), \
                 patch.object(library.trial.layout,'new_session',return_value=None), \
                 patch.object(library.direct,'paper',return_value=(g<0,None)), \
                 patch.object(library,'entry',return_value={'file':'stub'}), \
                 patch.object(library,'rgb',return_value=saved):
                result=library.fallback(Path(temp),{'folder':'1'},'no match')
                self.assertEqual(result['origin'],'source-lettering')
                self.assertTrue(result['isolated'])

    def test_adjacent_windows_stop_at_book_changes(self):
        rows=[dict(folder=str(k),book='b' if k<10 else 'c',colour=k==8) for k in range(13)]
        windows=library.contexts(rows,['c'])
        self.assertEqual(windows['9'],['5','6','7','9'])
        self.assertEqual(windows['10'],['10'])
        self.assertNotIn('8',windows)

    def test_native_budget(self):
        for size in [(1110,1553),(1280,1791),(1807,1280),(1353,1920),(2463,1790)]:
            w,h=archive.work_size(size)
            archive.moss_native.geometry(w,h)
            self.assertLessEqual(max(w/size[0],h/size[1]),1.)
            self.assertLess(abs(w/size[0]-h/size[1]),.001)
        self.assertEqual(archive.work_size((1280,1791)),(1280,1791))
        self.assertRaises(ValueError,archive.work_size,(80,1200))

    def test_cached_no_generation(self):
        row={'layers':dict(raw={'sha256':'m'},flux={'sha256':'f'},origin='moss')}
        with patch.object(donors.native,'moss',side_effect=AssertionError), \
             patch.object(donors.native,'flux',side_effect=AssertionError):
            self.assertEqual(donors.donors(Path('unused'),row,None,{}),row['layers'])

    def test_partial_donor_fills_only_missing_layer(self):
        with tempfile.TemporaryDirectory() as temp:
            dest=Path(temp)
            (dest/'1').mkdir()
            row={'layers':dict(flux={'sha256':'old'})}
            scan=dict(scan={'sha256':'s'},size=[1280,1807])
            with patch.object(donors.native,'flux',side_effect=AssertionError), \
                 patch.object(donors.native,'moss',return_value={'sha256':'m'}) as run:
                provided=donors.donors(dest,row,scan,{})
                run.assert_called_once_with(dest/'1/native',scan['scan'])
                self.assertEqual(provided['origin'],'native')
                self.assertEqual(provided['flux'],row['layers']['flux'])

    def test_incomplete_gpu_output_not_regenerated(self):
        with tempfile.TemporaryDirectory() as temp:
            dest=Path(temp)
            (dest/'1/native').mkdir(parents=True)
            row={'layers':dict(flux={'sha256':'f'})}
            with patch.object(donors.native,'checked',return_value=dest/'1/scan.png'), \
                 patch.object(donors.native.acquire,'acquire_native',side_effect=AssertionError):
                donors.Image.new('L',(970,1270)).save(dest/'1/scan.png')
                with self.assertRaises(ValueError):
                    donors.donors(dest,row,dict(scan={},size=[970,1270]),{})

    def test_dont_publish_cropped_or_wrong_donors(self):
        keys={k:dict(sha256=k) for k in ('flux','scan','raw')}
        row=dict(name='a',layers=keys)
        library.match(row,dict(keys,whole=True,name='a'))
        with self.assertRaises(ValueError):
            library.match(row,dict(keys,whole=False,name='a'))
        with self.assertRaises(ValueError):
            library.match(row,dict(keys,whole=True,name='a',raw=keys['flux']))


if __name__=='__main__':
    unittest.main()
