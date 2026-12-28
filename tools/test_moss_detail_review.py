"""Small, offline checks. No weights, user scans, prompts or user edits required."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from mip import ink_parts as ip,ink_locator as loc,ink_detail as trial,ink_review as audit,ink_history as history
from mip import cloth_exposure as light,cloth_piece_blend as blend,cloth_pieces as pieces,moss_light
from moss_complexion_review import edges
import moss_region_cache as memo
import moss_book_polish as polish


def fabric(book='volume',source='a',track=7,ab=(0,-23),owner=3):
    return pieces.Piece(book,source,3,1,4000,.04,owner,.98,track,np.float32([0,0,0,1.]),1.,
                        np.float32([40,70,100,145,192]),np.float32([1,0,0]),
                        np.tile(np.float32(ab),(5,1)))


class Cloth(unittest.TestCase):
    def test_same_wearer_can_have_two_different_garments(self):
        def segment(track,b):
            return fabric(owner=0),dict(track=track,curve=[[0,b]]*5)
        parts=[segment(2,-23),segment(2,-20),segment(3,-23),segment(2,20)]
        self.assertEqual(blend.palette_groups(parts),[[1,2],[3],[4]])

    def test_fold_repair_requires_consent_and_no_protected_pixels(self):
        tags=np.array([[1,1,1,0,0,2,2]],'u1')
        groups=np.ones_like(tags,'i')
        free=tags==0
        for owner,c,expected in [(5,-19,True),(6,-19,False),(5,18,False)]:
            choices=[(fabric(owner=0),dict(track=k,curve=[[0,b]]*5))
                     for k,b in [(5,-22),(owner,c)]]
            proposal=tags.copy()
            blend.agreement(proposal,groups,choices,free)
            self.assertEqual(bool(proposal.all()),expected)
            self.assertTrue(np.array_equal(proposal[~free],tags[~free]))
            self.assertFalse(blend.absorb(proposal,groups,free).any())

    def test_continuous_ink_blocks_growth_into_the_background(self):
        g=np.full((66,80),182,'u1')
        g[32:35]=0
        lab=np.broadcast_to(np.float32([67,11,6]),g.shape+(3,))
        m=np.zeros_like(g)
        m[38:,:39]=1
        m[38:,41:]=2
        choices=[(fabric(owner=0),dict(track=4,curve=[[0,-23]]*5))]*2
        blend.cloth_border(g,lab,m,m.copy(),choices,np.zeros_like(g))
        self.assertFalse(m[:35].any())
        self.assertTrue(m[36:].all())

    def test_fade_never_extends_into_a_protected_island(self):
        start=np.zeros((80,80),'u1')
        start[:,:32]=2
        assigned=np.zeros_like(start)
        free=np.zeros_like(start,bool)
        groups=np.ones_like(start,'i')
        protect=free.copy()
        protect[12,14]=True
        self.assertIsNone(blend.soften(assigned,start,groups,protect,free))
        self.assertFalse(assigned.any())
        weight=blend.soften(assigned,start,groups,free,free)
        self.assertTrue(np.array_equal(start,assigned))
        self.assertEqual(float(weight[:,31].max()),0)
        self.assertGreater(float(weight[:,0].min()),.9)

    def test_requires_distinct_pages_but_no_cross_book_fallback(self):
        target=fabric(source='target')
        a=fabric()
        self.assertIsNone(pieces.proposal(target,[a,target,a]))
        self.assertIsNone(pieces.proposal(target,[a,fabric(source='b',book='different')]))
        self.assertIsNone(pieces.proposal(target,[a,fabric(source='b',track=2)]))
        result=pieces.proposal(target,[a,fabric(source='b')])
        self.assertEqual(len(result['sources']),2)

    def test_muted_or_disputed_reference_stays_out(self):
        for ab in [(0,-9),(0,-13),(0,-40)]:
            self.assertIsNone(pieces.proposal(fabric(source='aim'),[fabric(ab=ab),fabric(ab=ab,source='b')]))
        self.assertIsNone(pieces.proposal(fabric(source='aim'),[fabric(),fabric(source='b',ab=(24,2))]))

    def test_gaps_do_not_erase_a_uniform_surface(self):
        tags=np.ones((54,51),'u1')
        tags[0,:2]=[0,2]
        cells=np.ones_like(tags,dtype='i')
        protect=np.zeros_like(tags,bool)
        chosen=blend.absorb(tags,cells,protect)
        self.assertEqual(chosen[0,:2].tolist(),[1,2])
        protect[0,0]=True
        self.assertFalse(blend.absorb(tags,cells,protect).any())

    def test_grazing_tag_does_not_unprotect_another_component(self):
        ids=np.repeat([[1,2]],100,axis=0).astype('i')
        votes=np.zeros((3,4),'f')
        votes[1:]=[0,-.2,0,.7]
        stats=np.zeros((3,5),'i')
        stats[:,4]=[0,100,100]
        tags=np.zeros_like(ids)
        tags[:2,0]=1
        tags[:8,1]=1
        m=pieces.automatic_skin(tags,(ids,stats,None,votes))
        self.assertEqual(int(m.sum()),8)
        self.assertTrue(m[0,1])

    def test_no_external_reference_in_isolation_mode(self):
        with self.assertRaises(ValueError):
            polish.archived(type('Flow',(),dict(selection_only=True)),{},Path('unknown'))
        self.assertIsNone(polish.linked_archive(type('Flow',(),dict(selection_only=True))))

    def test_local_reference_requires_same_book_and_matching_hash(self):
        with tempfile.TemporaryDirectory() as stage:
            root=Path(stage).resolve()
            job=root/'Logs'/'book'
            job.mkdir(parents=True)
            book=job/'book.json'
            report=root/'Logs'/'saved.json'
            polish.write(book,dict(version='unit'))
            polish.write(report,dict(pages=[]))
            flow=type('Flow',(),dict(book='A',profile='1',job=job))()
            import moss_author_set
            with patch.object(polish,'ROOT',root),patch.object(moss_author_set,'ROOT',root):
                self.assertIsNone(polish.linked_archive(flow))
                polish.immutable(job/'wardrobe-source.json',dict(book='A',profile='1',
                                 inventory=polish.entry(book),report=polish.entry(report)))
                self.assertEqual(polish.linked_archive(flow),report)
                flow.selection_only=True
                self.assertIsNone(polish.linked_archive(flow))
                flow.selection_only=False
                flow.book='B'
                self.assertIsNone(polish.linked_archive(flow))
                flow.book='A'
                report.write_text('{}',encoding='utf-8')
                self.assertIsNone(polish.linked_archive(flow))
                flow.wardrobe_archive=Path('../other.json')
                with self.assertRaises(ValueError):
                    polish.linked_archive(flow)

    def test_light_does_not_repaint_chroma_or_paper(self):
        rgb=np.full((139,181,3),[151,108,137],'u1')
        gray=np.full(rgb.shape[:2],173,'u1')
        gray[:,75:82]=15
        rgb[:,75:82]=15
        gray[31:36,:]=43
        block=np.zeros_like(gray,bool)
        block[:9]=True
        n,d,r=light.apply(gray,rgb,block)
        self.assertGreater(r['pixels'],500)
        self.assertFalse(d[block|(gray<=32)].any())
        self.assertTrue(np.array_equal(n,rgb+d[...,None]))
        self.assertFalse(np.any(n<rgb))
        self.assertEqual(edges(rgb,n),0)
        strong,retained=moss_light.line_check(gray.astype('f'),rgb,n)
        self.assertGreater(strong,0)
        self.assertEqual(strong,retained)
        self.assertTrue(np.array_equal(n,light.apply(gray,rgb,block)[0]))

    def test_light_cannot_change_an_already_bright_render(self):
        rgb=np.full((56,70,3),194,'u1')
        g=np.full(rgb.shape[:2],137,'u1')
        self.assertTrue(np.array_equal(rgb,light.apply(g,rgb,g==0)[0]))
        with self.assertRaises(ValueError):
            light.apply(g,rgb,g==0,before=rgb-1)
        with self.assertRaises(ValueError):
            light.apply(g,rgb[:,:-1],g==0)


class NetworkGeometry(unittest.TestCase):
    def test_pixel_centres_and_letterbox_on_a_portrait(self):
        gray=np.zeros((319,159),'u1')
        t,f=ip.view(gray,640)
        self.assertEqual(t.shape,(1,3,640,640))
        x,y,w,h,r,b=f
        values=np.zeros((1,43,2),'f')
        values[0,:4,:]=np.array([x+w*.5,y+h*.5,w,h])[:,None]
        values[0,6,:]=[.8,.7]
        values[0,11,:]=5.
        out=ip.decode(values,np.ones((1,32,160,160),'f'),f)
        self.assertEqual(len(out),1)
        self.assertEqual(out[0].category,2)
        self.assertEqual(out[0].box,(0,0,r,b))
        self.assertTrue(out[0].support.all())
        self.assertEqual(out[0].full(gray.shape).shape,gray.shape)

    def test_class_mapping(self):
        a=np.zeros((1,7,3),'f')
        a[0,:4,:]=np.float32([300,200,40,52])[:,None]
        a[0,4:]=np.eye(3,dtype='f')*.6
        out=loc.decode(a,(0,0,640,640,640,640))
        self.assertEqual(sorted(p.category for p in out),[1,2,3])
        self.assertTrue(all(p.box==(280,174,320,226) for p in out))

    def test_nan_rejected(self):
        with self.assertRaises(ValueError):
            loc.decode(np.full((1,7,3),np.nan),(0,0,640,640,640,640))
        with self.assertRaises(ValueError):
            ip.decode(np.zeros((1,43,1)),np.full((1,32,160,160),np.nan),(0,0,640,640,640,640))

    def test_mirror_alone_cannot_create_a_detection(self):
        s=np.zeros((70,120),'u1')
        s[:,0]=255
        def fake(image,side):
            return [loc.Witness(2,.7,(24,10,57,38))] if not image[0,0] else []
        v=audit.views(s,fake)
        self.assertEqual(v[0][1].box,(63,10,96,38))
        self.assertFalse(audit.propose(v))

    def test_model_disagreement_and_duplicate_view(self):
        r=loc.Witness(2,.7,(17,22,55,72))
        other=loc.Witness(3,.8,(23,25,54,77))
        result=audit.propose([((640,False),r),((640,False),r),((960,False),other)])
        self.assertTrue(all(x.conflict and x.votes==1 for x in result))

    def test_protected_screen_never_calls_region_segmentation(self):
        ref=(30,31,86,88)
        scan=np.full((114,105),140,'u1')
        def locate(src,side):return [loc.Witness(2,.9,ref)]
        def forbidden(*args):raise AssertionError
        def block(src,side):return [loc.Witness(1,.7,ref)]
        rows=audit.review(scan,locate,forbidden,block)
        self.assertEqual(rows[0][0]['status'],'protected')
        self.assertIsNone(rows[0][1])

    def test_dark_bar_not_a_dark_background(self):
        crop=np.full((141,86),115,'u1')
        crop[14:122,40:51]=4
        self.assertTrue(audit.dark_bar(crop))
        self.assertFalse(audit.dark_bar(crop*0))

    def test_mask_is_clipped_to_its_independent_box(self):
        q=audit.Proposal(2,(3,6,24,44),3,.83)
        obj=ip.Detection(2,.82,(1,9,21,49),np.full((40,20),231,'u1'))
        status,mask,_,_=audit.combine(q,[('a',obj),('b',obj)])
        self.assertEqual(status,'candidate')
        self.assertEqual(mask.box,q.box)
        self.assertFalse(mask.support[:3].any())
        self.assertTrue(mask.support[5,3])

    def test_cache_integrity_and_cancel(self):
        with (tempfile.TemporaryDirectory() as tmp,patch.object(memo,'ROOT',Path(tmp)),
              patch('moss_author_set.ROOT',Path(tmp))):
            cache=memo.Observations(Path('example'))
            s=np.zeros((40,62),'u1')
            fake=ip.Detection(2,.6,(1,1,7,8),np.full((7,6),215,'u1'))
            with patch.object(ip,'Network',return_value=lambda *a:[fake])as net:
                first,receipt=cache.observe(s,'medium')
                self.assertEqual(first[0].box,fake.box)
                self.assertEqual(cache.observe(s,'medium')[1],receipt)
                net.assert_called_once()
            file=next(cache.home.glob('*/masks.npz'))
            with file.open('ab') as stream:stream.write(b'bad')
            with self.assertRaises(ValueError):
                cache.observe(s,'medium')
            with self.assertRaises(InterruptedError):
                memo.Locations(Path('boxes'),lambda:True).observe(s)


class Neighbours(unittest.TestCase):
    def example(self,n,cls=3,**overrides):
        entry=dict(book='a',source=str(n),position=n,index=n,ordinal=0,
                   record=dict(locator=.62,category=cls,status='candidate',views=3),vector=np.float32([1,0]))
        entry.update(overrides)
        return history.View(**entry)

    def test_context_can_only_veto(self):
        q=self.example(6,2)
        decisions=history.compare([q,self.example(2),self.example(3),self.example(4)])
        out=history.annotate(6,[(q.record,object())],decisions)
        rec,part=out[0]
        self.assertEqual(rec['category'],2)
        self.assertEqual(rec['context']['suggested'],3)
        self.assertEqual(rec['status'],'context-veto')
        self.assertFalse(trial.useful(rec))
        self.assertIsNone(part)
        self.assertNotIn('context',q.record)

    def test_no_synthetic_witnesses(self):
        initial=[self.example(6,2),self.example(2),self.example(3)]
        for bad in [self.example(4,book='b'),self.example(4,source='3'),self.example(4,position=12),
                    self.example(4,2),self.example(4,vector=np.float32([0,1])),
                    self.example(4,record=dict(views=4,status='candidate',locator=.7,category=3,
                                               context={'suggested':3}))]:
            self.assertNotIn((6,0),history.compare(initial+[bad]))

    def test_match_is_never_permission_to_edit(self):
        q=self.example(6)
        q.record.update(status='uncertain')
        decisions=history.compare([q,self.example(1),self.example(2),self.example(3)])
        rec,part=history.annotate(6,[(q.record,None)],decisions)[0]
        self.assertFalse(rec['context']['disagreement'])
        self.assertEqual(rec['status'],'uncertain')
        self.assertIsNone(part)

    def test_empty_and_bad_fields(self):
        v=history.describe(np.zeros((4,4,8),'f'),(100,50),(20,20,50,45))
        self.assertTrue(np.isfinite(v).all())
        self.assertEqual(np.linalg.norm(v),0)
        with self.assertRaises(ValueError):
            history.describe(np.ones((4,4,3),'f'),(100,50),(3,6,40,52))


class ControlledTrial(unittest.TestCase):
    def sample(self,category=2,colour=(74,42,110),state='candidate'):
        g=np.full((100,100),156,'u1')
        old=np.full((100,100,3),[196,153,146],'u1')
        old[40:60,40:60]=colour
        p=ip.Detection(category,.8,(32,32,68,68),np.zeros((36,36),'u1'))
        p.probability[8:28,8:28]=255
        rec=dict(box=list(p.box),category=category,status=state,locator=.8,views=4)
        def contour(*args):
            return np.stack([p.support]*3),np.tile(np.float32([.9,.31,400]),(3,1))
        return g,old,g<2,[(rec,p)],contour

    def test_outliers_use_neighbour_tone_only_inside_the_contour(self):
        for category,bad in [(2,(74,42,110)),(3,(43,156,61))]:
            g,old,guard,items,shape=self.sample(category,bad)
            result,mask,note=trial.trial(g,old,guard,items,shape)
            self.assertEqual(note['pixels'],400)
            self.assertTrue(np.array_equal(mask>0,np.any(result!=old,2)))
            self.assertTrue(np.array_equal(moss_light.luma(old),moss_light.luma(result)))
            self.assertFalse(mask[:40].any())
            self.assertEqual(edges(old,result),0)

    def test_no_change_on_ordinary_warm_or_previously_protected_colour(self):
        for args in [self.sample(colour=(167,118,123)),self.sample(state='protected'),self.sample(category=1)]:
            result,mask,note=trial.trial(*args)
            self.assertFalse(mask.any())
            self.assertTrue(np.array_equal(result,args[1]))

    def test_no_amplification_of_a_cast_or_a_competing_class(self):
        g,old,guard,items,shape=self.sample()
        old[:]=[74,42,110]
        self.assertFalse(trial.trial(g,old,guard,items,shape)[1].any())
        g,old,guard,items,shape=self.sample()
        rival=dict(items[0][0],category=3,status='conflict')
        self.assertFalse(trial.trial(g,old,guard,items+[(rival,None)],shape)[1].any())

    def test_a_single_protected_pixel_cannot_be_crossed(self):
        g,old,guard,items,shape=self.sample()
        guard[57,45]=True
        result,mask,_=trial.trial(g,old,guard,items,shape)
        self.assertFalse(mask[guard].any())
        self.assertTrue(np.array_equal(result[guard],old[guard]))

    def test_overlapping_outlines_exclude_the_rival_and_its_margin(self):
        g,old,guard,items,shape=self.sample()
        rival=dict(items[0][0],category=3,status='conflict',locator=.36,box=[60,32,96,68])
        outline=np.zeros((3,36,36),bool)
        outline[:,:,0:18]=True
        cert=np.tile(np.float32([.9,.5,648]),(3,1))
        def proof(i,*args):
            return (outline,cert) if i else shape()
        result,mask,report=trial.trial(g,old,guard,items+[(rival,None)],proof)
        self.assertFalse(mask[:,56:].any())
        self.assertTrue(np.array_equal(old[:,56:],result[:,56:]))


if __name__=='__main__':
    unittest.main()
