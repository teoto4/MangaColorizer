"""Fixed native geometry, chroma and training isolation contracts."""
from pathlib import Path
import copy
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import numpy as np
from mip import cloth_tones as tones, moss_light
from moss_complexion_review import edges
import moss_author_tones as fit
import moss_print_control as controls


def sample(shape=(103,121),m=1):
    gray=np.full(shape,178,'u1')
    rgb=np.broadcast_to(np.uint8([182,178,171]),shape+(3,)).copy()
    tokens=np.zeros((5,7,768),'f')
    tokens[:,:,0]=1.
    scores=np.zeros((5,7,4),'f')
    scores[:,:,m]=.88
    protected=np.zeros(shape,bool)
    model=np.zeros((3,769,5,3),'f')
    model[:,0]=np.float32([14.,7.,16.])
    return gray,rgb,tokens,scores,protected,model


def split_data():
    rows=[dict(file='input/tome/'+str(i)+'.png',sha256='s'+str(i)) for i in range(12)]
    split=dict(train=rows[:10],validation=rows[10:11],test=rows[11:],evaluation=[])
    card={k:k for k in fit.KEYS}
    card['train']=[r['sha256'] for r in split['train']]
    return rows,dict(split=split),card


class ToneProof(unittest.TestCase):
    def test_print_subset_keeps_position_and_id(self):
        rows,study,card=split_data()
        got,allowed=controls.controls(study,card)
        self.assertEqual(got,'tome')
        inventory=[dict(scan=dict(file=r['file'][6:],sha256=r['sha256'],position=i),mode='preserve')
                   for i,r in enumerate(rows)]
        out=controls.subset(inventory,allowed)
        self.assertEqual([(r['group'],r['scan']['position']) for r in out],[('validation',10),('test',11)])
        self.assertTrue(all(r['mode']=='print-control' for r in out))
        self.assertTrue(all(r['mode']=='preserve' for r in inventory))
        for bad in (inventory[:-1],inventory+[inventory[10]],inventory[:11]+[dict(inventory[11],mode='native')]):
            with self.assertRaises(ValueError):
                controls.subset(bad,allowed)

    def test_train_overlap_fails_even_for_different_file(self):
        rows,study,card=split_data()
        self.assertEqual(fit.training_set(study,card),rows[:10])
        study['split']['test'][0]['sha256']=rows[0]['sha256']
        for op in (controls.controls,fit.training_set):
            with self.assertRaises(ValueError):
                op(study,card)

    def test_repeated_training_and_map_mismatch_fail(self):
        rows,study,card=split_data()
        study['split']['train'].append(rows[0])
        with self.assertRaises(ValueError):
            fit.training_set(study,card)
        with tempfile.TemporaryDirectory() as root:
            directory=Path(root)/'tones'
            m=sample()[-1]
            receipts=[dict(source=q,map=q) for q in card['train']]
            info=fit.save(directory,card,receipts,m)
            self.assertEqual(info,fit.save(directory,card,receipts,m))
            self.assertTrue(np.array_equal(fit.load(directory,card)[0],m))
            for field in fit.KEYS:
                with self.assertRaises(ValueError):
                    fit.load(directory,dict(card,**{field:'changed'}))
            with self.assertRaises(ValueError):
                fit.save(directory,card,receipts,m*.71)
            self.assertTrue(np.array_equal(fit.load(directory,card)[0],m))
            with (directory/'tone.npy').open('ab') as out:
                out.write(b'tamper')
            with self.assertRaises(ValueError):
                fit.load(directory,card)

    def test_print_control_cannot_mix_books(self):
        rows,study,card=split_data()
        study['split']['test'][0]['file']='input/other/123.png'
        with self.assertRaises(ValueError):
            controls.controls(study,card)

    def test_print_control_fails_on_duplicate_holdout(self):
        rows,study,card=split_data()
        study['split']['validation'].append(copy.deepcopy(rows[11]))
        with self.assertRaises(ValueError):
            controls.controls(study,card)


class NativeTones(unittest.TestCase):
    def test_no_training_from_paper_or_solid_ink(self):
        g,rgb,x,*_=sample()
        for value in (255,0):
            rgb[:]=value
            obs=tones.observations(rgb,x)
            self.assertFalse(obs[1].any())
            with self.assertRaises(ValueError):
                tones.estimate([obs])
        with self.assertRaises(ValueError):
            tones.fit([obs]*9)

    def test_rejected_grid_and_weights(self):
        g,rgb,t,s,block,m=sample()
        for bad in (m[:-1],np.ones_like(m)*np.nan,m.astype('f8')):
            with self.assertRaises(ValueError):
                tones.validate(bad)
        for bad in (t*.5,t[:,:,:-1],t[:1]):
            with self.assertRaises(ValueError):
                tones.maps(m,bad)
        with self.assertRaises(ValueError):
            tones.apply(g,rgb,t,s[:4],block,m)
        with self.assertRaises(ValueError):
            tones.apply(g,rgb,t,s,block[:-1],m)

    def test_active_on_odd_native_grid_and_consistent_luma(self):
        gray,rgb,t,s,mask,m=sample()
        gray[20:35]=0
        gray[42:65]=255
        mask[:,40:69]=True
        intact=rgb.copy()
        changed,active,stats=tones.apply(gray,rgb,t,s,mask,m)
        self.assertTrue(active.any())
        self.assertFalse(active[mask|(gray!=178)].any())
        self.assertEqual(stats['pixels'],int(active.sum()))
        self.assertEqual(stats['by_material'],[0,int(active.sum()),0,0])
        self.assertTrue(np.array_equal(rgb,intact))
        self.assertTrue(np.array_equal(moss_light.luma(rgb),moss_light.luma(changed)))
        self.assertTrue(np.array_equal(active,np.any(changed!=rgb,axis=2)))
        self.assertEqual(edges(rgb,changed),0)

    def test_noise_and_the_unknown_material_remain_neutral(self):
        gray,rgb,t,s,mask,m=sample(m=0)
        rgb[:]=181
        after,changed,n=tones.apply(gray,rgb,t,s,mask,m)
        self.assertFalse(changed.any())
        self.assertTrue(np.array_equal(after,rgb))
        s[:]=.8
        self.assertFalse(tones.apply(gray,rgb,t,s,mask,m)[1].any())

    def test_dark_pigment_and_conflicting_models_abstain(self):
        gray,rgb,t,s,mask,m=sample()
        m[2,0]=[-16,-9,21]
        self.assertFalse(tones.apply(gray,rgb,t,s,mask,m)[1].any())
        rgb[:]=[255,0,20]
        self.assertFalse(tones.apply(gray,rgb,t,s,mask,sample()[-1])[1].any())

    def test_angular_bounding_and_antipodes(self):
        source=np.float32([[19,0],[0,0],[11,1],[9,-4]])
        forecast=np.tile(np.float32([[-20,0,21],[14,12,22],[2,18,19],[15,9,20]]),(1,3))
        first=tones.hues(source,forecast)
        self.assertTrue(np.isfinite(first).all())
        self.assertTrue(np.allclose(first[0],source[0],atol=1.e-4))
        self.assertLessEqual(np.linalg.norm(first[1]),7.001)
        self.assertLessEqual(np.linalg.norm(first-source,axis=1).max(),9.001)
        self.assertGreater(first[1].min(),2.)

    def test_native_sampling_matches_levels_without_top_left_bias(self):
        field=np.zeros((2,2,5,9),'f')
        for k,v in enumerate(tones.LEVELS):
            field[:,:,k,0]=v
        field[:,1,:,1]=1.
        levels=np.float32([[5,24,44,55,62],[68,76,80,89,99]])
        active=np.ones(levels.shape,bool)
        predicted=tones.lookup(field,levels,active).reshape(*levels.shape,9)
        self.assertTrue(np.allclose(predicted[:,:,0],np.clip(levels,24,91)))
        self.assertTrue(np.allclose(predicted[:,2,1],.5))
        self.assertTrue(np.allclose(predicted[:,4,1],1.))

    def test_exact_rgb_luma_at_gamut_boundaries(self):
        rng=np.random.default_rng(42)
        image=rng.integers(0,256,size=(11000,3),dtype=np.uint8)
        target=rng.uniform(-50,50,size=(len(image),2)).astype('f')
        out=tones.project(image,target)
        self.assertTrue(np.array_equal(moss_light.luma(image[None]),moss_light.luma(out[None])))

    def test_rounding_edges_do_not_propagate(self):
        gray,old,*_=sample()
        proposed=old.copy()
        proposed[23:93,11:21]=[200,171,160]
        proposed[23:93,11:21]=tones.press_light.exact(proposed[23:93,11:21],moss_light.luma(old)[23:93,11:21])
        result,count=tones.seams(old,proposed)
        self.assertGreater(count,0)
        self.assertEqual(edges(old,result),0)
        self.assertTrue(np.array_equal(moss_light.luma(old),moss_light.luma(result)))
        self.assertTrue(np.array_equal(old[:23],result[:23]))
        self.assertTrue(np.any(result!=old))


class BookIntegration(unittest.TestCase):
    def module(self,gray,t,s,m):
        from types import SimpleNamespace
        import moss_book_tones as runner
        model=runner.Tones.__new__(runner.Tones)
        model.config={'name':'test'}
        model.key='proof-hash'
        model.model=m
        model.scans=SimpleNamespace(image=lambda i:gray,field=lambda i:(t,s))
        model.table={5:{}}
        model.job=Path('proof')
        return model

    def test_change_cannot_cover_a_previous_material_or_restore_paper(self):
        from unittest.mock import patch
        g,r,t,s,veto,m=sample()
        v=self.module(g,t,s,m)
        marks=np.zeros_like(g)
        marks[9:22]=13
        marks[24:30]=10
        paper=np.zeros_like(g)
        paper[40:51]=255
        raw=r.copy()
        raw[marks>0]=187
        with patch('moss_book_tones.protected',return_value=(marks>0)|(paper>0)):
            out,after,note=v.apply(5,g,r,marks,paper)
            self.assertTrue(note['pixels'] and (after==14).sum()==note['pixels'])
            self.assertTrue(np.all(after[marks>0]==marks[marks>0]))
            self.assertFalse((after[paper>0]>0).any())
            orig,history=v.verify(5,g,raw,out,after,paper,note)
            self.assertTrue(np.array_equal(orig,r) and np.array_equal(history,marks))
            with self.assertRaises(ValueError):
                v.verify(5,g,raw,out,after,paper,dict(note,pixels=0))
            with self.assertRaises(ValueError):
                v.apply(5,g,r,after,paper)
            with self.assertRaises(ValueError):
                v.verify(5,g,raw,r,after,paper,note)

    def test_disabled_means_no_inputs_and_no_unattributed_marker(self):
        from types import SimpleNamespace
        from moss_book_tones import Tones
        obj=Tones(SimpleNamespace(),None,None,None)
        g,r,*_=sample()
        history=np.zeros_like(g)
        self.assertIs(obj.apply(2,g,r,history,None)[0],r)
        original,marks=obj.verify(2,None,r,r,history,None,None)
        self.assertIs(original,r)
        history[0]=14
        with self.assertRaises(ValueError):
            obj.verify(2,None,r,r,history,None,None)

    def test_exclusion_uses_only_registered_policy_if_present(self):
        from unittest.mock import patch
        import moss_book_tones as runner
        g,_,_,_,_,_=sample()
        rec=dict(index=3,guide_sha='guide',fields='g',controls='d',policy='regions',source='seq')
        labels=np.zeros_like(g)
        marks=labels.copy()
        paper=labels.copy()
        areas=labels.copy()
        for i,m in enumerate((marks,paper,areas,labels)):
            m[i]=2
        labels[4]=1
        spec=dict(index=3,source='seq',mask='labels')
        physical=dict(index=3,regions='areas',input='guide')
        with patch.object(runner,'digest',side_effect=['guide','regions','guide']), \
             patch.object(runner,'checked',return_value=''), \
             patch.object(runner,'read',side_effect=[spec,physical,spec]), \
             patch.object(runner,'pixels',side_effect=[labels,areas,labels]):
            blocked=runner.protected(ROOT,rec,3,marks,paper)
            self.assertTrue(blocked[:4].all())
            self.assertFalse(blocked[4:].any())
            loose=runner.protected(ROOT,dict(rec,policy=None),3,marks,paper)
            self.assertFalse(loose[2].any())
            self.assertTrue(loose[3].all())


class HoldoutGate(unittest.TestCase):
    def test_overlap_removed_and_halo_cannot_touch_seen_crop(self):
        import moss_print_scores as test
        source=dict(file='input/tome/b.png',sha256='s')
        def crop(rect):
            return dict(source=source,group='test',crop=rect)
        doc=dict(pairs=[crop([0,5,18,14]),crop([13,15,12,15])])
        m=test.outside((60,44),source,doc)
        self.assertEqual(int((~m).sum()),18*14+12*15-5*4)
        self.assertEqual(len(list(test.windows([[32,29,'skin','chin']],m))),1)
        for mark in ([[26,29,'skin','near boundary']],[[3,11,'metal','seen']],
                     [[32,29,'eye','a'],[32,29,'eye','b']],[[0,42,'cloth','corner']]):
            with self.assertRaises(ValueError):
                list(test.windows(mark,m))

    def test_tampered_luma_and_wrong_spatial_extent_fail(self):
        import moss_print_scores as test
        g,r,*_=sample()
        changed=r.copy()
        changed[5,4]=255
        with self.assertRaises(ValueError):
            test.ink(g,r,changed)
        with self.assertRaises(ValueError):
            test.ink(g[1:],r,r)

    def test_gates_measure_each_source_not_number_of_pixels(self):
        import moss_print_scores as test
        def row(delta=-1):
            values={}
            for name in ('raw','before','after'):
                data={k:10. for k in test.KEYS}
                if name=='after':
                    data['ab_error']+=delta
                values[name]=dict(outer=data,full=data)
            return dict(points=[dict(kind='skin',ab=[15,19,14])],checks=dict(seams=0),values=values)
        good=[row() for _ in range(4)]
        testpass=lambda xs:test.decision(xs)['checks']['passed']
        self.assertTrue(testpass(good+[row(.29)]))
        self.assertFalse(testpass(good+[row(.3)]))
        self.assertFalse(testpass(good[:3]+[row(0),row(0)]))
        self.assertFalse(testpass(good))
        self.assertFalse(testpass(good+[dict(row(),checks=dict(seams=1))]))
        fail=dict(row(),points=[dict(kind='metal',ab=[15,2,10.01])])
        self.assertFalse(testpass(good+[fail]))
        washed=[row()for _ in range(5)]
        for r in washed:
            r['values']['after']['outer']['output_chroma']=9.5
        self.assertFalse(testpass(washed))
        self.assertFalse(testpass([dict(row(),points=[]) for _ in range(5)]))

    def test_score_excludes_exposed_regions_from_statistics(self):
        from moss_print_scores import compare
        target=np.broadcast_to(np.float32([53,18,5]),(40,54,3))
        pred=target.copy()
        pred[:20,:30]=[50,25,12]
        outer=np.ones(target.shape[:2],bool)
        outer[:20,:30]=False
        self.assertEqual(compare(target,pred,outer)['ab_error'],0.)
        score=compare(target,pred,np.ones_like(outer))
        self.assertGreater(score['ab_error'],1.)


class Recovery(unittest.TestCase):
    def test_incomplete_worker_archive_is_kept_until_a_receipt_is_committed(self):
        from moss_author_set import write,read
        from mip.runtime import digest
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)
            data={'tokens':np.ones((2,2,768),'f'),'scores':np.full((2,2,4),.15,'f')}
            broken=path/'0008.npz'
            broken.write_bytes(b'old unfinished bytes')
            controls.publish_field(path,8,'my-plan',data,write)
            spec=read(path/'0008.json')
            self.assertEqual(spec,dict(index=8,map=digest(broken),plan='my-plan',shape=[2,2,4]))
            self.assertEqual(next(path.glob('.unfinished-*.npz')).read_bytes(),b'old unfinished bytes')
            with self.assertRaises(ValueError):
                controls.publish_field(path,8,'new-plan',data,write)
            with np.load(broken,allow_pickle=False)as f:
                self.assertTrue(np.array_equal(f['scores'],data['scores']))

    def test_lost_receipt_on_interrupt_does_not_replace_an_actual_record(self):
        from moss_author_set import write
        def fail(filename,data):
            raise OSError('stopped')
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            data={'scores':np.ones((2,2,4),'f')}
            with self.assertRaises(OSError):
                controls.publish_field(directory,9,'k',data,fail)
            self.assertFalse((directory/'0009.json').exists())
            controls.publish_field(directory,9,'k',data,write)
            self.assertTrue((directory/'0009.json').is_file())
            self.assertTrue(next(directory.glob('.unfinished-*.npz')).is_file())

    def test_optional_tones_preflight_does_not_silently_substitute_weights(self):
        from moss_book_tones import enabled
        with tempfile.TemporaryDirectory() as tmp:
            bundle=Path(tmp)/'profile'
            self.assertFalse(enabled(bundle))
            with self.assertRaises(ValueError):
                enabled(bundle,force=True)
            fit.sibling(bundle).mkdir()
            with self.assertRaises(OSError):
                enabled(bundle)
            self.assertFalse(enabled(bundle,off=True))

    def test_holdout_windows_must_not_overlap_each_other(self):
        import moss_print_scores as test
        with self.assertRaises(ValueError):
            list(test.windows([[14,14,'cloth','edge'],[18,18,'skin','same corner']],np.ones((64,64),bool)))


if __name__=='__main__':
    unittest.main()
