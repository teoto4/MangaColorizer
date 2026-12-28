"""Selection, cache, alias and release boundaries for cross-page colour evidence."""
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch,Mock
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import moss_book as book
from moss_author_set import write
import moss_book_flow as app


class History(unittest.TestCase):
    def setUp(self):
        cache=tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        home=Path(cache.name).resolve()
        (home/'routes').mkdir()
        rows=[]
        for i,k in enumerate(['a','b','b','c','d','e','f']):
            mode={3:'preserve',4:'oversize'}.get(i,'native')
            rows.append(dict(scan=dict(name=str(i),sha256=k),mode=mode))
        flow=app.Flow.__new__(app.Flow)
        flow.job=home
        flow.controls=False
        flow.rows=rows
        flow.stop=home/'STOP'
        flow.adapter='adapter'
        flow.profile='profile'
        flow.book='unittest'
        flow.events=home/'events'
        self.flow=flow
        self.table={1:self.route(1)}
        self.ready={1:self.receipt(1)}

    def route(self,i):
        return dict(index=i,fields='body',controls='bounded',render='paint-body-plain',
                    source=dict(sha256=self.flow.rows[i]['scan']['sha256']),policy=None)

    def receipt(self,i):
        return dict(index=i,raw=dict(sha256='raw'+str(i)),record=dict(sha256='proof'+str(i)),
                    source=self.route(i)['source'])

    def install(self,i,**kw):
        route=self.route(i)
        route.update(kw)
        write(self.flow.job/'routes'/f'{i}.json',route)
        out=self.flow.job/'paint-body-plain'/str(i)
        out.mkdir(parents=True)
        write(out/'accepted.json',{'index':i})

    def prove(self,job,groups,rows):
        self.assertEqual(self.flow.job,job)
        self.assertEqual(self.flow.rows,rows)
        f,c,ids=groups[0]
        self.assertEqual((f,c),('body','bounded'))
        return {i:self.route(i) for i in ids}

    def accept(self,job,row,adapter):
        self.assertEqual(self.flow.adapter,adapter)
        self.assertEqual(self.flow.job,job)
        return self.receipt(row['index'])

    def scope(self):
        return app.palette_scope(self.flow,self.table,self.ready)

    def test_select_one_visits_only_verified_unique_monochrome_siblings(self):
        for i in [0,2,3,4,5]:
            self.install(i)
        write(self.flow.job/'routes/6.json',self.route(6))  # prepared, never rendered
        with patch.object(app,'partition',side_effect=self.prove) as rebuild, \
                patch.object(app,'accepted',side_effect=self.accept) as read:
            routes,evidence=self.scope()
        self.assertEqual(rebuild.call_count,2)
        self.assertEqual(read.call_count,2)
        self.assertEqual([0,1,5],list(routes))
        self.assertEqual([0,1,5],list(evidence))
        self.assertEqual([1],list(self.table))
        self.assertEqual([1],list(self.ready))
        self.assertEqual(self.flow.palette_witnesses,[dict(index=0,source='a',raw='raw0',receipt='proof0'),
                                                      dict(index=5,source='e',raw='raw5',receipt='proof5')])
        self.assertFalse(self.flow.palette_skipped)

    def test_stale_witness_never_prevents_selection_or_becomes_evidence(self):
        self.install(0,render='../result')
        self.install(5)
        self.install(6,source={'sha256':'wrong'})
        with patch.object(app,'partition',side_effect=self.prove) as rebuild, \
                patch.object(app,'accepted',side_effect=ValueError('bad input')) as read:
            self.assertEqual(self.scope(),(self.table,self.ready))
        self.assertEqual(rebuild.call_count,2)
        self.assertEqual(read.call_count,1)
        self.assertEqual([0,5,6],self.flow.palette_skipped)
        self.assertFalse(self.flow.palette_witnesses)

    def test_explicit_ablation_resets_old_evidence(self):
        self.install(0)
        self.flow.palette_witnesses=[dict(index=0)]
        self.flow.selection_only=True
        with patch.object(app,'partition',side_effect=AssertionError('read outside choice')):
            self.assertEqual(self.scope(),(self.table,self.ready))
        self.assertFalse(self.flow.palette_witnesses)

    def test_incomplete_selection_is_an_error(self):
        with self.assertRaises(ValueError):
            app.palette_scope(self.flow,self.table,{})

    def test_pause_between_witnesses(self):
        self.flow.stop.touch()
        with self.assertRaises(app.Pause):
            self.scope()

    def test_cached_only_cannot_launch_missing_route_or_raw(self):
        self.flow.paint=Mock(side_effect=AssertionError('must never render'))
        self.flow.prepare=Mock(return_value=self.table)
        self.flow.done=Mock(return_value={})
        with self.assertRaisesRegex(ValueError,'маршрута'):
            book.process(self.flow,[1],cached_only=True)
        self.flow.prepare.assert_not_called()
        write(self.flow.job/'routes/1.json',self.table[1])
        with self.assertRaisesRegex(ValueError,'RAW'):
            book.process(self.flow,[1],cached_only=True)
        self.flow.paint.assert_not_called()

    def test_export_and_ocr_receive_requested_ids_only(self):
        write(self.flow.job/'routes/1.json',self.table[1])
        self.install(0)
        self.flow.paint=Mock(side_effect=AssertionError('must never render'))
        self.flow.prepare=Mock(return_value=self.table)
        self.flow.done=Mock(return_value=self.ready)
        result={1:{'file':'example'}}
        with patch.object(app,'partition',side_effect=self.prove), \
                patch.object(app,'accepted',side_effect=self.accept), \
                patch.object(book.finish,'context',return_value=result) as context, \
                patch.object(book.finish,'letters',return_value=(result,{})) as letters, \
                patch.object(book.finish,'export',return_value='OK') as export:
            self.assertEqual('OK',book.process(self.flow,[2],cached_only=True))
        self.assertEqual([0,1],list(context.call_args.args[2]))
        self.assertEqual([1],context.call_args.args[3])
        letters.assert_called_once_with(self.flow,self.ready,result)
        export.assert_called_once_with(self.flow,[2],{2:1},self.ready,result,{})
        self.flow.paint.assert_not_called()


if __name__=='__main__':
    unittest.main()
