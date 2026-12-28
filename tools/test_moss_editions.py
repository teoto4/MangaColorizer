"""Production paths with tiny isolated books. These tests never load any model."""
import copy
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch,Mock
import urllib.request
import urllib.error
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import moss_editions as e
import moss_author_set as files
import moss_shelf as shelf
import moss_pure as pure
from PIL import Image


class BookCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        for mod in (e,e.app,files,shelf,pure):
            self.enterContext(patch.object(mod,'ROOT',self.root))
        self.logs = self.root/'Logs'
        self.logs.mkdir()
        self.profile = self.root/'profile'
        self.profile.mkdir()
        (self.profile/'author.json').write_text('{}')
        self.enterContext(patch.object(e.app,'ADAPTER',self.profile))
        self.enterContext(patch.object(e.app.cloth_contracts,'portable',return_value={'adapter':'Fan'}))
        self.enterContext(patch.object(e.app.Flow,'run',side_effect=AssertionError('unexpected subprocess')))
        self.src = self.root/'input'/'Volume'
        self.src.mkdir(parents=True)
        self.color = self.src/'01.jpg'
        Image.new('RGB',(333,395),(180,70,120)).save(self.color)
        self.gray = self.src/'02.png'
        Image.new('L',(333,395),230).save(self.gray)
        (self.src/'03.png').write_bytes(self.gray.read_bytes())
        self.rows = e.bk.inventory(self.root/'input','Volume')
        self.file = self.logs/'raw.png'
        Image.new('RGB',(333,395),(190,70,150)).save(self.file)
        self.record = dict(source=files.entry(self.gray),scan=files.entry(self.gray),
                           raw=files.entry(self.file),record={'sha256':'accepted'})
        self.flow = self.flow_for()

    def flow_for(self,mode='original',stop=lambda:False):
        return e.EditionFlow('Volume',self.rows,mode,Mock(),stop)

    def test_primary_raw_once_duplicates_no_secondary(self):
        # Even two identically scanned pages need only one Original.
        with patch.object(self.flow,'prepare',return_value={1:{}}) as prepare, \
             patch.object(self.flow,'recover'), patch.object(self.flow,'done',return_value={}), \
             patch.object(self.flow,'paint',return_value={1:self.record}) as paint:
            result = e.Edition(self.flow,[2,1],False).execute(False)
        prepare.assert_called_once_with([1])
        paint.assert_called_once_with({1:{}})
        self.assertEqual(list(result['files']),[1,2])
        for i,path in result['files'].items():
            self.assertEqual(path.parent.name,'Original')
            self.assertEqual(path.read_bytes(),self.file.read_bytes())
        self.assertEqual(len(list((self.flow.job/'editions').glob('*.json'))),2)
        self.assertEqual({p.name for p in (self.root/'Result/Volume').iterdir()},{'Original'})

    def test_default_and_coloured_input(self):
        original = self.color.read_bytes()
        result = e.run('Volume',self.rows,[0])
        png = result['files'][0]
        self.assertEqual(png.parent.name,'Original')
        with Image.open(png) as final,Image.open(self.color) as source:
            self.assertEqual(final.size,source.size)
            self.assertEqual(final.tobytes(),source.convert('RGB').tobytes())
        self.assertEqual(self.color.read_bytes(),original)
        self.assertEqual(e.run('Volume',self.rows,[0]),result)
        self.assertEqual(len(list((self.flow.job/'editions').glob('*.json'))),1)

    def test_edited_export_retained_across_repeats(self):
        out = e.run('Volume',self.rows,[0])['files'][0]
        original = out.read_bytes()
        out.write_bytes(b'local Fix edit')
        second = e.run('Volume',self.rows,[0])['files'][0]
        self.assertEqual(second.parents[2].name,'Versions')
        self.assertEqual(out.read_bytes(),b'local Fix edit')
        self.assertEqual(second.read_bytes(),original)
        self.assertEqual(e.run('Volume',self.rows,[0])['files'][0],second)
        self.assertEqual(shelf.existing('Volume',self.rows)[1][0]['original'],second)

    def test_pause_resume_and_preserve_foreign_stop(self):
        self.assertTrue(e.run('Volume',self.rows,[0],stop=lambda:True)['paused'])
        with self.assertRaises(ValueError):
            e.run('Volume',self.rows,[0])
        self.assertFalse(e.run('Volume',self.rows,[0],resume=True)['paused'])
        self.flow.stop.write_text('external')
        with self.assertRaises(ValueError):
            e.run('Volume',self.rows,[0],resume=True)
        self.assertEqual(self.flow.stop.read_text(),'external')

    def test_worker_guards(self):
        for mode,tool in [('original','pure'),('pure','guided_render'),
                          ('consistent','pure'),('consistent','guided_render')]:
            with self.assertRaises(ValueError):
                self.flow_for(mode).run(tool)
        for mode in ('original','consistent','pure'):
            flow = self.flow_for(mode)
            with patch.object(flow,'prepare',side_effect=AssertionError('unexpected preparation')):
                with self.assertRaises(ValueError):
                    e.Edition(flow,[1],mode=='original').execute(False)
            with patch.object(flow,'done',return_value={}):
                with self.assertRaises(ValueError):
                    e.require_ready(flow,{1:{}})

    def test_no_cache_fallback(self):
        flow = self.flow_for('pure')
        scan = flow.job/'scan.png'
        scan.write_bytes(self.gray.read_bytes())
        with patch.object(pure,'recipe',return_value={}):
            with self.assertRaisesRegex(ValueError,'Pure MOSS'):
                pure.paint(flow,{1:dict(scan=files.entry(scan))},True,Mock())

    def test_pure_recovery_requires_full_receipt(self):
        run = self.flow.job/'pure-test'
        run.mkdir()
        incomplete = run/'.partial-1-a'
        incomplete.mkdir()
        (incomplete/'raw.png').write_bytes(b'partial')
        dest = run/'1'
        params = (dest,{},self.gray,'source',[333,395])
        pure.recover(*params)
        self.assertFalse(dest.exists())
        complete = run/'.partial-1-b'
        complete.mkdir()
        (complete/'native.json').write_text('{}')
        with patch.object(pure,'inspect',return_value=self.record) as inspect:
            pure.recover(*params)
            inspect.assert_called_once_with(complete,*params[1:])
        self.assertTrue((dest/'native.json').is_file())
        self.assertEqual((incomplete/'raw.png').read_bytes(),b'partial')

    def test_tamper_size_and_traversal(self):
        ref = files.entry(self.file)
        for name,size in [('a/b',[333,395]),('a',[333,396])]:
            with self.assertRaises(ValueError):
                e.publish('Volume','original',name,ref,size)
        self.file.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            e.publish('Volume','original','page',ref,[333,395])
        self.gray.write_bytes(b'edited original')
        with self.assertRaises(ValueError):
            e.Edition(self.flow,[1],False).save(1,self.record)

    def test_wait_cancel_and_worker_failure(self):
        stop = Mock(side_effect=[False,True])
        flow = self.flow_for(stop=stop)
        with patch.object(e.time,'sleep') as sleep, patch.object(e,'local_gpu_job',side_effect=ValueError):
            with self.assertRaises(e.app.Pause), flow.gpu_slot():
                self.fail('busy')
            sleep.assert_called_once()
        self.flow.initialize(resume=True)
        with self.assertRaisesRegex(ValueError,'worker failure'),self.flow.gpu_slot():
            raise ValueError('worker failure')
        with self.flow.gpu_slot():
            pass

    def test_book_session(self):
        session = shelf.Session()
        key = session.choose('Volume')['key']
        for values in [[-1],[True],[1,1],[9],[],['2']]:
            with self.assertRaises(ValueError):
                session.start(key,'original',values)
        for mode in ('consistent','pure','anime'):
            with self.assertRaises(ValueError):
                session.start(key,mode,[1])
        session.start(key,'original',[0])
        session.worker.join(5)
        self.assertEqual(session.task['phase'],'done')
        self.assertEqual(session.snapshot()['pages'][0]['views'],['original'])
        self.assertEqual(session.image(key,0,'original','full')[0],session.paths[0]['original'].read_bytes())
        session.choose()
        with self.assertRaises(ValueError):
            session.image(key,0,'source','full')
        with self.assertRaises(ValueError):
            session.choose('..')

    def test_local_server(self):
        http,url = shelf.server(shelf.Session())
        self.addCleanup(http.server_close)
        threading.Thread(target=http.serve_forever,daemon=True).start()
        self.addCleanup(http.shutdown)
        origin = url.rsplit('/',2)[0]
        def request(target,host):
            return urllib.request.Request(target,data=b'{}',headers={'Origin':host,'X-Moss':'1'})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url+'state',timeout=5) as res:
            self.assertEqual(json.load(res)['groups'],['Volume'])
        for target,host,code in [(url+'refresh','https://invalid.local',403),
                                 (origin+'/refresh',origin,404)]:
            with self.assertRaises(urllib.error.HTTPError) as err:
                opener.open(request(target,host),timeout=5)
            self.assertEqual(err.exception.code,code)
            err.exception.close()
        with opener.open(request(url+'refresh',origin),timeout=5) as res:
            self.assertEqual(json.load(res)['book'],'Volume')


class RecipeTest(unittest.TestCase):
    def test_mixed_adapters_and_resized_inputs_not_pure(self):
        spec = dict(driver='program',weights={'model':'weights'},implementation='MOSS',
                    seed=7,steps=30,cfg=3,sampler='er_sde',text={'key':'key','sha256':'sha'},loader='loader')
        memory = dict(mode='moss-resident-1',loader='loader',layers=252)
        receipt = dict(manifest='weights',layers=252,memory=memory,
                       **{k:spec[k] for k in ('seed','steps','cfg','sampler','text')})
        info = dict(version=pure.native.FULL_VERSION,code='program',source='scan',
                    size=[333,395],padded=[336,400],padding='edge-right-bottom',
                    weights=spec['weights'],model=spec['implementation'],receipt=receipt,
                    cache={'shape':[1,42,2,525,3072]})
        pure.verify(info,spec,'scan',[333,395])
        for key in ('author','extra_lora','author_strength','loader'):
            bad = copy.deepcopy(info)
            bad['receipt']['memory'][key] = 'not expected'
            with self.assertRaises(ValueError):
                pure.verify(bad,spec,'scan',[333,395])
        with self.assertRaises(ValueError):
            pure.verify(info,spec,'scan',[334,395])


if __name__=='__main__':
    unittest.main()
