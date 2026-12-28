"""Replay must never substitute a visually similar file or an edited final for a MOSS sample."""
from pathlib import Path
import tempfile
import unittest
import sys
import copy
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip import cloth_reuse as reuse
from mip.runtime import digest
from moss_author_set import write
import moss_book_reuse as replay


def call(script=reuse.EARLIER):
    return dict(schema='moss-guided-native-1',proof=dict(sha256='adapter',step=9),capture=True,
                guide='archived',code='backbone',driver='worker',strength=1.,engine='moss',
                script=script[0],contracts=script[1])


class Reuse(unittest.TestCase):
    def setUp(self):
        cache=tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.root=Path(cache.name)
        self.before=call()
        self.after=dict(call(reuse.PORTABLE),guide='today')

    def test_exact_or_audited_predecessor(self):
        reuse.validate_setup(self.before,self.after)
        reuse.validate_setup(self.after,self.after)
        for key in ('script','contracts','code','driver','strength','proof','capture','engine'):
            with self.assertRaises(ValueError,msg=key):
                reuse.validate_setup(self.before,dict(self.after,**{key:'other'}))
        with self.assertRaises(ValueError):
            reuse.validate_setup(self.before,dict(self.after,regions='new'))
        with self.assertRaises(ValueError):
            reuse.validate_setup(self.before,dict(self.after,palette={'rate':.74}))

    def test_wrong_guide_source_or_mask(self):
        card=dict(source=dict(file='input/a/file.png',sha256='original'),scan=dict(sha256='scan'),
                   hint=dict(sha256='painting'),mask=dict(sha256='owners'))
        params=dict(colours={'left':[5,8]},study=dict(sha256='dataset'),train=['author'])
        control=dict(mask='constraint',targets=[dict(ab=[-7,1],pixels=4893,track=1)])
        old=reuse.request(self.before,card,params,control)
        current=reuse.request(self.after,card,params,control)
        reuse.validate_request(old,current)
        for key in current:
            with self.assertRaises(ValueError,msg=key):
                reuse.validate_request(old,dict(current,**{key:'other'}))
        updated=copy.deepcopy(current)
        updated['targets']['targets'][0]['ab'][1]=8
        with self.assertRaises(ValueError):
            reuse.validate_request(old,updated)
        altered=dict(current,source=dict(current['source'],file='input/b/file.png'))
        with self.assertRaises(ValueError):
            reuse.validate_request(old,altered)

    def test_seed_sampler_prompt_weights_geometry(self):
        n=dict(version=reuse.moss_native.FULL_VERSION,code='engine',model='model',
           source='scan',sha256='raw',weights=dict(model='model'),padding='edge-right-bottom',
           cache=dict(calls=1,hot=4,shape=[1,42,2,10200,3072]),size=[1353,1920],padded=[1360,1920],
           receipt=dict(manifest='model',memory=dict(loader='loader',author_layers=68,author_scale=1.),
                        seed=7,steps=30,cfg=3,sampler='er_sde',layers=252,peak_torch_mib=11000,
                        text=dict(key='boxes',sha256='text')))
        env=dict(native='engine',implementation='model',weights=dict(model='model'),
                 loader='loader',layers=68,text=dict(key='boxes',sha256='text'))
        item=dict(scan='scan',raw='raw',peak=11000,cue=dict(size=n['size'],padded=n['padded']),
                  latent=dict(shape=[1,128,120,85],file='final.safetensors'))
        def validate(state):
            reuse.validate_native(item,state,[1353,1920],env)
        validate(n)
        validate(dict(n,cache=dict(n['cache'],hot=6)))
        for key in ('source','code','sha256','size','model','padded','weights','padding'):
            with self.assertRaises(ValueError,msg=key):
                validate(dict(n,**{key:'different'}))
        for key in ('seed','steps','cfg','sampler','layers','peak_torch_mib'):
            with self.assertRaises(ValueError,msg=key):
                validate(dict(n,receipt=dict(n['receipt'],**{key:8})))
        with self.assertRaises(ValueError):
            validate(dict(n,receipt=dict(n['receipt'],text=dict(key='boxes',sha256='unrelated'))))

    def test_duplicates_and_nonunique_paths(self):
        for d in ['study','alternate']:
            one=self.root/d
            (one/'6').mkdir(parents=True)
            write(one/'setup.json',self.before)
            write(one/'6/native.json',dict(k=6))
            data=[self.root,digest(one/'setup.json'),6,'native.json',digest(one/'6/native.json')]
            if d=='study':
                self.assertEqual(replay.locate(*data),one)
        with self.assertRaises(ValueError):
            replay.locate(*data)

    def test_import_evidence_retains_location_and_cannot_relabel(self):
        binary=self.root/'final.safetensors'
        binary.write_bytes(b'local')
        item=dict(index=7,setup='signature',source='page',raw='image',scan='scan',hint='hint',native='native',
                  latent=dict(sha256=digest(binary)))
        to=dict(index=4,setup='next',guide='local',constraint=None)
        request=dict(adapter=self.before['proof'],source=dict(sha256='page'),scan='scan',hint='hint')
        witness=dict(index=7,receipt='native',source='page',render='signature',adapter='adapter')
        log=dict(entry=item,witness=witness,version=reuse.VERSION,to=to,setup=self.before,
                 target=self.after,request=request)
        file=self.root/'replay.json'
        write(file,log)
        mark=dict(item,**to,replay=digest(file))
        reuse.verify_copy(mark,log,self.root)
        for key in ('index','setup','guide','raw','source','replay'):
            with self.assertRaises(ValueError):
                reuse.verify_copy(dict(mark,**{key:'overwritten'}),log,self.root)
        binary.write_bytes(b'new')
        with self.assertRaises(ValueError):
            reuse.verify_copy(mark,log,self.root)


if __name__=='__main__':
    unittest.main()
