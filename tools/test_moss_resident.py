"""No GPU, real files or Comfy imports needed to test memory policy and retry."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, MagicMock
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import moss_resident as mr, moss_color as mc


class EncoderTests(unittest.TestCase):
    def setUp(self):
        self.comfy,self.torch = MagicMock(),MagicMock()
        self.device = self.comfy.model_management.get_torch_device.return_value
        self.device.type = 'cuda'
        self.torch.is_inference_mode_enabled.return_value = True
        self.torch.cuda.mem_get_info.return_value = (mr.MIN_FREE,16*1024**3)

    def test_second_text_refuses_low_memory_or_training(self):
        with patch.object(mr,'_load_encoder') as pin:
            self.torch.cuda.mem_get_info.return_value = (mr.MIN_FREE-1,16*1024**3)
            with self.assertRaises(RuntimeError):
                mr.second_encoder(self.comfy,self.torch,'weights')
            self.torch.is_inference_mode_enabled.return_value = False
            self.torch.cuda.mem_get_info.return_value = (mr.MIN_FREE,16*1024**3)
            with self.assertRaises(RuntimeError):
                mr.second_encoder(self.comfy,self.torch,'weights')
            pin.assert_not_called()
            self.comfy.sd.load_clip.assert_not_called()

    def test_release_switch(self):
        with patch.object(mr,'_load_encoder') as pin:
            with patch.dict('os.environ',{'MANGA_MOSS_STREAM_TEXT':'0'}):
                model,mode = mr.second_encoder(self.comfy,self.torch,'weights')
                self.assertEqual(mode,'managed')
                pin.assert_not_called()
                self.assertIs(model,self.comfy.sd.load_clip.return_value)
            with patch.dict('os.environ',{'MANGA_MOSS_STREAM_TEXT':'1'}):
                model,mode = mr.second_encoder(self.comfy,self.torch,'weights')
                self.assertEqual(mode,'moss-encoder-1')
                pin.assert_called_once_with(self.comfy,Path('weights'),self.device)
                self.assertIs(model,pin.return_value)

    def test_changed_text_weights_never_load(self):
        package = MagicMock()
        with patch.dict(sys.modules,{'safetensors':package}),patch.object(mr,'digest',return_value='old'):
            with self.assertRaises(ValueError):
                mr._load_encoder(self.comfy,Path('weights'),self.device)
            package.safe_open.assert_not_called()

    def test_quants_stay_on_host_only(self):
        package = MagicMock()
        f = package.safe_open.return_value.__enter__.return_value
        f.metadata.return_value = {'format':'pt'}
        f.offset_keys.return_value = [f'{i}.comfy_quant' for i in range(317)]+[f'{i}.weight' for i in range(1092)]
        marker,weight = MagicMock(),MagicMock()
        f.get_tensor.side_effect = lambda name: marker if name.endswith('.comfy_quant') else weight
        def convert(sd,model_prefix,metadata):
            self.assertIs(sd['6.comfy_quant'],marker)
            self.assertIs(sd['8.weight'],weight.to.return_value)
            return sd,metadata
        self.comfy.utils.convert_old_quants.side_effect = convert
        with patch.dict(sys.modules,{'safetensors':package}),patch.object(mr,'digest',return_value=mr.ENCODER):
            self.assertIs(mr._load_encoder(self.comfy,Path('weights'),self.device),
                          self.comfy.sd.load_text_encoder_state_dicts.return_value)
            self.assertEqual(weight.to.call_count,1092)
            marker.to.assert_not_called()
            f.offset_keys.return_value = ['a.weight']
            with self.assertRaises(ValueError):
                mr._load_encoder(self.comfy,Path('weights'),self.device)


class Tensor:
    device = 'cuda'
    dtype = 'mock'
    shape = (1,9)

    def __init__(self,id):
        self.id = id

    def detach(self):
        return self

    def clone(self):
        return Tensor(self.id)

    def numel(self):
        return 9

    def element_size(self):
        return 2


class Runtime:
    @staticmethod
    def equal(a,b):
        return a.id==b.id

    @staticmethod
    def is_inference_mode_enabled():
        return True


class Block:
    def preprocess_refs(self,latents,*unused,**kwargs):
        return Tensor(latents[0].id)


class Shared(unittest.TestCase):
    def test_one_page_lifetime_and_equal_contents(self):
        dit = Block()
        with mr.shared_reference(dit,Runtime,enabled=True) as info:
            a = Tensor(1)
            first = dit.preprocess_refs([a])
            self.assertIs(first,dit.preprocess_refs([Tensor(1)]))
            a.id = 2
            self.assertIsNot(first,dit.preprocess_refs([a]))
        self.assertEqual((info['calls'],info['hits'],info['bytes_saved']),(3,1,18))
        self.assertNotIn('preprocess_refs',vars(dit))
        with mr.shared_reference(dit,Runtime,enabled=True):
            self.assertIsNot(first,dit.preprocess_refs([Tensor(1)]))

    def test_skip_options_several_and_non_resident(self):
        dit = Block()
        x = Tensor(1)
        with mr.shared_reference(dit,Runtime,enabled=True) as info:
            first = dit.preprocess_refs([x])
            for args,kwargs in [(([x,x],),{}),(([x],{}),{}),(([x],),dict(transformer_options={}))]:
                self.assertIsNot(first,dit.preprocess_refs(*args,**kwargs))
        self.assertEqual(info['hits'],0)
        with mr.shared_reference(dit,Runtime,enabled=False) as info:
            self.assertIsNot(dit.preprocess_refs([x]),dit.preprocess_refs([x]))
        self.assertEqual(info['calls'],0)

    def test_restore_even_after_interruption(self):
        dit = Block()
        def override(ref):
            raise InterruptedError()
        dit.preprocess_refs = override
        with self.assertRaises(InterruptedError):
            with mr.shared_reference(dit,Runtime,enabled=True):
                dit.preprocess_refs([Tensor(2)])
        self.assertIs(dit.preprocess_refs,override)


class Weights(unittest.TestCase):
    def test_limit_to_one_pinned_donor(self):
        names = dict(moss='moss_image_base_bf16.safetensors',mosslora='MOSS_MangaColorist_v1.safetensors')
        self.assertTrue(mr.eligible(names,14*2**30,1))
        self.assertFalse(mr.eligible(names,14*2**30-1,1))
        self.assertFalse(mr.eligible(names,16*2**30,2))
        self.assertFalse(mr.eligible(dict(names,mosslora='other'),16*2**30,1))

    def test_all_adapter_slices_are_required(self):
        applied = list(range(126))
        ids = ['v'+str(i) for i in applied]
        split = ['q'+str(i) for i in range(42)]
        entries = ids + [(name,(0,pos,4)) for name in split for pos in (0,4,8)]
        blocks = {k:[1] for k in ids}
        blocks.update({k:[1,2,3] for k in split})
        self.assertEqual(len(mr.targets(entries,blocks)),168)
        with self.assertRaises(ValueError):
            mr.targets(entries[1:],blocks)
        blocks[split[1]].pop()
        with self.assertRaises(ValueError):
            mr.targets(entries,blocks)

    def simulate(self,folder,codes,*,resident=True):
        children = []
        for rc in codes:
            proc = MagicMock()
            proc.__enter__.return_value = proc
            proc.poll.return_value = rc
            proc.returncode = rc
            children.append(proc)
        with patch.object(mc.subprocess,'Popen',side_effect=children) as call:
            mc.run(ROOT,folder,lambda:False,resident=resident)
        return [v.args[0] for v in call.call_args_list]

    def test_retry_oom_in_new_process(self):
        with tempfile.TemporaryDirectory() as f:
            a,b = self.simulate(Path(f),[75,0])
            self.assertEqual(a[:-1],b)
            self.assertEqual(a[-1],'--resident')
            self.assertEqual(len(list(Path(f).glob('*.log'))),2)

    def test_no_retry_after_raw_or_other_error(self):
        for rc,prior,resident in ((75,True,True),(1,False,True),(75,False,False)):
            with self.subTest(rc=rc,prior=prior,resident=resident), tempfile.TemporaryDirectory() as f:
                if prior:
                    (Path(f)/'raw.png').write_bytes(b'preserve')
                with self.assertRaises(RuntimeError):
                    self.simulate(Path(f),[rc],resident=resident)
                if prior:
                    self.assertEqual((Path(f)/'raw.png').read_bytes(),b'preserve')


if __name__=='__main__':
    unittest.main()
