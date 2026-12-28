"""Vetoes only. Preserve existing screen blocks and bars, never infer what is behind them."""
from pathlib import Path
import ast
import numpy as np
from . import ink_parts as masks
from .runtime import digest,local
from .cloth_book import ensure

REVISION='3acab0bd97658a9c63fcb4a577eec815e4b38641'
REPOSITORY='kitsumed/yolov11m_seg-2d-censorship-detection'
ARTIFACT='model_fp16_dynamic.onnx'
WEIGHT=('protect-2d-v11m.onnx',45170538,'c58d61183be02522a10ef915c554f85de75f3064017e4904bf3c501809f309b9')
LABELS=('Censor Bar','Pixelation')


class Network:
    variant='protect'

    def __init__(self,root):
        import onnxruntime as rt
        name,size,sha=WEIGHT
        weight=local(root,Path('models')/'illustrated-regions'/name)
        ensure(weight.is_file() and weight.stat().st_size==size and digest(weight)==sha,
               'Проверьте файл модели для защиты перекрытий.')
        opts=rt.SessionOptions()
        opts.intra_op_num_threads=4
        opts.inter_op_num_threads=1
        opts.enable_mem_pattern=False
        self.session=rt.InferenceSession(str(weight),opts,providers=['CPUExecutionProvider'])
        meta=self.session.get_modelmeta().custom_metadata_map
        ensure(meta['task']=='segment' and ast.literal_eval(meta['names'])==dict(enumerate(LABELS)),
               'Другие классы у модели защиты.')
        self.input,=self.session.get_inputs()

    def __call__(self,image,side=640):
        batch,frame=masks.view(image,side)
        prediction,prototype=self.session.run(None,{self.input.name:batch})
        ensure(prediction.shape[:2]==(1,38),'Другая схема модели защиты.')
        # Use the same native-coordinate projection. Zero score slots cannot win NMS.
        padded=np.zeros((1,43,prediction.shape[-1]),np.float32)
        padded[:,:6]=prediction[:,:6]
        padded[:,11:]=prediction[:,6:]
        return masks.decode(padded,prototype,frame)
