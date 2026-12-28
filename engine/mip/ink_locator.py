"""Independent, class-aware verifier for drawings. Boxes have no pixel authority."""
import ast
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from . import ink_parts as masks
from .runtime import digest,local
from .cloth_book import ensure

VERSION='illustrated-locator-1'
REPOSITORY='deepghs/anime_censor_detection'
REVISION='0cf62fd6b28213b40ae0c0055f92e7ae6a96bdc2'
ARTIFACT='censor_detect_v1.0_s/model.onnx'
WEIGHT=('deepghs-v1.0-s.onnx',44586353,'2c2524824d7d320c5619a0a73702a2e2186f619067c823d211e94f7cfe489cba')
NAMES=('nipple_f','penis','pussy')
THRESHOLD=.238


@dataclass(frozen=True)
class Witness:
    category:int
    score:float
    box:tuple


def decode(values,frame,minimum=.10):
    x,y,a,b,w,h=frame
    ensure(values.ndim==3 and values.shape[:2]==(1,7) and np.isfinite(values).all(),
           'Неожиданная схема независимого детектора.')
    observations=values[0].T
    scores=observations[:,4:].max(1)
    classes=observations[:,4:].argmax(1)
    keep=np.flatnonzero(scores>minimum)
    if not len(keep):
        return []
    rects=observations[keep,:4].copy()
    rects[:,:2]-=.5*rects[:,2:]
    use=cv2.dnn.NMSBoxesBatched(rects.tolist(),scores[keep].tolist(),classes[keep].tolist(),
                                minimum,.52,top_k=1600)
    result=[]
    for row in np.asarray(use).ravel()[:96]:
        j=keep[row]
        u,v,d,e=map(float,rects[row])
        box=(max(0,int(np.floor((u-x)*w/a))),max(0,int(np.floor((v-y)*h/b))),
             min(w,int(np.ceil((u+d-x)*w/a))),min(h,int(np.ceil((v+e-y)*h/b))))
        if min(box[2]-box[0],box[3]-box[1])>=3:
            # Convert to the mask catalogue. In particular 0 here is not 0 there.
            result.append(Witness(int(classes[j])+1,round(float(scores[j]),6),box))
    return result


class Network:
    def __init__(self,root):
        import onnxruntime as rt
        name,size,sha=WEIGHT
        weight=local(root,Path('models')/'illustrated-regions'/name)
        ensure(weight.is_file() and weight.stat().st_size==size and digest(weight)==sha,
               'Проверьте весовые файлы независимого детектора для рисунков.')
        opts=rt.SessionOptions()
        opts.intra_op_num_threads=4
        opts.inter_op_num_threads=1
        opts.enable_mem_pattern=False
        self.session=rt.InferenceSession(str(weight),opts,providers=['CPUExecutionProvider'])
        meta=self.session.get_modelmeta().custom_metadata_map
        ensure(ast.literal_eval(meta['names'])==dict(enumerate(NAMES)),'Другие классы у детектора.')
        self.input,=self.session.get_inputs()

    def __call__(self,image,side=960):
        batch,frame=masks.view(image,side)
        values,=self.session.run(None,{self.input.name:batch})
        return decode(values,frame)
