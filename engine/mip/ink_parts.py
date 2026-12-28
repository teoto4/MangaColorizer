"""Local illustrated-region proposals. Only the two pinned ONNX exports are accepted.

These masks are observations, never a request to draw or reconstruct an object.
The caller supplies a drawing or an existing MOSS rendering in the original grid.
"""
import ast
from dataclasses import dataclass
import hashlib
from pathlib import Path
import cv2
import numpy as np
from .runtime import digest,local
from .cloth_book import ensure

VERSION='illustrated-regions-1'
REPOSITORY='01miku/anime-nsfw-segm-yolo26'
REVISION='1697d5d1827b6a818b350b44bf3ec27f08837a2a'
WEIGHTS={
    'xl':('nsfw-anime-xl-x1280.onnx',126350117,'92046f77852b3e3d3a3ddf74575dd9d11f79f832af8d2d3e7eac186ba379194a'),
    'medium':('nsfw-anime-medium-x1280.onnx',47600269,'a12ac5532e93be9dfeb96a77fc3f3647791335c9df0de9a18fcd503f7877a828'),
}
NAMES=('anus','nipple','penis','vagina','female face','male face','pubic hair')


def path(root,variant):
    name,size,sha=WEIGHTS[variant]
    target=local(root,Path('models')/'illustrated-regions'/name)
    ensure(target.is_file() and target.stat().st_size==size and digest(target)==sha,
           'Проверьте весовые файлы локального детектора для рисунков.')
    return target


def pixels_key(array):
    raw=np.ascontiguousarray(array)
    return hashlib.sha256(str(raw.shape).encode()+b':'+raw.tobytes()).hexdigest()


@dataclass
class Detection:
    category:int
    score:float
    box:tuple
    probability:np.ndarray

    @property
    def support(self):
        return self.probability>=128

    @property
    def region(self):
        l,t,r,b=self.box
        return np.s_[t:b,l:r]

    def full(self,shape):
        result=np.zeros(shape,dtype=np.uint8)
        result[self.region]=self.probability
        return result


def view(image,side):
    """Letterbox only the recogniser. The scale of each axis is recorded after rounding."""
    ensure(image.dtype==np.uint8 and image.ndim in (2,3) and
           (image.ndim==2 or image.shape[2]==3) and min(image.shape[:2])>=32
           and side in (640,960,1280,1536),'Неверный размер изображения детектора.')
    h,w=image.shape[:2]
    s=side/max(h,w)
    a,b=round(w*s),round(h*s)
    ensure(min(a,b)>0,'Пустая сторона при распознавании.')
    x,y=(side-a)//2,(side-b)//2
    source=cv2.resize(image,(a,b),interpolation=cv2.INTER_LINEAR)
    canvas=np.full((side,side,3),114,dtype=np.uint8)
    canvas[y:y+b,x:x+a]=source[...,None] if source.ndim==2 else source
    batch=np.ascontiguousarray(canvas.transpose(2,0,1)[None],dtype='f')
    batch*=1./255
    return batch,(x,y,a,b,w,h)


def decode(boxes,prototypes,frame,minimum=.12):
    x,y,a,b,w,h=frame
    ensure(boxes.ndim==3 and boxes.shape[:2]==(1,43) and prototypes.ndim==4 and
           prototypes.shape[:2]==(1,32) and prototypes.shape[2]==prototypes.shape[3]
           and np.isfinite(boxes).all() and np.isfinite(prototypes).all(),
           'Неожиданный формат детектора.')
    side=prototypes.shape[2]*4
    ensure(max(a,b)==side,'Маски другой геометрии.')
    data=boxes[0].T
    scores=data[:,4:11].max(1)
    classes=data[:,4:11].argmax(1)
    index=np.flatnonzero(scores>minimum)
    if not len(index):
        return []
    coords=data[index,:4].copy()
    coords[:,:2]-=coords[:,2:]*.5
    use=cv2.dnn.NMSBoxesBatched(coords.tolist(),scores[index].tolist(),classes[index].tolist(),
                                minimum,.53,top_k=1600)
    if not len(use):
        return []
    results=[]
    for i in np.asarray(use).ravel()[:96]:
        j=index[i]
        u,v,d,e=map(float,coords[i])
        left=max(0,int(np.floor((u-x)*w/a)))
        right=min(w,int(np.ceil((u+d-x)*w/a)))
        top=max(0,int(np.floor((v-y)*h/b)))
        bottom=min(h,int(np.ceil((v+e-y)*h/b)))
        if min(right-left,bottom-top)<3:
            continue
        proto=prototypes[0]
        field=(data[j,11:]@proto.reshape(32,-1)).reshape(proto.shape[1:])
        # Map native pixel centres directly into the prototype, avoiding a rounded intermediate crop.
        xx=((np.arange(left,right,dtype='f')+.5)*(a/w)+x)*.25-.5
        yy=((np.arange(top,bottom,dtype='f')+.5)*(b/h)+y)*.25-.5
        field=cv2.remap(field,*np.meshgrid(xx,yy),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        prob=np.uint8(np.rint(255./(1.+np.exp(np.clip(-field,-18,18)))))
        if np.count_nonzero(prob>=128)>=9:
            results.append(Detection(int(classes[j]),round(float(scores[j]),6),(left,top,right,bottom),prob))
    return results


class Network:
    def __init__(self,root,variant):
        import onnxruntime as rt
        self.variant=variant
        options=rt.SessionOptions()
        options.intra_op_num_threads=5
        options.inter_op_num_threads=1
        options.enable_mem_pattern=False
        options.log_severity_level=3
        self.session=rt.InferenceSession(str(path(root,variant)),options,providers=['CPUExecutionProvider'])
        info=self.session.get_modelmeta().custom_metadata_map
        ensure(info.get('task')=='segment' and ast.literal_eval(info['names'])==dict(enumerate(NAMES))
               and info['end2end']=='False','Другие классы или схема распознавания.')
        self.input,=self.session.get_inputs()

    def __call__(self,image,side=1280):
        batch,frame=view(image,side)
        prediction,prototype=self.session.run(None,{self.input.name:batch})
        return decode(prediction,prototype,frame)
