"""One CPU pass over an unmodified gray scan, never the predicted colours.

The ONNX export supplies three RTMDet heads. Each selected centre describes
a small dynamic network over the shared prototype map and relative positions.
The result is evidence for one visible silhouette, independent of identity.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from .runtime import digest, local

VERSION = 'rtmdet-gray-1'
SIZE = 640
GRID = (544, 384)  # Normalized evidence coordinates, not model input geometry.


def weights(root, cache):
    spec = json.loads((root/'Config/figure-weights.json').read_text('utf-8-sig'))['rtmdet']
    path = local(root/'models/figures', Path(spec['name']))
    stat = path.stat()
    key = ('figure', str(path), stat.st_size, stat.st_mtime_ns, spec['bytes'], spec['sha256'])
    if key not in cache:
        if stat.st_size != spec['bytes'] or digest(path) != spec['sha256']:
            raise ValueError('Figure detector weights differ from the pinned pack')
        cache[key] = True
    return path, spec['sha256']


def _input(gray):
    if gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
        raise ValueError('Expected an 8-bit original scan')
    h,w = gray.shape
    scale = SIZE/max(h,w)
    tw,th = max(1,round(scale*w)),max(1,round(scale*h))
    x,y = (SIZE-tw)//2,(SIZE-th)//2
    canvas = np.full((SIZE,SIZE,3),114,dtype='f')
    scan = cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
    canvas[y:y+th,x:x+tw] = cv2.resize(scan,(tw,th),interpolation=cv2.INTER_AREA)
    canvas = (canvas-np.float32([123.675,116.28,103.53]))/np.float32([58.395,57.12,57.375])
    return canvas.transpose(2,0,1)[None].copy(),(x,y,tw,th,scale)


def _tensor(output, name, size):
    a = output[name]
    if a.shape != size or not np.isfinite(a).all():
        raise ValueError('Unexpected instance head '+name)
    return a[0]


def _candidates(output):
    boxes,items,scores = [],[],[]
    for stride in (8,16,32):
        n = SIZE//stride
        suffix = '.stride'+str(stride)
        scores0 = _tensor(output,'scores'+suffix,(1,1,n,n))[0]
        distances = _tensor(output,'bboxes'+suffix,(1,4,n,n))
        filters = _tensor(output,'coeffs'+suffix,(1,169,n,n))
        for y,x in zip(*np.where(scores0 > -2.25)):
            l,t,r,b = distances[:,y,x]
            if r+l<8 or b+t<8:
                continue
            boxes.append([float(v) for v in (x*stride-l,y*stride-t,l+r,t+b)])
            scores.append(float(1./(1+np.exp(-scores0[y,x]))))
            items.append((x*stride,y*stride,stride,filters[:,y,x]))
    for i in list(cv2.dnn.NMSBoxes(boxes,scores,.10,.65))[:24]:
        if scores[i]>=.39:
            yield boxes[i],scores[i],items[i]


def _field(feature, item):
    x,y,stride,coeff = item
    gy,gx = np.mgrid[:80,:80].reshape(2,-1)*8
    offsets = np.float32([(x-gx)/(stride*8),(y-gy)/(stride*8)])
    hidden = np.vstack([offsets,feature])
    params = np.split(coeff,[80,144,152,160,168])
    for layer,width in enumerate((8,8,1)):
        hidden = params[layer].reshape(width,-1)@hidden + params[layer+3][:,None]
        if layer<2:
            np.maximum(hidden,0,out=hidden)
    return hidden.reshape(80,80)


def decode(shape, transform, output):
    h,w = shape
    x,y,tw,th,k = transform
    feature = _tensor(output,'mask_proto',(1,8,80,80)).reshape(8,-1)
    result = []
    for (l,t,a,b),score,item in _candidates(output):
        box = [max(0,round((l-x)/k)),max(0,round((t-y)/k)),
               min(w,round((l+a-x)/k)),min(h,round((t+b-y)/k))]
        if min(box[2]-box[0],box[3]-box[1])<10:
            continue
        plane = cv2.resize(_field(feature,item),(SIZE,SIZE))[y:y+th,x:x+tw]
        field = cv2.resize(cv2.resize(plane,(w,h)),GRID[::-1])
        if not np.isfinite(field).all():
            raise ValueError('Invalid figure logits')
        # Bound peak memory and reproduce the precision of saved evidence.
        result.append((box,score,field.clip(-65504,65504).astype('float16')))
    return result


def detect(root, gray, cache):
    import onnxruntime as rt
    path,sha = weights(root,cache)
    options = rt.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    session = rt.InferenceSession(str(path),options,providers=['CPUExecutionProvider'])
    x,transform = _input(gray)
    output = dict(zip([a.name for a in session.get_outputs()],session.run(None,{'input':x})))
    del session
    return decode(gray.shape,transform,output),dict(version=VERSION,sha256=sha,provider='cpu')
