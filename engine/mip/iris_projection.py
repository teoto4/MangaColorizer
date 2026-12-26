"""Private geometry-only iris profile for the frozen DINOv2 backbone.

No training images, identity labels, embeddings or colours are serialized.
The inference side runs on both local Python distributions without OpenCV.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import struct
import uuid

import numpy as np
from PIL import Image

from . import surface_learning as sl
from .runtime import encode, local


VERSION = 'ocular-readout-1'
MAGIC = b'MKIRIS01'
STORE = sl.STORE/'eyes'
BOUNDS = 64
SIZE = 24
FACE = (32,44)
ZOOM = (34,56)
BLOCKS = {'face32':2,'face44':2,'iris34':3,'iris56':3,'eye56':3}
SHAPE = sum(BLOCKS.values())*768*4
META_LIMIT = 4096


def protocol():
    return dict(version=VERSION,model='base',layers=[9,11],detail=[6,9,11],
                grids=list(FACE),window=list(ZOOM),size=SIZE,
                precision='f16',readout='f32',labels='visible-centres-iris-aperture')


def signature(s):
    if not isinstance(s,str) or not re.fullmatch('[a-f0-9]{64}',s):
        raise ValueError('Некорректная контрольная сумма профиля глаз')
    return s


def serialize(weights,corpus,encoders):
    if set(weights)!=set(BLOCKS):
        raise ValueError('Неполный набор слоёв')
    data = []
    for key,n in BLOCKS.items():
        a = np.asarray(weights[key],dtype='<f4')
        if a.shape!=(n,768) or not np.isfinite(a).all() or np.max(np.abs(a))>100:
            raise ValueError('Недопустимый слой ' + key)
        data.append(a.tobytes())
    payload = b''.join(data)
    descriptor = dict(protocol=protocol(),encoders=signature(encoders),corpus=signature(corpus),
                      sha256=hashlib.sha256(payload).hexdigest())
    meta = encode(descriptor).encode()
    return MAGIC + struct.pack('<I',len(meta)) + meta + payload


def deserialize(blob,encoders):
    if (not isinstance(blob,bytes) or not blob.startswith(MAGIC)
            or not 12+SHAPE<len(blob)<=12+SHAPE+META_LIMIT):
        raise ValueError('Неверный формат профиля глаз')
    n, = struct.unpack('<I',blob[8:12])
    if not 0<n<=META_LIMIT or len(blob)!=12+n+SHAPE:
        raise ValueError('Некорректная длина профиля глаз')
    meta = json.loads(blob[12:12+n].decode('utf8'))
    if not isinstance(meta,dict):
        raise ValueError('Некорректная версия профиля глаз')
    pos = 12+n
    out = {}
    for key,count in BLOCKS.items():
        out[key] = np.frombuffer(blob,'<f4',count*768,pos).reshape(count,768)
        pos += count*768*4
    if serialize(out,meta.get('corpus'),encoders)!=blob:
        raise ValueError('Несовместимый профиль или повреждённые данные')
    return out,meta


def version_path(root,revision):
    return local(root,STORE/(signature(revision)+'.mkiris'))


def read_version(root,revision,encoders):
    path = version_path(root,revision)
    if path.stat().st_size>SHAPE+12+META_LIMIT:
        raise ValueError('Профиль глаз превышает предел размера')
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest()!=revision:
        raise ValueError('Профиль глаз изменился')
    return deserialize(blob,encoders)


def active(root):
    p = local(root,STORE/'current.json')
    if not p.exists():
        return None
    if p.stat().st_size>256:
        raise ValueError('Слишком длинная ссылка на профиль глаз')
    choice = json.loads(p.read_bytes())
    if not isinstance(choice,dict) or set(choice)!={'revision'}:
        raise ValueError('Повреждена ссылка на профиль глаз')
    return signature(choice['revision'])


def install(root,blob,encoders,*,activate=False):
    """Import an immutable binary. Publish the optional selector last."""
    deserialize(blob,encoders)
    revision = hashlib.sha256(blob).hexdigest()
    p = version_path(root,revision)
    p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        with p.open('xb') as f:
            f.write(blob)
    read_version(root,revision,encoders)
    if activate:
        marker = local(root,STORE/(uuid.uuid4().hex+'.tmp'))
        with marker.open('x',encoding='utf8') as f:
            f.write(encode(dict(revision=revision)))
        marker.replace(local(root,STORE/'current.json'))
    return revision


def face_box(rect,w,h):
    if not isinstance(rect,(tuple,list)) or len(rect)!=4 or not all(type(v) is int for v in rect):
        raise ValueError('Некорректные координаты лица')
    x,y,r,b = rect
    if not (0<=x<r<=w and 0<=y<b<=h):
        raise ValueError('Координаты лица за пределами страницы')
    span = max(r-x,b-y)
    if span<54 or span>4096:
        return None
    cx,cy = (x+r)/2,(y+b)/2
    return [round(cx-span*.58),round(cy-span*.58),round(cx+span*.58),round(cy+span*.58)]


def detail_box(x,y,side,width,height):
    return tuple(round(v*s/200) for v,s in zip((x-side/2,y-side/2,x+side/2,y+side/2),
                                                 (width,height,width,height)))


def normalized(picture,side):
    im = picture.resize((side*14,side*14),Image.Resampling.BICUBIC)
    x = np.asarray(im.convert('RGB'),dtype='f')/255.
    x = (x-[.485,.456,.406])/[.229,.224,.225]
    return np.ascontiguousarray(x.transpose(2,0,1)[None],dtype='f')


def readout(features,profile):
    if (features.ndim!=4 or features.shape[1]!=features.shape[2]
            or features.shape[0]!=len(profile) or features.shape[-1]!=768):
        raise ValueError('Несовместимая сетка признаков')
    values = np.einsum('lhwc,lc->lhw',features.astype('f'),profile).mean(0)
    if not np.isfinite(values).all():
        raise ValueError('Недопустимые значения признаков глаза')
    return values


@lru_cache(maxsize=2)
def _cubic(side):
    # Half-pixel bicubic interpolation, clamped horizontally and vertically.
    q = (np.arange(200,dtype='f')+.5)*(side/200.)-.5
    i = np.floor(q).astype(np.int32)
    u = q-i.astype('f')
    a = -.75
    x = u+1
    k0 = ((a*x-5*a)*x+8*a)*x-4*a
    k1 = ((a+2)*u-(a+3))*u*u+1
    v = 1-u
    k2 = ((a+2)*v-(a+3))*v*v+1
    k3 = 1-k0-k1-k2
    return (np.clip(i[:,None]+np.arange(-1,3),0,side-1),
            np.stack((k0,k1,k2,k3),axis=1).astype('f'))


def resize(field):
    side = field.shape[0]
    if field.shape!=(side,side) or side not in FACE:
        raise ValueError('Некорректная сетка лица')
    indices,basis = _cubic(side)
    cols = (field[:,indices]*basis[None]).sum(2)
    return (cols[indices,:]*basis[:,:,None]).sum(1)


def _smooth(x):
    k = np.exp(-(np.arange(-8,9,dtype='f')**2)/8)
    k /= k.sum()
    for _ in range(2):
        a = np.pad(x,((0,0),(8,8)),mode='reflect')
        out = np.zeros_like(x)
        for i,v in enumerate(k):
            out += v*a[:,i:i+200]
        x = out.T
    return x


def centres(first,second):
    """Select at most two distinct peaks. Detector output is not permission to edit."""
    field = _smooth((resize(first)+resize(second))*.5)
    high = field.copy()
    for _ in range(2):
        a = np.pad(high,((0,0),(6,6)),mode='edge')
        high = np.maximum.reduce([a[:,i:i+200] for i in range(13)]).T
    good = (field>=high-1e-6)&(field>.11)
    idx = np.flatnonzero(good)
    idx = idx[np.argsort(-field.ravel()[idx],kind='stable')[:12]]
    result = []
    for p in idx:
        y,x = divmod(int(p),200)
        if min(x,y,199-x,199-y)<7 or any(np.hypot(x-a,y-b)<18 for a,b,_ in result):
            continue
        score = float(field[y,x])
        patch = field[y-7:y+8,x-7:x+8]
        weights = np.maximum(0,patch-score*.5)
        v,u = np.mgrid[y-7:y+8,x-7:x+8]
        cx = float(np.sum(weights*u)/weights.sum())
        cy = float(np.sum(weights*v)/weights.sum())
        result.append((cx,cy,score))
        if len(result)==2:
            break
    return [(x,y,s) for x,y,s in result if 15<x<185 and 10<y<185 and s>=.18]


def locate(gray,weights,extract):
    """Work solely from a greyscale face crop. No personal guidance or colour."""
    if gray.mode!='L':
        raise ValueError('Ожидается исходная яркость')
    view = [readout(extract(normalized(gray,side),side,(9,11)),weights['face'+str(side)]) for side in FACE]
    for x,y,peak in centres(*view):
        maps = []
        for side in ZOOM:
            rect = detail_box(x,y,side,*gray.size)
            detail = gray.crop(rect)
            features = extract(normalized(detail,SIZE),SIZE,(6,9,11))
            maps.append(readout(features,weights['iris'+str(side)]))
            if side==56:
                maps.append(readout(features,weights['eye56']))
        yield dict(x=x,y=y,peak=peak),np.stack(maps).astype('<f4')


def validate(samples):
    if not isinstance(samples,list) or not 1<=len(samples)<=BOUNDS:
        raise ValueError('Некорректный набор страниц для поиска глаз')
    count = 0
    for sample in samples:
        if not isinstance(sample,dict) or set(sample)!={'file','sha256','size','faces'}:
            raise ValueError('Неверные поля кадра')
        signature(sample['sha256'])
        w,h = sample['size']
        if (type(w) is not int or type(h) is not int or min(w,h)<48 or w*h>24000000
                or not isinstance(sample['faces'],list) or not sample['faces']):
            raise ValueError('Неверный формат кадра')
        count += len(sample['faces'])
        if count>BOUNDS:
            raise ValueError('Слишком много лиц')
        seen = set()
        for row in sample['faces']:
            if (not isinstance(row,dict) or set(row)!={'id','face'}
                    or not isinstance(row['id'],str) or not 1<=len(row['id'])<=128
                    or row['id'] in seen or face_box(row['face'],w,h) is None):
                raise ValueError('Неверная или повторяющаяся запись лица')
            seen.add(row['id'])
    return count
