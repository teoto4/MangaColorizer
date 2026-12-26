"""Linear readout for frozen visual encoders. No pickle, no original images in a profile.

Profiles are local hypotheses. They classify points on a scan, not colours, people or
user preferences. All resizing and sampling use the pixel-centre convention.
"""
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import re
import struct
import uuid

import numpy as np

from .runtime import digest, encode, fingerprint, local

SCHEMA = 'surface-readout-1'
REGISTRY = Path('Config/surface-weights.json')
STORE = Path('models/surfaces')
CLASSES = (0, 1, 3, 10)  # other, skin, hair, cloth
CUE_WEIGHTS = (1., .28, .14)  # interiors, near a seam, narrow boundary traces
RIDGE = .78
LANES = (('base', 56, 'draft', (8, 11, 12), .45),
         ('reg', 84, 'draft', (12,), .20),
         ('base', 56, 'scan', (8, 11, 12), .17),
         ('small', 84, 'draft', (8, 11, 12), .18))
WIDTH = {'base':768, 'reg':384, 'small':384}
LIMIT = 4096
MAGIC = b'MIPSRF1\0'
ID = r'[a-f0-9]{64}'


def streams():
    for model, side, view, layers, weight in LANES:
        for index in layers:
            yield f'{model}/{view}/{index}', WIDTH[model], weight / len(layers)


def protocol():
    return fingerprint([SCHEMA, LANES, WIDTH, CLASSES, CUE_WEIGHTS, RIDGE])


def check_marks(marks, height, width):
    if not isinstance(marks, list) or not 1 <= len(marks) <= LIMIT:
        raise ValueError('Ожидается непустой список отметок')
    for row in marks:
        if not isinstance(row, list) or len(row) != 4 or any(type(v) is not int for v in row):
            raise ValueError('Формат отметки [x, y, класс, вид]')
        x, y, cls, group = row
        if not (0 <= x < width and 0 <= y < height and cls in CLASSES and 0 <= group < len(CUE_WEIGHTS)):
            raise ValueError('Недопустимая координата, класс или вид отметки')
    return np.int32(marks)


def sample(field, xy, height, width):
    """Bilinear sample at resolution of original scan. Normalize AFTER interpolation."""
    h, w, _ = field.shape
    pos = (np.asarray(xy, dtype='f')+.5) * np.float32([w/width, h/height])-.5
    i = np.floor(pos).astype('i')
    f = (pos-i).astype('f')
    result = 0.
    for u, v in itertools.product(range(2),repeat=2):
        co = (f[:,0] if u else 1-f[:,0]) * (f[:,1] if v else 1-f[:,1])
        block = field[(i[:,1]+v).clip(0,h-1), (i[:,0]+u).clip(0,w-1)]
        result = result + block.astype('f') * co[:,None]
    return result / np.linalg.norm(result,axis=-1,keepdims=True).clip(1e-6)


def fit(features, truth, groups):
    """Dual ridge is bounded by the number of marks. No dense target is fabricated."""
    n = len(truth)
    labels = np.asarray(truth)
    groups = np.asarray(groups)
    if not (4 <= n <= LIMIT and labels.shape == groups.shape == (n,) and set(labels) == set(CLASSES)):
        raise ValueError('Для профиля нужны все четыре класса и не более 4096 отметок')
    if groups.dtype.kind not in 'ui' or groups.min() < 0 or groups.max() >= len(CUE_WEIGHTS):
        raise ValueError('Недопустимый вид отметки')
    kernel = np.zeros((n,n),dtype='f')
    for key, width, gain in streams():
        v = features[key]
        if v.shape != (n,width) or v.dtype != np.float32 or not np.isfinite(v).all():
            raise ValueError('Недопустимые признаки ' + key)
        kernel += gain * (v @ v.T)
    kernel.ravel()[::n+1] += RIDGE / np.float32(CUE_WEIGHTS)[groups]
    target = (labels[:,None] == np.int32(CLASSES)).astype('f') - .25
    dual = np.linalg.solve(kernel,target)
    return {k:gain*(features[k].T @ dual) for k,_,gain in streams()}


def model_files(root, cache=None):
    """Verify all bytes once per process. No model-hub fallback."""
    cache = {} if cache is None else cache
    registry = json.loads((root/REGISTRY).read_text('utf-8-sig'))
    expected = {(model,name) for model in WIDTH for name in ('config.json','model.safetensors')}
    if len(registry) != len(expected) or {(v['folder'],v['name']) for v in registry.values()} != expected:
        raise ValueError('Неполный реестр признаков материала')
    files = {}
    for entry in registry.values():
        sub = entry['folder'] + '/' + entry['name']
        path = local(root,STORE/sub)
        info = path.stat()
        key = (str(path),info.st_size,info.st_mtime_ns,entry['sha256'])
        if key not in cache:
            if info.st_size != entry['bytes'] or digest(path) != entry['sha256']:
                raise ValueError('Изменились веса ' + sub)
            cache[key] = True
        files[sub] = entry['sha256']
    return fingerprint(files)


def serialize(head, labels, sources, encoders):
    """Fixed-size little-endian arrays and bounded JSON. No training paths or coordinates."""
    count = Counter(int(i) for i in labels)
    if set(count) != set(CLASSES) or sum(count.values()) > LIMIT:
        raise ValueError('Недопустимая статистика профиля')
    blocks = []
    for key,width,_ in streams():
        a = np.asarray(head[key],dtype='<f4')
        if a.shape != (width,len(CLASSES)) or not np.isfinite(a).all():
            raise ValueError('Профиль повреждён')
        blocks.append(a.tobytes())
    payload = b''.join(blocks)
    desc = dict(schema=SCHEMA,protocol=protocol(),encoders=encoders,corpus=sources,
                labels={str(k):count[k] for k in CLASSES},sha256=hashlib.sha256(payload).hexdigest())
    meta = encode(desc).encode()
    return MAGIC + struct.pack('<I',len(meta)) + meta + payload


def deserialize(blob, encoders):
    if not blob.startswith(MAGIC) or len(blob) < 12:
        raise ValueError('Неверный формат профиля материалов')
    size, = struct.unpack('<I',blob[8:12])
    if not 0 < size <= 4096:
        raise ValueError('Размер заголовка профиля вне диапазона')
    meta = json.loads(blob[12:12+size].decode())
    data = blob[12+size:]
    if (meta.get('schema') != SCHEMA or meta.get('protocol') != protocol()
            or meta.get('encoders') != encoders or not re.fullmatch(ID,meta.get('corpus',''))
            or len(data) != sum(w*4*len(CLASSES) for _,w,_ in streams())
            or meta.get('sha256') != hashlib.sha256(data).hexdigest()):
        raise ValueError('Профиль не соответствует протоколу, весам или контрольной сумме')
    head = {}
    pos = 0
    for key,width,_ in streams():
        n = width*len(CLASSES)
        head[key] = np.frombuffer(data,dtype='<f4',count=n,offset=pos).reshape(width,-1)
        if not np.isfinite(head[key]).all():
            raise ValueError('Недопустимые значения в профиле')
        pos += 4*n
    return head, meta


def version_path(root, revision):
    if not isinstance(revision,str) or not re.fullmatch(ID,revision):
        raise ValueError('Недопустимая версия профиля')
    return local(root,STORE/'profiles'/(revision+'.mksurface'))


def read_version(root, revision, encoders):
    path = version_path(root,revision)
    if path.stat().st_size > 256*1024 or digest(path) != revision:
        raise ValueError('Контрольная сумма профиля не совпала')
    return deserialize(path.read_bytes(),encoders)


def active(root):
    path = local(root,STORE/'active.json')
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    version_path(root,data['revision'])
    return data['revision']


def install(root, blob, encoders, *, activate=False):
    """Activation changes only a pointer. Old profiles are immutable and selectable."""
    deserialize(blob,encoders)
    revision = hashlib.sha256(blob).hexdigest()
    dest = version_path(root,revision)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        with dest.open('xb') as f:
            f.write(blob)
    read_version(root,revision,encoders)
    if activate:
        target = local(root,STORE/'active.json')
        tmp = target.with_name('active-'+uuid.uuid4().hex+'.tmp')
        with tmp.open('x',encoding='utf-8') as f:
            f.write(encode(dict(revision=revision))+'\n')
        tmp.replace(target)
    return revision
