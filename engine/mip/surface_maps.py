"""Launch a separate local encoder and gate its proposals on source evidence."""
import json
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np

from . import surface_learning as sl
from .runtime import digest, encode, local

VERSION = 'surface-gate-1'


def task_input(root, scan, draft, marks=None):
    item = {}
    for key,path in (('scan',scan),('draft',draft)):
        path = local(root/'Logs',path)
        item[key] = dict(file=path.relative_to((root/'Logs').resolve()).as_posix(),sha256=digest(path))
    if marks is not None:
        item['marks'] = marks
    return item


def execute(root, folder, samples, *, training=False, revision=None, device='cuda', stop=lambda:False):
    """Call from a job that owns local_gpu_job. Leave all diagnostics on failure."""
    folder = local(root/'Logs',folder)
    if stop():
        raise InterruptedError('Анализ материалов остановлен')
    folder.mkdir(parents=True,exist_ok=False)
    request = dict(mode='fit' if training else 'infer',device=device,samples=samples,revision=revision)
    (folder/'task.json').write_text(encode(request),encoding='utf-8')
    exe = root/'engine/studio_runtime/py/python.exe'
    proc = root/'engine/studio_surfaces.py'
    command = [str(exe),'-X','utf8','-u',str(proc),str(folder)]
    limit = 120 + len(samples)*(30 if device=='cuda' else 150)
    with (folder/'encoder.log').open('xb') as log:
        begin = time.monotonic()
        with subprocess.Popen(command,cwd=root/'engine',stdout=log,stderr=subprocess.STDOUT) as worker:
            try:
                while worker.poll() is None:
                    if stop():
                        raise InterruptedError('Анализ материалов остановлен')
                    if time.monotonic()-begin > limit:
                        raise TimeoutError('Модель материалов превысила лимит времени')
                    time.sleep(.2)
                if worker.returncode:
                    raise RuntimeError(f'Ошибка модели материалов. См. {folder}/encoder.log')
            finally:
                if worker.poll() is None:
                    worker.kill()
                    worker.wait()
    report = json.loads((folder/'result.json').read_text('utf-8'))
    if (report['input'] != digest(folder/'task.json') or report['worker'] != digest(proc)
            or report['protocol'] != sl.protocol() or report['device'] != device
            or (not training and (report['profile'] != revision or len(report['outputs']) != len(samples)))
            or (training and report['profile'] != digest(folder/'profile.mksurface'))):
        raise ValueError('Не подтверждён результат модели материалов')
    return report


def read_field(folder, index, info, scan_hash):
    row = info['outputs'][index]
    file = folder/f'{index}.f32'
    if (row['source'] != scan_hash or file.stat().st_size > 512*1024 or
            digest(file) != row['sha256'] or not 1 <= len(row['shapes']) <= 4):
        raise ValueError('Изменились признаки или исходник')
    arr = np.fromfile(file,dtype='<f4')
    if not np.isfinite(arr).all():
        raise ValueError('Недопустимые оценки материалов')
    parts = []
    pos = 0
    for h,w in row['shapes']:
        if not (8 <= min(h,w) and max(h,w) in (56,84)):
            raise ValueError('Неожиданный размер карты материала')
        n = h*w*len(sl.CLASSES)
        parts.append(arr[pos:pos+n].reshape(h,w,len(sl.CLASSES)))
        pos += n
    if pos != len(arr):
        raise ValueError('Неверная длина карты материала')
    h,w,_ = parts[-1].shape
    return np.float32(sum(v if v.shape[:2]==(h,w) else cv2.resize(v,(w,h)) for v in parts) + .25)


def votes(prior, field):
    """The parser supplies sharp edges. Contradicting a known region costs more."""
    h,w = prior.shape
    values = cv2.resize(field,(w,h))
    gain = .05 + .45 * np.float32(prior > 0)
    for i,cls in enumerate(sl.CLASSES):
        m = np.float32(prior == cls)
        local_vote = .69*m + .16*cv2.blur(m,(9,9)) + .11*cv2.blur(m,(29,29)) + .04*cv2.blur(m,(53,53))
        values[:,:,i] += gain * local_vote
    return np.array(sl.CLASSES,'uint8')[values.argmax(2)]


def eligible(gray, prior, layout, job, aligned):
    """Never infer material in text, open paper or unsupported background."""
    import semantic
    from . import color_engine
    h,w = gray.shape
    body = np.zeros_like(gray)
    for row in layout.get('bodies',[]):
        if row.get('score',0) > .54:
            semantic.crop(body,row['rect'])[:] = 1
    text = color_engine.lettering(gray,job)
    for row in layout.get('texts',[]):
        semantic.crop(text,row['rect'])[:] = True
    for box in job.get('boxes',[[],[]])[1]:
        semantic.crop(text,box)[:] = True
    span = 2*max(7,round(min(w,h)*.024))+1
    support = cv2.blur(np.float32(prior != 0),(span,span))
    n,ids,stats,_ = cv2.connectedComponentsWithStats(np.uint8(gray>=244), connectivity=8)
    border = np.zeros(n,bool)
    border[np.unique(np.concatenate([ids[:,0],ids[:,-1],ids[0,:],ids[-1,:]]))] = True
    border[0] = False
    empty = (border & (stats[:,4] > gray.size*.002))[ids]
    empty |= cv2.blur(empty.astype('f'),(17,17)) > .83
    weak = (cv2.resize(aligned,(w,h)).min(2)>240) & (gray>237) & (support<=.015)
    return ((body>0) | (support>.062)) & ~text & ~empty & ~weak


def graft(prior, predicted, allowed, minimum=146):
    out = np.where(allowed,predicted,prior)
    for i in sl.CLASSES:
        active = (out==i) & (out!=prior)
        if active.any():
            _,ids,stats,_ = cv2.connectedComponentsWithStats(np.uint8(out==i),connectivity=8)
            restore = active & (stats[:,4]<minimum)[ids]
            out[restore] = prior[restore]
    return out


def revise(gray, current, field, layout, job, aligned):
    if (current.shape != gray.shape or gray.ndim != 2 or current.dtype != np.uint8
            or field.ndim != 3 or field.shape[2] != 4 or not np.isfinite(field).all()):
        raise ValueError('Несовместимые карты материала')
    # Preserve separate object IDs and extensions the readout was never trained for.
    known = np.isin(current,sl.CLASSES)
    prior = np.where(known,current,0).astype('uint8')
    allowed = eligible(gray,prior,layout,job,aligned) & known
    out = graft(prior,votes(prior,field),allowed)
    out[~known] = current[~known]
    changes = out != current
    return out,dict(version=VERSION,changed=int(changes.sum()),eligible=int(allowed.sum()),
                    added=int((changes & (current==0)).sum()),removed=int((changes & (out==0)).sum()),
                    switched=int((changes & (current!=0) & (out!=0)).sum()))
