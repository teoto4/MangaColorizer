"""Verify isolated scan-only measurements before estimating any eye colours."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np

from . import iris_projection as ip
from .runtime import digest, encode, local


def sample(root,scan,size,portraits):
    path = local(root/'Logs',scan)
    faces = [dict(id=p['id'],face=p['face']) for p in portraits
             if ip.face_box(p['face'],*size) is not None]
    if not faces:
        return None
    return dict(file=path.relative_to((root/'Logs').resolve()).as_posix(),sha256=digest(path),
                size=list(size),faces=faces)


def read(root,folder,request):
    folder = local(root/'Logs',folder)
    count = ip.validate(request['samples'])
    task = local(folder,Path('task.json'))
    result = local(folder,Path('result.json'))
    if task.stat().st_size>128*1024 or result.stat().st_size>256*1024:
        raise ValueError('Некорректный размер журнала глаз')
    report = json.loads(result.read_text('utf8'))
    if (task.read_bytes()!=encode(request).encode() or report['input']!=digest(task)
            or report['version']!=ip.VERSION or report['protocol']!=ip.protocol()
            or report['worker']!=digest(root/'engine/studio_iris.py')
            or report['code']!=digest(Path(ip.__file__)) or report['profile']!=request['revision']
            or report['device']!=request['device'] or report['faces']!=count):
        raise ValueError('Не подтверждён запуск модели глаз')
    ip.signature(report['model'])
    _,meta = ip.read_version(root,request['revision'],report['model'])
    if report['corpus']!=meta['corpus']:
        raise ValueError('Не совпал набор обучения')
    sites = report['sites']
    path = local(folder,Path('maps.f32'))
    if (not isinstance(sites,list) or len(sites)>2*count
            or path.stat().st_size!=len(sites)*3*ip.SIZE*ip.SIZE*4 or digest(path)!=report['fields']):
        raise ValueError('Повреждены карты глаз')
    maps = np.fromfile(path,dtype='<f4').reshape(-1,3,ip.SIZE,ip.SIZE)
    if not np.isfinite(maps).all():
        raise ValueError('Некорректные значения карт глаз')
    for page in request['samples']:
        if digest(local(root/'Logs',Path(page['file'])))!=page['sha256']:
            raise ValueError('Исходник изменился')
    used = Counter()
    for r in sites:
        i,j = r['page'],r['index']
        if (type(i) is not int or type(j) is not int or not 0<=i<len(request['samples'])
                or not 0<=j<len(request['samples'][i]['faces'])):
            raise ValueError('Неизвестный портрет')
        page = request['samples'][i]
        subject = page['faces'][j]
        used[i,j]+=1
        if (used[i,j]>2 or r['id']!=subject['id'] or r['rect']!=ip.face_box(subject['face'],*page['size'])
                or not 15<r['x']<185 or not 10<r['y']<185 or not .18<=r['peak']<50):
            raise ValueError('Некорректные координаты глаза')
    return report,maps


def execute(root,folder,samples,revision,stop=lambda:False,*,device='cuda'):
    """The calling colour job must already own local_gpu_job."""
    count = ip.validate(samples)
    if stop():
        raise InterruptedError('Поиск глаз остановлен')
    folder = local(root/'Logs',folder)
    folder.mkdir(parents=True,exist_ok=False)
    request = dict(samples=samples,revision=ip.signature(revision),device=device)
    with (folder/'task.json').open('xb') as f:
        f.write(encode(request).encode())
    command = [str(root/'engine/studio_runtime/py/python.exe'),'-X','utf8','-u',
               str(root/'engine/studio_iris.py'),str(folder)]
    limit = 120+count*(8 if device=='cuda' else 75)
    with (folder/'worker.log').open('xb') as log:
        begin = time.monotonic()
        with subprocess.Popen(command,cwd=root/'engine',stdout=log,stderr=subprocess.STDOUT) as worker:
            try:
                while worker.poll() is None:
                    if stop():
                        raise InterruptedError('Поиск глаз остановлен')
                    if time.monotonic()-begin>limit:
                        raise TimeoutError('Превышено время поиска глаз')
                    time.sleep(.15)
                if worker.returncode:
                    raise RuntimeError(f'Ошибка модели глаз. Журнал в {folder}/worker.log')
            finally:
                if worker.poll() is None:
                    worker.kill()
                    worker.wait()
    return read(root,folder,request)


_TY,_TX = np.mgrid[0:120,0:120]
_RAD = np.hypot(_TX-59.5,_TY-59.5)*.25


def _window(row,side):
    x,y = row['x'],row['y']
    l,t,r,b = row['rect']
    wh = np.array([r-l,b-t])
    rect = np.array(ip.detail_box(x,y,side,*wh),dtype=np.float64)
    rect *= 200/np.tile(wh,2)
    uv = (np.stack([_TX,_TY],2)+.5)*.25+np.array((x-15,y-15))
    return np.float32((uv-rect[:2])*ip.SIZE/(rect[2:]-rect[:2])-.5)


def _component(field,cut,radius):
    use = (field>=cut)&(_RAD<=radius)
    if not use.any():
        return use
    _,labels,areas,_ = cv2.connectedComponentsWithStats(use.astype('uint8'))
    scores = field-.016*_RAD
    scores[~use] = -5.
    chosen = labels.ravel()[np.argmax(scores)]
    return (labels==chosen) if areas[chosen,4]>=50 else np.zeros_like(use)


def regions(row,maps):
    """Iris and aperture are separate layers. A missing layer is an abstention."""
    if row['peak']<.42:
        return None
    wm = _window(row,34)
    wl = _window(row,56)
    a,b,aperture = [cv2.remap(field,uv,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT)
                    for field,uv in zip(maps,(wm,wl,wl))]
    iris = (a+b)*.5
    if iris[_RAD<3].mean()<.52 or np.minimum(a,b)[_RAD<6].max()<.65:
        return None
    core = _component(iris,.64,12)
    if not core.any():
        return None
    whole = _component(aperture,.56,14.8)
    if np.count_nonzero(core&whole)<.82*core.sum():
        whole[:] = False
    return core,whole,iris,aperture


def native(site,fields,shape):
    """Resample the two maps onto original pixel centres, clipped to the page."""
    h,w = shape
    l,t,r,b = site['rect']
    x,y = site['x'],site['y']
    u0 = max(0,l+int(np.floor((x-15)*(r-l)/200)))
    v0 = max(0,t+int(np.floor((y-15)*(b-t)/200)))
    u1 = min(w,l+int(np.ceil((x+15)*(r-l)/200)))
    v1 = min(h,t+int(np.ceil((y+15)*(b-t)/200)))
    if u0>=u1 or v0>=v1:
        return None
    xx = (((np.arange(u0,u1)-l+.5)*200/(r-l)-x)*4+59.5).astype('f')
    yy = (((np.arange(v0,v1)-t+.5)*200/(b-t)-y)*4+59.5).astype('f')
    uv = np.meshgrid(xx,yy)
    return (slice(v0,v1),slice(u0,u1)),[cv2.remap(a.astype('f'),*uv,cv2.INTER_LINEAR) for a in fields]
