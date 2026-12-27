"""One-to-one MOSS probe. Isolated process only, shared pretrained worker stays unchanged."""
from contextlib import contextmanager
import math
from pathlib import Path
from unittest.mock import patch

from .runtime import digest

VERSION = 'moss-native-1'
FULL_VERSION = 'moss-native-full-2'
TILE_VERSION = 'moss-native-overlap-2'


def full_geometry(w,h):
    """Unscaled extension for the lower on-device KV cache. The older probe is unchanged."""
    width,height=((n+15)//16*16 for n in (w,h))
    if min(w,h)<320 or max(width,height)>2352 or width*height>1360*1920:
        raise ValueError('Для такого размера нужны перекрывающиеся фрагменты')
    return width,height


def tiles(w,h):
    """Partition a spread in pixel coordinates. Neighbours overlap by at least 64 px."""
    try:
        full_geometry(w,h)
        return [(0,0,w,h)]
    except ValueError:
        if min(w,h)<320 or max(w,h)>8192:
            raise
    for parts in range(2,65):
        x,y=min(((a,b) for a in range(1,parts+1) for b in (parts//a,) if a*b==parts),
                key=lambda pair:abs(w/pair[0]-h/pair[1]))
        xs,ys=([round(k*length/n) for k in range(n+1)] for length,n in ((w,x),(h,y)))
        rects=[(max(0,l-32),max(0,t-32),min(w,r+32),min(h,b+32))
               for t,b in zip(ys,ys[1:]) for l,r in zip(xs,xs[1:])]
        try:
            for l,t,r,b in rects:
                full_geometry(r-l,b-t)
        except ValueError:
            continue
        return rects
    raise ValueError('Страница вне диапазона размеров')


def geometry(w, h):
    # Bounded by the actual test budget on a 16 GiB card, after padding.
    width, height = ((n+15)//16*16 for n in (w,h))
    if min(w,h)<320 or max(width,height)>2048 or width*height>1280*1792:
        raise ValueError('Размер страницы выходит за бюджет Native')
    return width, height


class LayerCache:
    """Hold the reference tensor off-device. Transfer the one layer used in each block."""
    def __init__(self, tensor, device, hot=0, batch=1):
        self.tensor, self.device, self.batch = tensor, device, batch
        self.shape = (batch, *tensor.shape[1:])
        self.hot = tensor[:, :hot].to(device) if hot else None

    def element_size(self):
        return self.tensor.element_size()

    def numel(self):
        return math.prod(self.shape)

    def expand(self, batch, *tail):
        if tail != (-1,)*4 or batch < 1:
            raise ValueError('Unexpected conditioning batch')
        other = LayerCache(self.tensor, self.device, batch=batch)
        other.hot = self.hot
        return other

    def __getitem__(self, key):
        first, layer = key
        if first != slice(None) or type(layer) != int or not 0 <= layer < self.shape[1]:
            raise IndexError('Unsupported reference slice')
        if self.hot is not None and layer < self.hot.shape[1]:
            data = self.hot[:, layer]
        else:
            data = self.tensor[:, layer].to(self.device)
        return data.expand(self.batch, -1, -1, -1)


@contextmanager
def stream_references(torch, hot=12):
    """Offload only the 42-layer MOSS reference cache, never change attention arithmetic."""
    from torch.overrides import TorchFunctionMode
    from comfy.ldm.moss_image.model import MOSSImage
    original = MOSSImage.preprocess_refs
    info = dict(calls=0, hot=hot)

    class Allocate(TorchFunctionMode):
        def __torch_function__(self, fn, types, args=(), kwargs=None):
            options = kwargs or {}
            if (fn is torch.Tensor.new_empty and len(args)==2 and len(args[1])==5 and
                    tuple(args[1][:3])==(1,42,2) and args[1][-1]==3072):
                info['calls'] += 1
                return fn(*args, **dict(options, device='cpu'))
            return fn(*args, **options)

    def on_host(self, refs, *args, **kwargs):
        with Allocate():
            data = original(self, refs, *args, **kwargs)
        if data.device.type!='cpu' or not info['calls']:
            raise ValueError('This MOSS backend cannot stream the reference cache')
        info.update(shape=list(data.shape), host_mib=data.numel()*data.element_size()//2**20)
        return LayerCache(data, refs[0].device, hot)

    with patch.object(MOSSImage, 'preprocess_refs', on_host):
        yield info


def render(root, source, output, hot=12, full=False):
    from types import SimpleNamespace
    from studio_anima import torch, Image, np
    import comfy.ldm.moss_image.model as model
    import moss_worker
    from .runtime import local
    import json
    from time import perf_counter

    start = perf_counter()
    if not 0 <= hot <= 16:
        raise ValueError('Invalid reference cache budget')
    with Image.open(source) as scan:
        if scan.mode!='L' or scan.format!='PNG' or scan.n_frames!=1:
            raise ValueError('Native expects one greyscale PNG scan')
        w,h = scan.size
        width,height = (full_geometry if full else geometry)(w,h)
        if full and hot>6:
            raise ValueError('Extended grid requires fewer cached layers')
        array = np.asarray(scan)
    sha = digest(source)
    cfg = root/'Config/moss-probe.json'
    manifest = json.loads(cfg.read_bytes())
    files = {}
    for key,spec in manifest.items():
        path = local(root/'models/moss-probe',Path(spec['name']))
        if path.stat().st_size!=spec['bytes'] or digest(path)!=spec['sha256']:
            raise ValueError('MOSS weights changed')
        files[key] = str(path)
    specs = json.loads((root/'artifacts.json').read_bytes())
    vae = next(x for x in specs if x['name']=='flux2-vae.safetensors' and x['kind']=='model')
    if digest(root/'models'/vae['name'])!=vae['sha256']:
        raise ValueError('VAE changed')
    signature = dict(model=digest(cfg),vae=vae['sha256'],worker=digest(Path(moss_worker.__file__)))
    workspace = output/'padded'
    workspace.mkdir(parents=True,exist_ok=False)
    page = workspace/'scan.png'
    Image.fromarray(np.pad(array, ((0,height-h),(0,width-w)), mode='edge')).save(page)

    def keep_size(x,y):
        if (x,y)!=(width,height):
            raise ValueError('Unexpected working grid')
        return width,height

    with torch.inference_mode(), stream_references(torch,hot) as cache, patch.object(moss_worker,'shape',keep_size):
        moss_worker.generate(SimpleNamespace(output=workspace,pages=[page]),files,single=True,resident=True)
    header = json.loads((workspace/'raw.json').read_bytes())
    if (header['sha256']!=digest(workspace/'raw.png') or header['source']!=digest(page)
            or header['manifest']!=signature['model'] or sha!=digest(source)
            or cache['shape'][3] != width*height//256):
        raise ValueError('Native layer could not be verified')
    raw = output/'raw.png'
    with Image.open(workspace/'raw.png') as im:
        if im.size!=(width,height) or im.mode!='RGB':
            raise ValueError('Unexpected decoded grid')
        with raw.open('xb') as f:
            im.crop((0,0,w,h)).save(f,format='PNG')
    proof = dict(version=FULL_VERSION if full else VERSION, source=sha, sha256=digest(raw), size=[w,h], padded=[width,height],
                 padding='edge-right-bottom', weights=signature, cache=cache, model=digest(Path(model.__file__)),
                 receipt=header,code=digest(Path(__file__)),elapsed=round(perf_counter()-start,3))
    with (output/'native.json').open('x',encoding='utf8') as f:
        json.dump(proof,f,indent=2)
    print('Native', proof, flush=True)
