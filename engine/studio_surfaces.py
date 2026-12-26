"""One local, isolated pass over a manifest. Caller holds the installation GPU lock."""
from pathlib import Path
import json
import os
import sys
import time

os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                  HF_HUB_DISABLE_TELEMETRY='1',OPENBLAS_NUM_THREADS='2')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

import numpy as np
from PIL import Image
import torch
import transformers
from transformers import Dinov2Model, Dinov2WithRegistersModel

from mip import surface_learning as sl
from mip.runtime import digest, encode, fingerprint, local


def inspect(job):
    mode = job['mode']
    if mode not in ('fit','infer') or not 1 <= len(job['samples']) <= 256:
        raise ValueError('Некорректный пакет поверхностей')
    seen = set()
    rows = []
    count = 0
    for sample in job['samples']:
        record = {}
        for view in ('scan','draft'):
            name = sample[view]
            path = local(ROOT/'Logs',Path(name['file']))
            if not path.is_file() or digest(path) != name['sha256']:
                raise ValueError('Изменился исходник ' + view)
            with Image.open(path) as im:
                w,h = im.size
                if im.format != 'PNG' or min(w,h) < 64 or w*h > 24000000:
                    raise ValueError('Ожидается локальная страница PNG')
            if view == 'scan':
                if name['sha256'] in seen:
                    raise ValueError('Повторный оригинал')
                seen.add(name['sha256'])
                record['size'] = h,w
            record[view] = path
        if mode == 'fit':
            mark = sl.check_marks(sample['marks'],*record['size'])
            record['marks'] = mark
            count += len(mark)
            if count > sl.LIMIT:
                raise ValueError('Слишком много отметок')
        rows.append(record)
    return rows


@torch.inference_mode()
def extract(model, path, side, layers, offset, device):
    with Image.open(path) as im:
        w,h = [max(8,int(round(n*side/max(im.size)))) for n in im.size]
        x = np.array(im.convert('RGB').resize((w*14,h*14),Image.Resampling.BICUBIC),'f')/255.
    x = (x-[.485,.456,.406])/[.229,.224,.225]
    tensor = torch.as_tensor(x.transpose(2,0,1)[None].copy(),device=device,dtype=torch.float32)
    result = model(pixel_values=tensor,output_hidden_states=True)
    for layer in layers:
        f = result.last_hidden_state if layer == 12 else result.hidden_states[layer]
        t = torch.nn.functional.normalize(f[0,offset:],dim=1).reshape(h,w,-1)
        yield layer,t.cpu().numpy().astype('float16')


def main(folder):
    folder = local(ROOT/'Logs',folder)
    start = time.perf_counter()
    torch.set_num_threads(3)
    job = json.loads((folder/'task.json').read_text('utf-8-sig'))
    rows = inspect(job)
    device = job['device']
    train = job['mode'] == 'fit'
    if device not in ('cuda','cpu') or (device=='cuda' and not torch.cuda.is_available()):
        raise ValueError('Запрошенное устройство недоступно')
    encoders = sl.model_files(ROOT)
    revision = job.get('revision')
    if not train:
        head, _ = sl.read_version(ROOT,revision,encoders)
    samples = job['samples']
    corpus = fingerprint([{k:v['sha256'] for k,v in m.items() if k in ('scan','draft')}
                          | {'marks':m.get('marks',[])} for m in samples])
    # Process one backbone at a time. Only point vectors or 4-channel fields survive.
    features = {key:[] for key,_,_ in sl.streams()}
    fields = [{} for _ in rows]
    for name in sl.WIDTH:
        cls = Dinov2WithRegistersModel if name=='reg' else Dinov2Model
        model = cls.from_pretrained(local(ROOT,sl.STORE/name),use_safetensors=True,
                                    local_files_only=True).to(device).eval()
        offset = 1+getattr(model.config,'num_register_tokens',0)
        if offset != (5 if name=='reg' else 1):
            raise ValueError('Version mismatch')
        for backbone,side,view,layers,_ in sl.LANES:
            if name != backbone:
                continue
            for i,row in enumerate(rows):
                for block,field in extract(model,row[view],side,layers,offset,device):
                    key = f'{name}/{view}/{block}'
                    if not np.isfinite(field).all():
                        raise ValueError('Нечисловые признаки ' + key)
                    if train:
                        features[key].append(sl.sample(field,row['marks'][:,:2],*row['size']))
                    else:
                        fields[i][key] = field.astype('f') @ head[key]
                    del field
            print(name,view,len(rows),flush=True)
        del model
        if device=='cuda':
            torch.cuda.empty_cache()
    produced = []
    if train:
        marked = np.concatenate([r['marks'] for r in rows])
        matrices = {key:np.concatenate(f) for key,f in features.items()}
        head = sl.fit(matrices,marked[:,2],marked[:,3])
        blob = sl.serialize(head,marked[:,2],corpus,encoders)
        dest = folder/'profile.mksurface'
        with dest.open('xb') as f:
            f.write(blob)
        revision = digest(dest)
    else:
        for i,parts in enumerate(fields):
            scales = {}
            # Same summation order for every device and batch size.
            for key,part in sorted(parts.items()):
                shape = part.shape[:2]
                scales[shape] = scales.get(shape,0)+part
            shapes = sorted(scales)
            data = b''.join(scales[hw].astype('<f4').tobytes() for hw in shapes)
            dest = folder/f'{i}.f32'
            with dest.open('xb') as f:
                f.write(data)
            produced.append(dict(shapes=shapes,sha256=digest(dest),source=samples[i]['scan']['sha256']))
    stats = dict(version=sl.SCHEMA,profile=revision,encoders=encoders,corpus=corpus,
                 torch=torch.__version__,transformers=transformers.__version__,device=device,
                 worker=digest(Path(__file__)),protocol=sl.protocol(),input=digest(folder/'task.json'),
                 outputs=produced,seconds=round(time.perf_counter()-start,3),
                 peak_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None)
    with (folder/'result.json').open('x',encoding='utf-8') as f:
        f.write(encode(stats))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
