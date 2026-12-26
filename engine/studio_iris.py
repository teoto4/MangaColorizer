"""One-off local measurement of eyes on original greyscale scans only."""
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
from transformers import Dinov2Model

from mip import iris_projection as ip
from mip.runtime import digest, encode, local


class Readout:
    def __init__(self,root,device):
        self.device = device
        self.model = Dinov2Model.from_pretrained(local(root,ip.sl.STORE/'base'),
            use_safetensors=True,local_files_only=True).to(device).eval()
        if getattr(self.model.config,'num_register_tokens',0):
            raise ValueError('Профиль рассчитан на обычный DINOv2')

    @torch.inference_mode()
    def __call__(self,pixels,side,layers):
        tensor = torch.as_tensor(pixels,device=self.device,dtype=torch.float32)
        result = self.model(pixel_values=tensor,output_hidden_states=True)
        parts = []
        for layer in layers:
            field = result.hidden_states[layer][0,1:]
            features = torch.nn.functional.normalize(field,dim=1).reshape(side,side,768)
            parts.append(features.half().cpu().numpy())
        return np.stack(parts)


def main(folder):
    folder = local(ROOT/'Logs',folder)
    task = local(folder,Path('task.json'))
    if task.stat().st_size>128*1024:
        raise ValueError('Недопустимый размер задания')
    source = digest(task)
    job = json.loads(task.read_text('utf8'))
    device = job['device']
    if device not in ('cuda','cpu') or (device=='cuda' and not torch.cuda.is_available()):
        raise ValueError('Устройство недоступно')
    faces = ip.validate(job['samples'])
    start = time.monotonic()
    torch.set_num_threads(3)
    encoders = ip.sl.model_files(ROOT)
    heads,meta = ip.read_version(ROOT,job['revision'],encoders)
    reader = Readout(ROOT,device)
    sites = []
    data = local(folder,Path('maps.f32'))
    with data.open('xb') as f:
        for i,sample in enumerate(job['samples']):
            page = local(ROOT/'Logs',Path(sample['file']))
            with page.open('rb') as raw:
                if job['samples'][i]['sha256']!=digest(page):
                    raise ValueError('Изменился исходник')
                with Image.open(raw) as image:
                    if image.format!='PNG' or image.size!=tuple(sample['size']) or image.mode!='L':
                        raise ValueError('Ожидается исходная серая страница PNG')
                    for j,row in enumerate(sample['faces']):
                        rect = ip.face_box(row['face'],*image.size)
                        crop = image.crop(rect)
                        for peak,fields in ip.locate(crop,heads,reader):
                            sites.append(dict(page=i,index=j,id=row['id'],rect=rect,**peak))
                            f.write(fields.tobytes())
            if digest(page)!=sample['sha256']:
                raise ValueError('Изменился исходник в процессе анализа')
    if source!=digest(task):
        raise ValueError('Изменилось задание')
    report = dict(version=ip.VERSION,protocol=ip.protocol(),input=source,profile=job['revision'],
                  device=device,code=digest(Path(ip.__file__)),worker=digest(Path(__file__)),
                  model=encoders,corpus=meta['corpus'],faces=faces,sites=sites,fields=digest(data),
                  seconds=round(time.monotonic()-start,3),torch=str(torch.__version__),
                  transformers=transformers.__version__,
                  peak_mib=torch.cuda.max_memory_allocated()//2**20 if device=='cuda' else 0)
    with local(folder,Path('result.json')).open('x',encoding='utf8') as f:
        f.write(encode(report))
    print(ip.VERSION,faces,len(sites),report['seconds'],report['peak_mib'],flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
