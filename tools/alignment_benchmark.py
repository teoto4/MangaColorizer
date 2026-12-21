"""One local four-size sweep per fixture. Usage: alignment_benchmark.py TEST_FOLDER."""
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))
import paint
import registration

SIDES=(1024,1152,1280,1536)

def measure(src,raw,boxes,dest):
    chosen,report=registration.align(src,raw)
    mask=registration.protect_text(src,boxes)
    output=paint.merge(src,chosen,False)
    output[mask]=src[mask,None]
    Image.fromarray(output).save(dest/'aligned.png')
    Image.fromarray(paint.merge(src,raw,False)).save(dest/'classic_merge.png')
    Image.fromarray(paint.finish(src,raw,boxes)[0]).save(dest/'rectangles.png')
    check=np.asarray(Image.open(dest/'aligned.png'))
    assert check.shape==(*src.shape,3)
    assert np.all(check[mask]==src[mask,None])
    report.update(protected=int(mask.sum()),ink_pixels=int((src<=32).sum()))
    return report

def compare(file,folder):
    folder.mkdir()
    gray=paint.read(file)
    boxes=paint.layout(gray)
    data={'file':file.name,'source_hash':hashlib.sha256(file.read_bytes()).hexdigest(),'seed':42,'sizes':{}}
    for side in SIDES:
        dest=folder/str(side)
        dest.mkdir()
        raw=paint.flux(gray,dest,'',side,42)
        report=measure(gray,raw,boxes,dest)
        data['sizes'][side]=report
        print(file.name,side,report['raw'],report['selected'],flush=True)
    (folder/'scores.json').write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf8')
    return data

if __name__=='__main__':
    source=Path(sys.argv[1]).resolve()
    files=[f for f in sorted(source.iterdir()) if f.is_file() and f.suffix.lower() in ('.png','.jpg','.jpeg')]
    if not files:raise SystemExit('No PNG/JPG fixtures found')
    log=ROOT/'Logs'/('alignment-'+str(time.time_ns()))
    log.mkdir(parents=True)
    print(log,flush=True)
    data=[compare(f,log/str(i)) for i,f in enumerate(files)]
    for side in SIDES:
        print(side,{k:round(float(np.mean([d['sizes'][side][k] for d in data])),5) for k in ('raw','selected')})
