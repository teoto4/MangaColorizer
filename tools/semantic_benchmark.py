"""Run the v1.2 ablation on PNG/JPG fixtures in a separate local folder."""
import sys
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
import paint
import semantic


def compare(file, dest):
    dest.mkdir()
    g = paint.read(file)
    boxes = paint.layout(g)
    raw = paint.flux(g, dest, '', 1536, 42)
    a, mask, _ = paint.finish(g, raw, boxes)
    result, info = semantic.process(g, a, boxes, mask, dest, paint.flux, 1536, 42, True)
    if not (dest / 'lighting').exists():
        loc = dest / 'lighting'
        loc.mkdir()
        scene = semantic.vision(g, loc)
        tone = semantic.direction(scene)
        alt = paint.flux(g, loc, tone, 1536, 42)
        Image.fromarray(paint.finish(g, alt, boxes)[0]).save(loc / 'candidate.png')
    if (dest / 'owners.png').exists():
        owners = np.asarray(Image.open(dest / 'owners.png'))
        parts = np.asarray(Image.open(dest / 'parts.png'))
        local, _ = semantic.refine(a, g, owners, parts, info['groups'], mask)
        Image.fromarray(local).save(dest / 'local.png')
    assert result.shape == a.shape
    assert np.all(result[mask] == g[mask, None])
    Image.fromarray(a).save(dest / 'baseline.png')
    Image.fromarray(result).save(dest / 'result.png')
    info.update(source=file.name, seed=42, side=1536, protected=int(mask.sum()))
    (dest / 'summary.json').write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding='utf8')


if __name__ == '__main__':
    source = Path(sys.argv[1]).resolve()
    log = ROOT / 'Logs' / ('benchmark12-' + str(time.time_ns()))
    log.mkdir()
    print(log, flush=True)
    for i, file in enumerate(sorted(source.iterdir())):
        if file.is_file() and file.suffix.lower() in ('.png', '.jpg', '.jpeg'):
            compare(file, log / str(i))
