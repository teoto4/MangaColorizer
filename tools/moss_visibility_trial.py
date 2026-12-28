"""Local visibility experiment for drawings. This cannot infer the content of obscured pixels."""
from pathlib import Path
import argparse
import ast
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]
import cv2
import numpy as np
from PIL import Image
from mip import ink_parts as parts, ink_locator as loc, ink_review as geom, ink_protect as guard
from mip import moss_light, press_light
from mip.runtime import digest, local
from mip.cloth_book import ensure
from moss_side_trial import CACHE, save, read, source

NANO = '570d4a1ee7f1c1a0c5c1221ffd20fd73e01e32cafe371e312a8a16353209aa42'
CLASSES = (1, 2, 3)


class Nano:
    def __init__(self):
        import onnxruntime as rt
        path = local(ROOT/'models', CACHE/'nano.onnx')
        ensure(digest(path) == NANO, 'Wrong Nano')
        options = rt.SessionOptions()
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        self.session = rt.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
        names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map['names'])
        ensure(names == dict(enumerate(parts.NAMES)), 'Changed classes')
        self.input, = self.session.get_inputs()

    def __call__(self, img, side=640):
        batch, frame = parts.view(img, side)
        return parts.decode(*self.session.run(None, {self.input.name:batch}), frame)


def translate(part, x, y):
    l, t, r, b = part.box
    return parts.Detection(part.category, part.score, (x+l, y+t, x+r, y+b), part.probability)


def scans(views, classifier):
    for name, image in views.items():
        for item in classifier(image):
            yield name, item


def project(box, part):
    l,t,r,b = box
    x,y,u,v = part.box
    p,q,m,n = max(l,x),max(t,y),min(r,u),min(b,v)
    result = np.zeros((b-t,r-l), np.float32)
    if m > p and n > q:
        result[q-t:n-t,p-l:m-l] = part.probability[q-y:n-y,p-x:m-x]/255.
    return result


def detect(gray, reference, models):
    """No human landmarks or palette targets. Allow abstention and never edit a whole box."""
    views = {'scan':gray, 'raw':reference}
    full = {k:list(scans(views, net)) for k, net in models.items()}
    protected = np.zeros_like(gray)
    for _, part in full['guard']:
        if part.score >= .24:
            protected[part.region] |= np.uint8(part.probability >= 64)
    protected = cv2.dilate(protected, np.ones((13,13), np.uint8)).astype(bool)
    anchors = []
    for _, part in sorted(full['locator'], key=lambda item:-item[1].score):
        if part.category not in CLASSES or part.score < loc.THRESHOLD:
            continue
        if any(other.category == part.category and geom.iou(other.box, part.box) > .35 for other in anchors):
            continue
        anchors.append(part)
    candidates = []
    layers = {}
    boxes = []
    for kind, hits in full.items():
        for view, part in hits:
            if part.category not in CLASSES and kind != 'guard':
                continue
            boxes.append([kind,view,part.category,part.score,list(part.box)])
            if kind not in ('locator','guard') and part.score >= .30:
                layer = layers.setdefault(f'{kind}_{view}_{part.category}', np.zeros_like(gray))
                np.maximum(layer[part.region], part.probability, out=layer[part.region])
    for seed in anchors[:16]:
        x,y,u,v = seed.box
        area = np.s_[y:v,x:u]
        record = dict(c=seed.category, box=list(seed.box), score=seed.score)
        candidates.append(record)
        if protected[area].mean() > .06 or geom.dark_bar(gray[area]):
            record.update(reason='covered')
            continue
        if any(p.category != seed.category and p.score >= seed.score-.18 and
               geom.iou(seed.box,p.box) > .35 for p in anchors):
            record.update(reason='ambiguous')
            continue
        by_model = {}
        sources = set()
        left, top, right, bottom = geom.window(gray.shape, seed.box, 4.)
        for k in ('nano','medium','xl'):
            values = list(full[k])
            for name,img in views.items():
                cut = img[top:bottom,left:right]
                values.extend((name+'-crop',translate(v,left,top)) for v in models[k](cut,640))
            hits = {}
            for name,p in values:
                if p.category != seed.category or p.score < .24 or geom.iou(seed.box,p.box) < .24:
                    continue
                if name not in hits or p.score > hits[name].score:
                    hits[name] = p
            if hits:
                masks = [project(seed.box,p) for p in hits.values()]
                by_model[k] = np.mean(masks, axis=0)
                sources.update(s.split('-')[0] for s in hits)
        record.update(voters=list(by_model), sources=sorted(sources))
        if len(by_model) < 2 or len(sources) < 2:
            record.update(reason='weak')
            continue
        votes = np.array(list(by_model.values()))
        prob = np.partition(votes, -2, axis=0)[-2]
        prob[protected[area]] = 0
        mask = prob >= .57
        n = int(mask.sum())
        if n < max(15,.07*mask.size):
            record.update(reason='thin')
            continue
        record.update(reason='supported', pixels=n)
        plane = layers.setdefault('vote_'+str(seed.category), np.zeros_like(gray))
        np.maximum(plane[area], np.uint8(np.rint(prob*255)), out=plane[area])
    return layers, protected, dict(boxes=boxes, candidates=candidates)


def accent(gray, base, layers, protected):
    """Test a local increase of existing warm pigment, without hue or luminance invention."""
    ensure(gray.dtype == base.dtype == np.uint8 and gray.ndim == 2 and
           base.shape == gray.shape+(3,) and protected.dtype == bool and
           protected.shape == gray.shape, 'Invalid colour grid')
    selected = np.zeros_like(gray)
    conflict = np.zeros_like(protected)
    for category in CLASSES:
        p = layers.get('vote_'+str(category))
        if p is None:
            continue
        ensure(p.shape == gray.shape and p.dtype == np.uint8, 'Invalid evidence')
        conflict |= (selected >= 96) & (p >= 96)
        np.maximum(p, selected, out=selected)
    y = moss_light.luma(base)
    warm = (base[:,:,0].astype('f')-base[:,:,1] >= 7) & (base[:,:,0].astype('f')-base[:,:,2] >= 6)
    allowed = ((selected >= 146) & ~conflict & ~protected & warm &
               (gray > 24) & (gray < 237) & (y > 24) & (y < 235))
    dist = cv2.distanceTransform(np.uint8(allowed), cv2.DIST_L2, 5)
    gain = .20*np.clip((selected.astype('f')-145)/75., 0, 1)*np.clip(dist/4., 0, 1)
    uv = base.astype('f')-y[...,None]
    proposed = press_light.exact(moss_light.gamut_map(y.astype('f'), uv*(1.+gain[...,None])), y.astype('f'))
    result = base.copy()
    result[allowed] = proposed[allowed]
    ensure(np.array_equal(moss_light.luma(result), y) and np.array_equal(result[protected], base[protected]),
           'Brightness or protected pixel change')
    return result, allowed


def run(cli):
    cv2.setNumThreads(3)
    models = None
    for guide, prior, baseline, target in cli.page:
        guide, prior, target = (local(ROOT/'Logs', p) for p in (guide, prior, target))
        path = local(ROOT, baseline)
        ensure(any(path.is_relative_to((ROOT/d).resolve()) for d in ('Logs','Result')), 'Not a control')
        paths, old, _, _ = source(guide, prior)
        recipe = dict(scan=old['scan'], prior=old['raw'], baseline=digest(path),
                      script=digest(Path(__file__)), detectors=[NANO, parts.WEIGHTS['medium'][2],
                      parts.WEIGHTS['xl'][2], loc.WEIGHT[2], guard.WEIGHT[2]])
        if (target/'trial.json').exists():
            doc = read(target/'trial.json')
            ensure(doc['recipe'] == recipe and digest(target/'raw.png') == doc['sha256']
                   and digest(target/'evidence.npz') == doc['masks'], 'Mismatched visibility experiment')
            continue
        gray = np.array(Image.open(paths['scan']))
        raw = np.array(Image.open(prior/'raw.png'))
        base = np.array(Image.open(path))
        ensure(raw.shape == base.shape == gray.shape+(3,), 'Unexpected control size')
        target.mkdir(exist_ok=False, parents=True)
        if models is None:
            models = dict(nano=Nano(), medium=parts.Network(ROOT,'medium'), xl=parts.Network(ROOT,'xl'),
                          locator=loc.Network(ROOT), guard=guard.Network(ROOT))
        tick = time.perf_counter()
        layers, protected, report = detect(gray, raw, models)
        output, allowed = accent(gray, base, layers, protected)
        diff = np.any(output != base, axis=2)
        ensure(not np.any(diff & ~allowed), 'Edit escaped the support')
        np.savez_compressed(target/'evidence.npz', **layers, protected=protected, allowed=allowed)
        Image.fromarray(output).save(target/'raw.png')
        seconds = round(time.perf_counter()-tick, 3)
        save(target/'trial.json', dict(recipe=recipe, elapsed=seconds, masks=digest(target/'evidence.npz'),
             sha256=digest(target/'raw.png'), report=report, pixels=int(diff.sum())))
        print(target.name, seconds, int(diff.sum()), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--page', nargs=4, type=Path, action='append', required=True,
                     metavar=('GUIDE','PRIOR','BASELINE','TARGET'))
    run(cli.parse_args())
