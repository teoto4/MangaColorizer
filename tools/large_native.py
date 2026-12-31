"""Overlapping, unscaled MOSS scans for an already analysed oversized page."""
import io
from pathlib import Path
import re
import uuid

import numpy as np
from PIL import Image

import book_pairs as bp
import story_release as release
from mip.cloth_book import ensure, is_coloured
from mip.moss_native import full_geometry, tiles
from mip.runtime import digest, fingerprint, local
from story_ink import _png

VERSION = 'moss-large-native/1'


def supported(size):
    """Only the oversized branch. Preserve the release and book input limits."""
    w, h = size
    try:
        return w*h <= 32_000_000 and len(tiles(w, h)) > 1
    except ValueError:
        return False


def partition(gray):
    """Start with the native grid. Move joins towards wide, low-ink gutters."""
    h, w = gray.shape
    initial = tiles(w, h)
    nx, ny = (len({rect[k] for rect in initial}) for k in (0, 1))
    xs = [round(i*w/nx) for i in range(nx+1)]
    ys = [round(i*h/ny) for i in range(ny+1)]

    def regions():
        return [[max(0, x-pad), max(0, y-pad), min(w, r+pad), min(h, b+pad)]
                for y, b in zip(ys, ys[1:]) for x, r in zip(xs, xs[1:])]

    def fits():
        try:
            for x, y, r, b in regions():
                full_geometry(r-x, b-y)
        except ValueError:
            return False
        return True

    pad = 64
    if not fits():
        pad = 32
    for cuts, image in ((ys, gray), (xs, gray.T)):
        if len(cuts) == 2:
            continue
        ink = np.convolve((image < 240).mean(axis=1), np.ones(9)/9, mode='same')
        radius = min(224, cuts[-1]//(4*(len(cuts)-1)))
        for i in range(1, len(cuts)-1):
            middle = cuts[i]
            choices = range(middle-radius, middle+radius+1)
            for cut in sorted(choices, key=lambda a: ink[a] + .08*abs(a-middle)/radius):
                cuts[i] = cut
                if fits():
                    break
    ensure(fits(), 'Фрагмент превышает предел MOSS.')
    return regions(), 2*pad


def _assemble(size, boxes, pieces, overlap):
    """Feather both axes, including four-way corners. Measure *unblended* neighbours."""
    w, h = size
    total = np.zeros((h, w, 3), np.float32)
    weights = np.zeros((h, w), np.float32)
    ramp = .5 - .5*np.cos(np.linspace(0, np.pi, overlap, dtype=np.float32))
    seams = []
    for i, ((x, y, r, b), rgb) in enumerate(zip(boxes, pieces, strict=True)):
        ensure(rgb.shape == (b-y, r-x, 3), 'Размер фрагмента изменился.')
        wx, wy = np.ones(r-x, 'f'), np.ones(b-y, 'f')
        if x:
            wx[:overlap] = ramp
        if r < w:
            wx[-overlap:] = ramp[::-1]
        if y:
            wy[:overlap] = ramp
        if b < h:
            wy[-overlap:] = ramp[::-1]
        weight = wy[:, None] * wx
        total[y:b, x:r] += weight[..., None] * rgb
        weights[y:b, x:r] += weight
        for j, (left, top, right, bottom) in enumerate(boxes[:i]):
            # Row-major grid. Only immediate horizontal/vertical neighbours overlap.
            if (left != x and top != y) or right <= x or bottom <= y:
                continue
            prev = pieces[j][y-top:, x-left:]
            delta = np.abs(prev.astype('i2') - rgb[:bottom-y, :right-x])
            mae = float(delta.mean())
            high = float((delta.max(axis=2) >= 64).mean())
            seams.append(dict(pair=[j+1, i+1], box=[x, y, right, bottom],
                              mae=round(mae, 3), high=round(high, 5),
                              review=mae >= 24 or high >= .10))
    ensure(seams and np.allclose(weights, 1, atol=1e-6, rtol=0),
           'Нарушена геометрия перекрытий MOSS.')
    return np.rint(total, out=total).astype('uint8'), seams


def _pin(path, data, create):
    """Check exact bytes on both resume and audit. Never replace existing output."""
    if create and not path.exists():
        release.exclusive(path, data)
    sha = bp.sha(data)
    ensure(path.is_file() and digest(path) == sha, 'Отсутствует или изменён файл '+path.name)
    return dict(file=path.relative_to(bp.ROOT).as_posix(), sha256=sha)


def _tag(work, item):
    # A worker may have finished just before an interruption, before its receipt.
    prefix = f"{item['index']:03}-"

    def tags(path):
        return re.findall(r'^SCENE_PROBE ([a-f0-9]{64})\s*$',
                          path.read_text('utf8', errors='replace'), re.M)

    found = [tag for path in work.glob(prefix+'*.log') for tag in tags(path)]
    if not found:
        log = work/(prefix+uuid.uuid4().hex+'.log')
        release.worker(work, item, log)
        found = tags(log)
    ensure(len(found) == 1, 'Нужна одна запись MOSS для фрагмента '+prefix[:3])
    return found[0]


def _piece(work, index, box, gray, prompt, script, create):
    name = f'{index:03}'
    marker = local(work, Path(name+'.json'))
    done = marker.exists()
    ensure(done or create, 'Нет записи о готовности фрагмента '+name)
    x, y, r, b = box
    source = local(work, Path('scans', name+'.png'))
    scan = _pin(source, _png(gray[y:b, x:r]), create and not done)
    item = dict(index=index, size=[r-x, b-y], prompt=prompt, scan=scan['sha256'], action='color')
    tag = release.read(marker)['tag'] if done else _tag(work, item)
    raw, info = release.verify(work, item, tag)
    trial = raw.parent/'trial.json'
    ensure(release.read(trial)['recipe']['script'] == script, 'Изменился обработчик фрагмента MOSS.')
    receipt = dict(index=index, box=box, scan=scan['sha256'], tag=tag, sha256=info['sha256'],
                   padded=list(full_geometry(*item['size'])), weights=info['weights'],
                   native=digest(raw.parent/'native.json'), trial=digest(trial))
    _pin(marker, bp.serialize(receipt), create)
    data = raw.read_bytes()
    ensure(bp.sha(data) == info['sha256'], 'Изменился RAW фрагмента '+name)
    return receipt, bp.pixels(data, 'RGB', item['size'])


def _run(job, row, ctx, generate):
    scan, prompt = row['scan'], ctx['prompt']
    ensure(row['mode'] == 'oversize' and supported(scan['size']), 'Размер не подходит для сборки.')
    if isinstance(prompt,str) and len(prompt)>1024:
        from moss_hex import check
        check(prompt)
    ensure(isinstance(prompt, str) and prompt.strip()
           and not any(s in prompt for s in ('<|', '|>', '\0')), 'Проверьте инструкцию MOSS.')
    job = local(bp.ROOT/'Logs', job.resolve())
    src = local(bp.ROOT/'input', Path(scan['file']))
    data = src.read_bytes()
    ensure(bp.sha(data) == scan['sha256'], 'Изменился исходник.')
    with Image.open(io.BytesIO(data)) as im:
        ensure(list(im.size) == scan['size'] and getattr(im, 'n_frames', 1) == 1
               and im.getexif().get(274, 1) == 1 and 'transparency' not in im.info
               and ('A' not in im.getbands() or im.getchannel('A').getextrema() == (255, 255))
               and not is_coloured(np.asarray(im.convert('RGB'))), 'Нужен непрозрачный серый скан.')
        gray = np.asarray(im.convert('L'))
    if 'restoration' in ctx:
        import scan_restore
        cleaned,mask = scan_restore.read_cache(scan,ctx['restoration'])
        scan_restore.check_bounds(scan,data,cleaned,mask)
        gray = bp.pixels(cleaned,'L',scan['size'])
    boxes, overlap = partition(gray)
    plan = dict(version=VERSION, scan=scan, source=bp.sha(_png(gray)), prompt=fingerprint(prompt),
                boxes=boxes, overlap=overlap, code=release.code(), driver=digest(Path(__file__)))
    key = fingerprint(plan)
    work = local(job, Path('large', key))
    proof = local(work, Path('proof.json'))
    create = generate and not proof.exists()
    if not generate:
        ensure(ctx.get('render', {}).get('recipe') == key, 'Изменился план сборки MOSS.')
    records, pieces = [], []
    script = plan['code']['tools/moss_scene_probe.py']
    for index, box in enumerate(boxes, 1):
        record, pixels = _piece(work, index, box, gray, prompt, script, create)
        ensure(not records or records[0]['weights'] == record['weights'], 'Разные веса MOSS.')
        records.append(record)
        pieces.append(pixels)
    merged, seams = _assemble(scan['size'], boxes, pieces, overlap)
    ensure(digest(src) == scan['sha256'] and release.code() == plan['code']
           and digest(Path(__file__)) == plan['driver'],
           'Во время сборки изменились исходник или обработчик MOSS.')
    raw = _pin(local(work, Path('raw.png')), _png(merged), create)
    report = dict(plan=plan, tiles=records, seams=seams, raw=raw)
    ref = _pin(proof, bp.serialize(report), create)
    receipt = dict(version=VERSION, recipe=key, source=plan['source'], seed=7, steps=30,
                   cfg=3, sampler='er_sde', fan=0, raw=raw['sha256'], proof=ref,
                   tiles=len(records), review=any(s['review'] for s in seams))
    if generate:
        ctx['render'] = receipt
    else:
        ensure(ctx['render'] == receipt, 'Изменилась запись сборки MOSS.')
    return raw


def render(job, row, ctx):
    """Called under the same job lock as the ordinary one-pass renderer."""
    return _run(job, row, ctx, True)


def verify(job, row, ctx):
    """Rebuild in memory and verify the full receipt. No writes or inference."""
    return _run(job, row, ctx, False)
