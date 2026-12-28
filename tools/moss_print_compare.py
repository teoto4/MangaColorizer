"""Compare two *print palettes* on the very same stored RAW. Never invoke a denoiser."""
import argparse
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]
os.environ['OPENBLAS_NUM_THREADS'] = '3'
import cv2
import numpy as np
from PIL import Image
from mip.runtime import digest, fingerprint, local
from mip import cloth_pigment as pg, cloth_accents, cloth_contracts, moss_light
from mip.wardrobe import check
from moss_author_set import entry, checked, read, write
from moss_author_scores import pixels, metrics, lab
from moss_cloth_audit import Scans
from moss_complexion_review import edges
import moss_author_pigment as installed
import moss_book_paper as paper
import moss_print_transfer as transfer


def fix(path, data):
    if path.exists():
        check(read(path) == data)
    else:
        write(path, data)


def store(dest, rgb):
    with dest.open('xb') as f:
        Image.fromarray(rgb).save(f, format='PNG', compress_level=3)
    return entry(dest)


def libraries(study, adapter):
    lock = read(study/'locked-pilot.json')
    spec = read(checked(lock['verified'], study))
    check(lock['correction'] == 'balanced' and checked(lock['method'], ROOT/'tools') == Path(transfer.__file__))
    model, policy = transfer.library(study, spec)
    card = cloth_contracts.portable(adapter)
    folder = installed.sibling(adapter)
    other, doc = installed.load(folder, card)
    check(policy['profile']['sha256'] == card['head'] and doc['library']['pages'] == len(other['cuts'])-1)
    train = set(card['train']) | {r['sha256'] for r in spec['split']['train']}
    check(len(train) == len(card['train']) + len(spec['split']['train']))
    recipe = dict(primary=entry(folder/'profile.json'), donor=entry(study/'locked-pilot.json'),
                  engine=entry(Path(__file__)), pigments=entry(Path(pg.__file__)), policy=policy,
                  primary_pages=len(other['cuts'])-1, donor_pages=len(model['cuts'])-1)
    return model, other, train, recipe


def compare_colours(g, old, candidate, focus=None):
    """Report amount and direction of change. These aren't accuracy estimates."""
    check(old.shape == candidate.shape == g.shape+(3,))
    u, v = lab(old)[:, :, 1:], lab(candidate)[:, :, 1:]
    c, d = [np.linalg.norm(q, axis=2) for q in (u, v)]
    length = np.linalg.norm(v-u, axis=2)
    mid = (g > 30) & (g < 238)
    strong = mid & (c > 10) & (d > 10)
    moving = (u*v).sum(2) < (.8660254*c*d)
    result = dict(mean_ab=float(length[mid].mean()), ab_over3_pct=100*float((length[mid] > 3).mean()),
                  hue_over30_pct=100*float(moving[strong].mean()) if strong.any() else None,
                  change_pct=100*float((old != candidate).any(2).mean()))
    if focus is not None:
        mask = (focus > .4) & (g > 36) & (g < 226)
        if mask.any():
            result['focus'] = dict(n=int(mask.sum()), before=float(c[mask].mean()), after=float(d[mask].mean()))
    return result


def same_grid(base, new, protected):
    check(new.shape == base.shape and new.dtype == base.dtype == np.uint8 and protected.dtype == bool)
    check(np.array_equal(moss_light.luma(new), moss_light.luma(base)))
    check(not (new[protected] != base[protected]).any() and edges(base, new) == 0)


def fan(source, maps, out, book_keys, model, train, recipe):
    scans = Scans(maps)
    info = read(maps/'plan.json')
    check(info['model'] == recipe['policy']['profile']['sha256'] and
          info['features'] == digest(ROOT/'tools/moss_cloth_encode.py'))
    cases = []
    for key in book_keys:
        path = local(source, Path(key)/'proof.json')
        rec = read(path)
        check(rec['name'] == key and rec['profile']['library'] == recipe['primary'] and
              rec['source']['sha256'] not in train and rec['source'] == scans.rows[scans.ids[rec['source']['file']]])
        cases.append(entry(path))
    fix(out/'experiment.json', dict(recipe=recipe, pages=cases, policy='change-general-palette-only'))
    for src in cases:
        rec = read(checked(src, source))
        key = rec['name']
        if (out/'STOP').exists():
            return
        dest = out/key
        if (dest/'scores.json').exists():
            checked(read(dest/'scores.json')['image'], dest)
            continue
        t0 = time.monotonic()
        g = pixels(checked(rec['scan'], ROOT/'Logs'), 'L')
        idx = scans.ids[rec['source']['file']]
        check(np.array_equal(g, scans.image(idx)))
        tokens, scores = scans.field(idx)
        prior = pixels(checked(rec['before'], ROOT/'Logs'), 'RGB')
        raw_path = checked(rec['raw'], ROOT/'Logs')
        raw = pixels(raw_path, 'RGB')
        stored = rec['steps']['final']['file']
        old = pixels(checked(stored, source), 'RGB')
        guards = 'words-'+fingerprint(dict(scan=rec['scan']['sha256'], recipe=paper.recipe()))[:24]
        word = next(p/guards/'proof.json' for p in (maps.parent, raw_path.parents[2])
                    if (p/guards/'proof.json').is_file())
        ocr = read(word)
        check(ocr['scan'] == rec['scan']['sha256'] and ocr['recipe'] == paper.recipe())
        with Image.open(checked(ocr['sheet'], word.parent)) as sheet:
            protected = (np.array(sheet) > 0) | (g < 14) | (moss_light.luma(prior) < 12)
        check(np.array_equal(prior[protected], old[protected]))
        # Only the donor bank changes. Keep pre-existing matches and abstentions on details.
        focus, peaks = cloth_accents.fields(g.shape, rec['regions'])
        candidate, counts = pg.grade(g, prior, raw, scores, pg.neighbours(model, tokens),
                                     model['curves'], protected, focus, peaks)
        same_grid(prior, candidate, protected)
        check(np.array_equal(moss_light.luma(old), moss_light.luma(candidate)))
        truth = None
        if rec['source']['book'] == 'My_favorite_color':
            with Image.open(local(ROOT/'input', Path(rec['source']['file']))) as f:
                truth = np.array(f.convert('RGB'))
        result = dict(case=src, scan=rec['scan'], raw=rec['raw'], previous=stored,
                      paper=entry(word), precision=counts, protected=int(protected.sum()),
                      change=compare_colours(g, old, candidate, focus),
                      original=metrics(g, old, truth), cross=metrics(g, candidate, truth))
        # Optional detail markers in the archived report are not page-wide metrics.
        check(result['original'] == {k:v for k,v in rec['metrics']['final'].items() if k != 'detail'} and
              result['original']['stroke_pct'] == result['cross']['stroke_pct'])
        dest.mkdir()
        result['image'] = store(dest/'candidate.png', candidate)
        write(dest/'scores.json', result)
        print(key, round(time.monotonic()-t0, 1), result['change'], result['cross'], flush=True)


def whole(source, out, model, other, train, recipe):
    doc = read(source/'plan.json')
    check(doc['study'] == recipe['donor'] and doc['policy'] == recipe['policy'])
    lock = read(checked(doc['study'], ROOT/'Logs'))
    targets = read(checked(lock['verified'], ROOT/'Logs'))['split']['test']
    check([k['source'] for k in doc['samples']] == targets)
    fix(out/'experiment.json', dict(recipe=recipe, plan=entry(source/'plan.json'),
                                   policy='same-locked-balanced-transfer'))
    for num, row in enumerate(doc['samples']):
        folder = source/str(num)/'render'
        if (out/'STOP').exists():
            return
        if not (folder/'accepted.json').is_file():
            print('Pending', num, flush=True)
            continue
        receipt = read(folder/'accepted.json')
        check(receipt['plan'] == entry(source/'plan.json') and receipt['index'] == row['index'] == num and
              receipt['adapter'] == lock['weights'] and row['source']['sha256'] not in train)
        hdr = read(checked(receipt['proof'], folder))
        check(hdr['sha256'] == receipt['raw']['sha256'] and hdr['source'] == row['scan']['sha256'])
        name = Path(row['source']['file']).stem
        dest = local(out, Path(name))
        if (dest/'scores.json').is_file():
            for asset in read(dest/'scores.json')['images'].values():
                checked(asset, ROOT/'Logs')
            continue
        scan = pixels(checked(row['scan'], source), 'L')
        raw = pixels(checked(receipt['raw'], folder), 'RGB')
        with np.load(checked(row['field'], source), allow_pickle=False) as arrays:
            tokens = arrays['tokens'].astype('f')
            scores = arrays['scores'].astype('f')
        dest.mkdir()
        imgs = {'raw': raw}
        files = {'raw': receipt['raw']}
        for key, bank in [('matched', model), ('foreign', other)]:
            pic = transfer.transfer(scan, raw, tokens, scores, bank, lock['correction'])
            same_grid(raw, pic, (scan < 24) | (scan >= 244))
            imgs[key] = pic
            files[key] = store(dest/(key+'.png'), pic)
        # Read the print only after all predictions are saved.
        truth = pixels(checked(row['source'], ROOT/'Logs'), 'RGB')
        check(np.array_equal(np.array(Image.fromarray(truth).convert('L')), scan))
        evidence = {k:metrics(scan, rgb, truth) for k, rgb in imgs.items()}
        result = dict(receipt=entry(folder/'accepted.json'), scan=row['scan'], images=files, truth=row['source'],
                      elapsed=hdr['elapsed'], peak=hdr['receipt']['peak_torch_mib'], metrics=evidence)
        write(dest/'scores.json', result)
        print(name, [(k,v['ab_error'],v['de76'],v['missed_pct']) for k,v in evidence.items()], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study', type=Path)
    cli.add_argument('source', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--profile', type=Path, default=Path('author02-ready'))
    cli.add_argument('--maps', type=Path)
    cli.add_argument('--pages', nargs='+')
    opts = cli.parse_args()
    cv2.setNumThreads(3)
    logs = ROOT/'Logs'
    study = local(logs, opts.study)
    src, dest = local(logs, opts.source), local(logs, opts.output)
    dest.mkdir(exist_ok=True, parents=True)
    bank, alt, training, spec = libraries(study, local(ROOT/'models/moss-author', opts.profile))
    if opts.maps:
        check(opts.pages and len(opts.pages) == len(set(opts.pages)))
        fan(src, local(logs, opts.maps), dest, opts.pages, bank, training, spec)
    else:
        check(not opts.pages)
        whole(src, dest, bank, alt, training, spec)
