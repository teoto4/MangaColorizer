"""Independent check of original-tone compositing on grayscale conversions of colour prints.

A clean tonal source is required. This is deliberately separate from the book launcher:
a screened manga scan need not have the same luminance as a colour print.
"""
import argparse
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]
from mip.runtime import local
from mip import moss_light as ml, press_light
from mip.wardrobe import check
from moss_author_set import entry, checked, read, write
from moss_author_scores import pixels, metrics, average, lab


def hold_tone(gray, rgb):
    """Use only the predicted colour residual. Keep the entire scan grid and exact Y."""
    check(gray.ndim == 2 and rgb.shape == gray.shape+(3,) and gray.dtype == rgb.dtype == np.uint8)
    y = gray.astype('f')
    uv = rgb.astype('f')-ml.luma(rgb)[:, :, None]
    # Scale the fit locally. Sharp lateral hue boundaries are not local noise.
    smooth = ml.guided(y, uv, r=3, eps=100.)
    delta = smooth-uv
    gain = .65*np.clip(1.-np.linalg.norm(delta, axis=2)/22., 0, 1)
    tint = uv + delta*gain[:, :, None]
    tint -= np.sum(tint*np.float32([.299, .587, .114]), axis=2, keepdims=True)
    image = press_light.exact(ml.gamut_map(y, tint), y)
    check(np.array_equal(ml.luma(image), gray))
    return image


def diagnostics(gray, rgb, target):
    """Colour errors at original edges, false tints on neutral print, flecks on flat print."""
    check(rgb.shape == target.shape == gray.shape+(3,))
    goal = lab(target)
    current = lab(rgb)
    chroma = np.linalg.norm(goal[:, :, 1:], axis=2)
    s = np.linalg.norm(current[:, :, 1:], axis=2)
    err = np.linalg.norm(current[:, :, 1:]-goal[:, :, 1:], axis=2)
    strong = cv2.Canny(cv2.GaussianBlur(gray, (3,3), .8), 50, 125)
    edge = cv2.dilate(strong, np.ones((5,5), np.uint8)) > 0
    neutral = edge & (chroma < 4)
    flat = np.ones(gray.shape, bool)
    for channel in cv2.split(goal):
        flat &= (cv2.dilate(channel, np.ones((5,5), np.uint8)) -
                 cv2.erode(channel, np.ones((5,5), np.uint8))) < 3
    c = current[:, :, 1:]
    noise = np.linalg.norm(c - cv2.blur(c, (5,5)), axis=2)
    return dict(edge_n=int(edge.sum()), neutral_n=int(neutral.sum()), flat_n=int(flat.sum()),
                edge_ab=average(err[edge]), neutral_edge_tint=average(100.*(s[neutral] > 10)),
                flat_noise=average(noise[flat]))


def compose(source, out):
    src_plan = read(source/'experiment.json')
    plan = read(checked(src_plan['plan'], ROOT/'Logs'))
    for sample in plan['samples']:
        key = Path(sample['source']['file']).stem
        path = source/key/'scores.json'
        if not path.is_file():
            print('Pending', key)
            continue
        dest = out/key
        rec = read(path)
        check(rec['truth'] == sample['source'] and rec['scan'] == sample['scan'])
        stamp = dict(input=entry(path), program=entry(Path(__file__)), plan=entry(source/'experiment.json'),
                     method=[entry(Path(m.__file__)) for m in (ml, press_light)])
        ready = dest/'proof.json'
        if ready.is_file():
            past = read(ready)
            check(past['stamp'] == stamp)
            checked(past['image'], dest)
            continue
        g = pixels(checked(rec['scan'], ROOT/'Logs'), 'L')
        prior = pixels(checked(rec['images']['matched'], source), 'RGB')
        result = hold_tone(g, prior)
        dest.mkdir()
        image = dest/'precise.png'
        with image.open('xb') as f:
            Image.fromarray(result).save(f, format='PNG', compress_level=3)
        check(np.array_equal(ml.luma(pixels(image, 'RGB')), g))
        # As in the original comparison, load the answer only after the prediction is written.
        truth = pixels(checked(sample['source'], ROOT/'Logs'), 'RGB')
        scores = metrics(g, result, truth)
        analysis = {k:diagnostics(g, im, truth) for k,im in [('before',prior),('after',result)]}
        write(ready, dict(stamp=stamp, image=entry(image), metrics=scores, checks=analysis))
        print(key, scores['ab_error'], scores['de76'], scores['missed_pct'], analysis, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    cv2.setNumThreads(3)
    output = local(ROOT/'Logs', args.output)
    output.mkdir(exist_ok=True, parents=True)
    compose(local(ROOT/'Logs', args.source), output)
