"""Veto weakly supported short marks in an existing story_ink preview."""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'), str(ROOT/'tools')]

import story_ink as ink
from mip.runtime import digest, local
from registration import gradients


def confirm(scan, raw, preview):
    """Keep or revert each connected change as a unit. Never add new ink."""
    if (scan.dtype != np.uint8 or scan.ndim != 2 or raw.shape != scan.shape + (3,)
            or preview.shape != raw.shape or raw.dtype != np.uint8 or preview.dtype != np.uint8):
        raise ValueError('Expected native L scan and two RGB images')
    changed = np.any(raw != preview, axis=2)
    if not changed.any():
        return preview.copy()
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.uint8(changed), connectivity=8)
    ids = labels[changed]

    def sums(values):
        return np.bincount(ids, values, minlength=count)

    a = gradients(scan)[changed]
    b = gradients(cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY))[changed]
    energy = np.sqrt(sums((a*a).sum(1)) * sums((b*b).sum(1)))
    agreement = sums((a*b).sum(1)) / np.maximum(energy, .001)
    # Smaller than the competition window: insist on directional support in RAW.
    reject = (np.max(stats[:, 2:4], axis=1) < 17) & (agreement < .50)
    reject[0] = False
    revert = reject[labels]
    page = preview.copy()
    page[revert] = raw[revert]
    return page


def check(job, preview, output):
    receipt = ink.release.read(local(preview, Path('receipt.json')))
    if receipt['version'] != ink.ink_restore.VERSION:
        raise ValueError('Expected an ink preview')
    n = receipt['number']
    scan, rgb, inputs = ink._inputs(job, n, dict(n=n, source=receipt['source'], raw=receipt['raw']))
    if any(receipt[k] != v for k, v in inputs.items()):
        raise ValueError('Inconsistent release metadata')
    trial = ink._image(local(preview, Path('page.png')), receipt['page'], inputs['size'], 'RGB')
    page = confirm(scan, rgb, trial)
    delta = cv2.absdiff(rgb, page).max(axis=2)
    encoded, change = ink._png(page), ink._png(delta)
    info = dict(inputs, version='selective-ink-check/1', script=digest(Path(__file__)),
                registration=digest(ROOT/'engine/registration.py'), preview=receipt['page'],
                guard=receipt['guard'], page=ink._hash(encoded), change=ink._hash(change),
                reverted=int(np.any(trial != page, axis=2).sum()), changed=int(np.count_nonzero(delta)))
    output.mkdir(parents=True, exist_ok=False)
    ink.release.exclusive(output/'page.png', encoded)
    ink.release.exclusive(output/'change.png', change)
    ink.release.write(output/'receipt.json', info)
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True, help='Completed job, relative to Logs')
    parser.add_argument('--preview', type=Path, required=True, help='Ink preview under Result')
    parser.add_argument('--out', type=Path, required=True, help='New directory under Result')
    args = parser.parse_args()
    cv2.setNumThreads(3)
    print(check(local(ROOT/'Logs', args.job), local(ROOT/'Result', args.preview),
                local(ROOT/'Result', args.out)))
