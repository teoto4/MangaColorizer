"""Replay only the new review stage on a frozen set of local chapter PNGs."""
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_chapter import jobs, read_job, paint
import review


def replay(record, target, dest):
    job, before, g, mask = read_job(record)
    if job['chapter']['approved'] or job.get('review', {}).get('patches'):
        raise ValueError(f'Use an automatic, unpatched baseline in {record}')
    target.mkdir()
    t = time.perf_counter()
    job['baseline'] = dict(path=str(record.resolve()), version=job['version'],
                           seconds=job['seconds'], output=job['output'], hash=job['output_hash'])
    job.update(version='1.9', draft=job['output'], draft_hash=job['output_hash'],
               comparison='Surface pass only on frozen PNG', destination=str(dest.resolve()))
    job['config'].update(surface_check=True, save_intermediates=True)
    job.pop('surfaces', None)
    page = dict(job=job, record=target, scene=job.get('review', {}).get('scene', {}),
                parts=[], frames=[], conflicts=[])
    # The input has already had the old review. Do not apply any local patches twice.
    result = review.process(page, paint.read, target/'no-patches')
    if 'surface_error' in job or 'surfaces' not in job:
        raise RuntimeError(job.get('surface_error', 'Surface check skipped'))
    light = lambda im: cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[:, :, 0]
    if np.max(cv2.absdiff(light(before), light(result))) > 3 or np.any(result[mask] != before[mask]):
        raise ValueError('Protected pixels or lightness guard failed')
    path = dest / Path(job['output']).name
    with path.open('xb') as f:
        Image.fromarray(result).save(f, format='PNG')
    elapsed = time.perf_counter() - t
    job.update(output=str(path.resolve()), output_hash=review.digest(path), seconds=elapsed,
               review_seconds=elapsed, ink_errors=0)
    (target/'run.json').write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding='utf8')
    print(path.name, job['surfaces'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('logs', type=Path)
    parser.add_argument('result', type=Path)
    args = parser.parse_args()
    records = jobs(args.baseline)
    if args.logs.exists() or args.result.exists():
        parser.error('Choose unused log and output folder names')
    args.logs.mkdir(parents=True)
    args.result.mkdir(parents=True)
    for record in records:
        replay(record, args.logs/record.name, args.result)
