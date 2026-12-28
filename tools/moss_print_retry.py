"""Audit only no-op print transfers. Standalone CPU process, no edits to the locked study."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import local
from mip.wardrobe import check
from mip import cloth_piece_blend, cloth_colour, cloth_tones
from moss_author_set import entry, checked, read, write
from moss_author_scores import pixels, metrics
from moss_print_compare import store, same_grid
from moss_print_proof import hold_tone
import moss_print_transfer as transfer


def settle(original, requested):
    """Retry a global veto only. Unchanged pixels never become eligible."""
    old, count = cloth_tones.seams(original, requested)
    active = np.any(original != requested, axis=2)
    result = dict(initial=int(count), proposed=int(active.sum()), retry=False)
    if not count or not active.any() or not np.array_equal(old, original):
        return old, result
    groups = cloth_piece_blend.coherent(cloth_colour.linear_lab(original))
    updated, stats = cloth_piece_blend.settle(original, requested, active, groups)
    same_grid(original, updated, ~active)
    result.update(retry=True, dropped=stats['reverted'], changed=int(np.any(original != updated, axis=2).sum()))
    return updated, result


def audit(source, dest):
    exp = read(source/'experiment.json')
    plan = read(checked(exp['plan'], ROOT/'Logs'))
    lockpath = checked(plan['study'], ROOT/'Logs')
    lock = read(lockpath)
    check(entry(Path(transfer.__file__)) == lock['method'] and lock['correction'] == 'balanced')
    stamp = dict(program=entry(Path(__file__)), experiment=entry(source/'experiment.json'),
                 settle=entry(Path(cloth_piece_blend.__file__)))
    model = None
    results = []
    for sample in plan['samples']:
        key = Path(sample['source']['file']).stem
        scores = local(source, Path(key)/'scores.json')
        info = read(scores)
        check(info['scan'] == sample['scan'] and info['truth'] == sample['source'])
        original = pixels(checked(info['images']['raw'], ROOT/'Logs'), 'RGB')
        matched = pixels(checked(info['images']['matched'], source), 'RGB')
        row = dict(key=key, base=entry(scores), identical=np.array_equal(original, matched))
        if row['identical']:
            if model is None:
                model, policy = transfer.library(lockpath.parent, read(checked(lock['verified'], lockpath.parent)))
                check(policy == plan['policy'])
            g = pixels(checked(sample['scan'], ROOT/'Logs'), 'L')
            with np.load(checked(sample['field'], ROOT/'Logs'), allow_pickle=False) as f:
                tokens = f['tokens'].astype('f')
                scores = f['scores'].astype('f')
            def inspect(src, candidate):
                updated, stats = settle(src, candidate)
                row['inspection'] = stats
                return updated, stats['initial']
            # Keep the original algorithm and its locked hash. Substitute only its final seam guard.
            with patch.object(transfer, 'cloth_tones', SimpleNamespace(seams=inspect)):
                result = transfer.transfer(g, original, tokens, scores, model, lock['correction'])
            same_grid(original, result, (g<24) | (g>=244))
            if row['inspection']['retry']:
                precise = hold_tone(g, result)
                row.update(image=store(dest/(key+'.png'), result),
                           precise=store(dest/(key+'-precise.png'), precise))
                truth = pixels(checked(sample['source'], ROOT/'Logs'), 'RGB')
                row.update(metrics=metrics(g,result,truth), proof=metrics(g,precise,truth))
        results.append(row)
        print(key, row.get('inspection','unchanged protocol'), row.get('metrics',{}), flush=True)
    write(dest/'report.json',dict(stamp=stamp, pages=results))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path)
    cli.add_argument('dest', type=Path)
    args = cli.parse_args()
    output = local(ROOT/'Logs', args.dest)
    output.mkdir(exist_ok=False, parents=True)
    audit(local(ROOT/'Logs', args.source), output)
