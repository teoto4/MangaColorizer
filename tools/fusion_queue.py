"""Verify the upcoming donor geometry before resuming the pinned inference job."""
import argparse
from pathlib import Path
import sys

from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from colour_trial import read,checked,check
from mip.runtime import local
from mip import moss_native
from fusion_native import pad_size
import fusion_donors as feed


def preflight(job):
    counts=dict(saved_flux=0,new_flux=0,saved_moss=0,new_moss=0,spreads=0)
    for row in read(job/'pages.json'):
        feed.validate(row)
        if row['colour']:
            continue
        dest=feed.emitted(job,row)
        layer=row['layers'].get('flux')
        saved=dest/'1/flux/flux.json'
        if not layer and saved.exists():
            layer=read(saved)
        size=tuple(row['size'])
        if layer:
            with Image.open(checked(layer)) as im:
                w,h=size
                check(abs(w/h-im.width/im.height)<=.035,'Review existing FLUX geometry. Keep original.')
            counts['saved_flux']+=1
        else:
            w,h=pad_size(size,32)
            check(w*h<=2640*1040 and max(w,h)<=2400,'Native FLUX needs a tiled input')
            counts['new_flux']+=1
        if 'raw' in row['layers'] or (dest/'1/native/native.json').exists() or (dest/'ready.json').exists():
            counts['saved_moss']+=1
        else:
            counts['new_moss']+=1
            if len(moss_native.tiles(*size))>1:
                counts['spreads']+=1
    return counts


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('--check',action='store_true')
    args=cli.parse_args()
    folder=local(ROOT/'Logs',args.job)
    print('source grids',preflight(folder),flush=True)
    if not args.check:
        feed.generate(folder)
