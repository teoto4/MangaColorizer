"""Verify the upcoming donor geometry before resuming the pinned inference job."""
import argparse
from pathlib import Path
import sys
import time

from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from colour_trial import read,checked,check
from mip.runtime import local
import fusion_donors as feed
import acquire_fusion as acquire


def side_for(size,requested=1152):
    # sd.cpp rounds to 32. The joiner will reject aspect error above .035.
    w,h=size
    candidates=[]
    for side in range(1024,1281,32):
        u,v=(max(32,round(d*side/max(w,h)/32)*32) for d in (w,h))
        error=abs(w/h-u/v)
        if side==requested and error<=.035:
            return requested
        if error<.015:
            candidates.append((abs(side-requested),-side))
    check(candidates,'No compatible FLUX grid under the working budget')
    return -min(candidates)[1]


def preflight(job):
    exceptional=[]
    for row in read(job/'pages.json'):
        feed.validate(row)
        if row['colour']:
            continue
        dest=feed.emitted(job,row)
        layer=row['layers'].get('flux')
        saved=dest/'1/flux/flux.json'
        if not layer and saved.exists():
            layer=read(saved)
        if layer:
            with Image.open(checked(layer)) as im:
                w,h=row['size']
                check(abs(w/h-im.width/im.height)<=.035,'Review existing FLUX geometry. Keep original.')
        else:
            side=side_for(row['size'])
            if side!=1152:
                exceptional.append((row,side))
    return exceptional


def run(job,dry_run=False):
    candidates=preflight(job)
    print('alternative aspect grids',[(r['folder'],s) for r,s in candidates],flush=True)
    if dry_run:
        return
    signature=None
    for row,side in candidates:
        if (job/'PAUSE').exists():
            return
        dest=feed.emitted(job,row)
        item=feed.setup(dest,row)
        where=dest/'1/flux'
        check(not where.exists(),'Inspect incomplete output before restarting')
        if signature is None:
            signature=acquire.flux_signature()
        acquire.acquire_flux(where,item['scan'],dict(signature,side=side))
        verify=acquire.receipt(item,where,'flux')
        check(verify['params']['side']==side)
        print(time.strftime('%H:%M:%S'),row['folder'],'FLUX verified',side,flush=True)
    feed.generate(job)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('--check',action='store_true')
    args=cli.parse_args()
    run(local(ROOT/'Logs',args.job),args.check)
