"""Experiment only. Transfer large-scale light from an aligned candidate without its marks."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))
from mip import color_engine as ce, context_backends as back, context_color as color
from mip.runtime import digest
import paint


def light_field(gray,rgb,job,labels,source):
    donor,conf,reg = back.align(gray,source)
    full = ce.protected(gray,job)|ce.lettering(gray,job)
    mid = lambda x:cv2.cvtColor(x,cv2.COLOR_RGB2GRAY).astype('f')
    old,raw = mid(rgb),mid(donor)
    delta = np.clip(raw-old,-110,64)
    weight = (.3+.7*conf)*((gray>42)&~full)
    field = np.zeros_like(old)
    for panel in job['color_panels']:
        l,t,r,b = panel['rect']
        crop = np.s_[t:b,l:r]
        f = weight[crop]
        radius = max(13,round(.025*min(b-t,r-l)))

        def smooth(u):
            low = cv2.resize(u,(max(2,(r-l)//6),max(2,(b-t)//6)),interpolation=cv2.INTER_AREA)
            return cv2.resize(cv2.GaussianBlur(low,(0,0),radius/6),(r-l,b-t),interpolation=cv2.INTER_LINEAR)

        avg = smooth(f)
        tone = smooth(f*delta[crop])/np.maximum(.24,avg)
        gate = np.clip((avg-.12)/.3,0,1)
        dist = cv2.distanceTransform(np.pad(np.ones_like(f,'uint8'),1),cv2.DIST_L2,3)[1:-1,1:-1]
        field[crop] = tone*gate*np.minimum(1,dist/max(12,radius))
    factor = np.clip((gray.astype('f')-33)/100,0,1)*np.clip((255.-gray)/30,.38,1)
    fade = np.clip(field*factor*np.where(labels==color.SKIN,.69,.78),-56,31)
    fade[full] = 0
    return old,fade,full,reg


def experiment(gray,rgb,job,labels,source):
    old,fade,full,reg = light_field(gray,rgb,job,labels,source)
    panels = list(job['color_panels'])
    panels.append(dict(id='whole-page',rect=[0,0,gray.shape[1],gray.shape[0]]))
    attempts = []
    for strength in [1.,.60,.42,.25,.10]:
        proposed = ce.project(rgb,np.rint(old+strength*fade).clip(0,255))
        keep = full|(gray<=32)|(np.abs(strength*fade)<.5)
        proposed[keep] = rgb[keep]
        checks = ce.validate(gray,rgb,proposed,full,panels,'precise')
        rejected = [p['panel'] for p in checks if p['fallback']]
        attempts.append(dict(strength=strength,failed=rejected))
        if not rejected:
            return proposed,dict(alignment=reg,attempts=attempts,checks=checks,strength=strength)
    return rgb,dict(alignment=reg,attempts=attempts,strength=0.)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','context','materials','donor','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    job = json.loads(args.run.read_text('utf-8-sig'))
    if digest(Path(job['source']))!=job['source_hash']:
        raise ValueError('Source file changed')
    if args.output.suffix.lower()!='.png' or args.output.with_suffix('.json').exists():
        raise ValueError('Choose an unused PNG output')
    gray = paint.read(job['source'])
    def rgb(path):
        with Image.open(path) as im:
            return np.array(im.convert('RGB'))
    result,report = experiment(gray,rgb(args.context),job,np.array(Image.open(args.materials)),
                               rgb(args.donor))
    report.update(context=digest(args.context),donor=digest(args.donor),source=job['source_hash'])
    with args.output.open('xb') as fp:
        Image.fromarray(result).save(fp,format='PNG')
    with args.output.with_suffix('.json').open('x',encoding='utf8') as fp:
        json.dump(report,fp,indent=2,allow_nan=False)
    print(args.output.name,report['strength'])
