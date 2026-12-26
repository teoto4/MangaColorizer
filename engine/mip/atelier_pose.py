"""One explicit 17-point skeleton for a square illustration.

The reference provides identity. This module carries only geometry. Estimates
stay editable and are never written back to the character or source chapter.
"""
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .runtime import digest

LINKS = ((5,7),(7,9),(6,8),(8,10),(11,13),(13,15),(12,14),(14,16),
         (5,6),(11,12),(5,11),(6,12),(0,5),(0,6))
WIDTHS = {'bold':(22,11),'medium':(8,6),'fine':(2,3)}


@lru_cache(maxsize=1)
def registry():
    return json.loads((Path(__file__).resolve().parents[2]/'Config/atelier-pose.json').read_text('utf-8-sig'))


def menu():
    items = registry()
    return dict(templates=items['templates'],links=LINKS,version=items['version'])


def validate(body):
    if not isinstance(body,dict) or set(body)-{'source','points','weight','stroke'}:
        raise ValueError('Неизвестный параметр схемы тела.')
    name = body.get('source','custom')
    templates = registry()['templates']
    if not isinstance(name,str) or (name!='custom' and name not in templates):
        raise ValueError('Неизвестная поза.')
    points = body.get('points',templates.get(name,{}).get('joints'))
    if (not isinstance(points,list) or len(points)!=17 or
            not all(isinstance(p,list) and len(p)==2 and all(type(v)==int and 0<=v<1024 for v in p) for p in points)):
        raise ValueError('Для схемы нужно 17 пар координат внутри квадрата.')
    if any(max(abs(points[a][i]-points[b][i]) for i in (0,1))<3 for a,b in LINKS):
        raise ValueError('Раздвиньте совпадающие точки позы.')
    stroke = body.get('stroke','bold')
    weight = body.get('weight',100)
    if not isinstance(stroke,str) or stroke not in WIDTHS or type(weight)!=int or not 40<=weight<=150:
        raise ValueError('Проверьте толщину линий и силу позы.')
    return dict(source=name,points=[p.copy() for p in points],weight=weight,stroke=stroke)


def draw(body):
    pos = body['points']
    image = np.zeros((1024,1024,3),np.uint8)
    width,dot = WIDTHS[body['stroke']]
    for i,(l,r) in enumerate(LINKS):
        if i<12:
            hsv = np.uint8([[[15*i,255,255]]])
            color = tuple(int(c) for c in cv2.cvtColor(hsv,cv2.COLOR_HSV2RGB)[0,0])
        else:
            color = ((180,180,180) if i==12 else (220,220,220))
        cv2.line(image,pos[l],pos[r],color,width)
    for xy in pos:
        cv2.circle(image,xy,dot,(255,255,255),-1)
    return Image.fromarray(image)


def prepare(body,folder):
    path = folder/'body.png'
    with path.open('xb') as f:
        draw(body).save(f,'PNG')
    cfg = registry()
    return dict(sha256=digest(path),model=cfg['adapter']['sha256'],strength=body['weight']/100,
                version=cfg['version'],size=1024)


def check(source,job,sha):
    meta = json.loads(source.with_suffix('.body.json').read_text('utf-8-sig'))
    if (meta['sha256']!=sha or meta['pose']!=job['body']['sha256'] or meta['adapter']!=job['body']['model']
            or meta['layers']!=508 or meta['projections']!=meta['calls'] or meta['calls']<job['steps']-1):
        raise ValueError('Не подтверждено управление позой.')
    return meta


def detect(im):
    """Select by keypoint visibility. Never fit the prediction to the goal."""
    import pose
    gray = np.asarray(im.convert('L'))
    box = [0,0,*im.size]
    limbs = np.arange(5,17)
    def score(row):
        angle,guess = row
        return float(np.clip(guess[limbs,2],0,.85).sum())+2*(angle==0)
    return max([(0,pose.skeleton(gray,box))]+[(angle,pose.rotated(gray,box,angle)) for angle in (-90,90,180)],
               key=score)


def measure(im,body):
    angle,found = detect(im)
    target = np.asarray(body['points'],'f')*np.float32(im.size)/1024
    error = np.linalg.norm(found[5:,:2]-target[5:],axis=1)/max(im.size)
    visible = found[5:,2]>=.36
    ok = visible & (error<=.085)
    return dict(version='limb12-085-v1',visible=int(visible.sum()),hits=int(ok.sum()),of=12,
                limbs=['hit' if good else 'miss' if seen else 'absent' for good,seen in zip(ok,visible)],
                estimate=angle,penalty=round(float(np.minimum(np.where(visible,error,1),.29).mean()),4),
                points=[[int(round(x)),int(round(y)),round(float(q),3)] for x,y,q in found])


def transfer(im):
    angle,kp = detect(im)
    if int((kp[5:,2]>=.36).sum())<9:
        raise ValueError('Видно слишком мало суставов. Попробуйте кадр с одной фигурой в полный рост.')
    # Fit the whole source into the square, padding the short dimension.
    data = (kp[:,:2]-np.float32(im.size)/2)*(1024/max(im.size))+512
    pts = np.rint(data).clip(0,1023).astype(int).tolist()
    checked = validate({'points':pts})
    return dict(body=checked,rotation=angle,uncertain=np.flatnonzero(kp[:,2]<.36).tolist())
