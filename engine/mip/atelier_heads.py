"""Count recurring head boxes across scales, separately from face identity."""
import numpy as np


VERSION = 'cast-count-1'
SCALES = (640,768,1056)
CUTOFF = .60


def _iou(a,b):
    x,y,r,t = a
    u,v,j,l = b
    inside = max(0,min(r,j)-max(x,u))*max(0,min(t,l)-max(y,v))
    return inside/max((r-x)*(t-y)+(j-u)*(l-v)-inside,1)


def inspect(samples,expected):
    """Count only detections corroborated independently at a second scale."""
    if len(samples)!=len(SCALES) or expected not in (1,2):
        raise ValueError('Недостаточно данных для сверки числа персонажей')
    pool = [(s,r,q) for s,observations in zip(SCALES,samples) for r,q in observations
            if CUTOFF<=q<=1 and r[2]>r[0] and r[3]>r[1]]
    groups = []
    for side,rect,score in sorted(pool,key=lambda p:-p[2]):
        matches = [(_iou(row['rect'],rect),i) for i,row in enumerate(groups)]
        best,i = max(matches,default=(0,None))
        if best<.50:
            groups.append(dict(rect=rect,probability=score,sides=[side]))
        elif side not in groups[i]['sides']:
            groups[i]['sides'].append(side)
    heads = [row for row in groups if len(row['sides'])>=2]
    return dict(version=VERSION,status='extra' if len(heads)>expected else 'no-extra-evidence',
                count=len(heads),expected=expected,boxes=heads)


def observe(net,image,expected=2):
    from . import portrait_context as pc

    gray = np.asarray(image.convert('L'))
    inputs = [list(pc.detect(net,gray,.18,scale))[:9] for scale in SCALES]
    return inspect(inputs,expected)
