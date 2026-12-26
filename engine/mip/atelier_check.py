"""Advisory visual checks, independent from captioning and sampling.

We never modify a frame on the strength of a tag. A missing cue may be
occluded or intentionally changed. Attribute ownership requires a reliable
left/right split and an unambiguous two-way identification.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import visible_traits
from .runtime import digest


VERSION = 'atelier-appearance-1'
# Thresholds frozen on a small synthetic calibration set, then checked on
# new scenes. Eyewear is an exploratory signal with a conservative threshold.
CUT = {'hoop_earrings':.26,'necklace':.34,'beard':.15,'short_hair':.23,
       'long_hair':.38,'red_hair':.32,'glasses':.75,'tears':.15,'smile':.34}
TRACK = tuple(k for k in CUT if k not in ('tears','smile'))
LABEL = {'hoop_earrings':'серьги-кольца','necklace':'кулон или цепочка','beard':'борода',
         'short_hair':'короткие волосы','long_hair':'длинные волосы','red_hair':'рыжие волосы',
         'glasses':'очки','tears':'слёзы','smile':'улыбка'}
OWNER_MARGIN = .04


def observation(reader,im):
    signals = reader.observe(im)
    scores = {k:round(signals[k],5) for k in CUT}
    scores['necklace'] = max(scores['necklace'],round(signals['pendant'],5))
    rgb = np.asarray(im.convert('RGB').resize((64,64)),dtype='f')
    return dict(scores=scores,colour=bool(np.ptp(rgb,axis=-1).mean()>=3))


def ownership(report,width):
    """Match by image evidence rather than by prompt order."""
    if report.get('heads',{}).get('status') in ('extra','unavailable'):
        return None
    expected = report.get('expected')
    faces = report.get('faces',[])
    if report.get('status')!='measured' or expected not in (1,2) or len(faces)!=expected:
        return None
    if len(report['matches'])!=expected:
        return None
    assignment = {}
    if expected==2 and report.get('assignment_margin',0)<OWNER_MARGIN:
        return None
    for hit in report['matches']:
        if not (0<=hit['median']<=.088 and .22<=hit['face_cosine']<=1.00001):
            return None
        face = faces[hit['face']]
        if face.get('probability',0)<.50 or face.get('rotate',0)!=0:
            return None
        x,_,r,_ = face['face']
        center = (x+r)/2
        if expected==1:
            side = 0
        else:
            if abs(center-width/2)<max(.045*width,.27*(r-x)):
                return None
            side = int(center>width/2)
        if side in assignment or hit['reference'] not in range(expected):
            return None
        assignment[side] = hit['reference']
    if sorted(assignment.values())!=list(range(expected)):
        return None
    return [assignment[i] for i in range(expected)]


def visible(row,key,threshold):
    return key in row['scores'] and (key!='red_hair' or row['colour']) and row['scores'][key]>=threshold


def compare(anchors,views,owners):
    notes = []
    for side,owner in enumerate(owners):
        spot = ('left','right')[side] if len(owners)==2 else 'full'
        source = anchors[owner]
        view = views[side]
        for k in TRACK:
            if k=='red_hair' and not (source['colour'] and view['colour']):
                continue
            if (visible(source,k,max(CUT[k],.52)) and
                    view['scores'][k]<min(.11,CUT[k]*.4)):
                notes.append(dict(type='unseen',side=spot,reference=owner,key=k,label=LABEL[k]))
            if len(owners)==2 and source['scores'][k]<.08 and visible(anchors[1-owner],k,.51):
                if visible(view,k,max(CUT[k],.40)):
                    notes.append(dict(type='also_here',side=spot,reference=owner,key=k,label=LABEL[k]))
    return notes


class Auditor:
    def __init__(self,root):
        self.reader = visible_traits.Reader(root)
        self.proof = dict(self.reader.proof,audit=VERSION,audit_code=digest(Path(__file__)))
        self.saved = {}

    def reference(self,path):
        sha = digest(path)
        if sha not in self.saved:
            with Image.open(path) as art:
                self.saved[sha] = observation(self.reader,ImageOps.exif_transpose(art))
        return self.saved[sha]

    def inspect(self,anchors,art,observations,mood='free'):
        owners = ownership(observations,art.width)
        result = dict(status='uncertain',owners=owners,notes=[],version=VERSION)
        if len(anchors)>1 and (not owners or len(owners)!=2):
            return result
        w,h = art.size
        parts = [art] if len(anchors)<=1 else [art.crop((0,0,w//2,h)),art.crop((w//2,0,w,h))]
        views = [observation(self.reader,part) for part in parts]
        result.update(views=views)
        if owners is not None and len(owners)==len(anchors):
            refs = [self.reference(p) for p in anchors]
            result.update(status='observed',references=refs,notes=compare(refs,views,owners))
        elif not anchors:
            result.update(status='sample')
        if (len(parts)==1 and observations.get('expected')==1 and observations.get('count')==1
                and mood in ('tears','smile')):
            result['expression'] = dict(label=LABEL[mood],observed=visible(views[0],mood,CUT[mood]))
        return result
