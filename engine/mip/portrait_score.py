"""Independent, advisory cues for illustrations. No automatic confirmations."""
import itertools
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import context_backends, portrait_context as pc, studio_acting
from .runtime import digest


VERSION = 'portrait-score-2'


def orientation(rows,turn,expected):
    """Prefer natural hair over forehead, never optimize for a reference match."""
    score = 0.
    plausible = 0
    for row in rows[:expected]:
        _,a,_,b = row['face']
        _,t,_,y = row['head']
        vertical = (.5*(a+b)-t)/max(y-t,1)
        quality = row['face_score']*row['head_score']
        if vertical>.52 and quality>.34:
            plausible += 1
        score += quality + .85*min(.18,max(-.2,vertical-.50))
    return score+(.065*len(rows[:expected]) if turn==0 else 0),plausible


class Reader:
    """Hold only CPU ONNX sessions and in-memory features for this request."""
    def __init__(self,root):
        self.root = root
        paths = context_backends.weights(root,('face','head'),{},pack='portraits')
        self.face = pc.detector(paths['face'])
        self.head = pc.detector(paths['head'])
        self.tags = pc.detector(root/'engine/studio_runtime/comfy/models/analysis/animeface.onnx')
        self.cache = {}

    def detect(self,gray,side=1056):
        faces = list(pc.detect(self.face,gray,.37,side))[:8]
        if not faces:
            return []
        heads = list(pc.detect(self.head,gray,.34,side))[:8]
        return list(pc.pair(faces,heads,[],'image'))

    def extract(self,path,expected=1):
        """Retry sideways/upside-down faces without moving the rendered page."""
        key = (digest(Path(path)),expected)
        if key in self.cache:
            return self.cache[key]
        with Image.open(path) as im:
            rgb = np.array(ImageOps.exif_transpose(im).convert('RGB'))
        gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        runs = []
        for turn in (0,2,1,3):
            img = np.rot90(gray,turn).copy()
            scales = (768,1056) if expected>1 else (1056,768)
            for side in scales:
                rows = self.detect(img,side)
                if not rows:
                    continue
                score,plausible = orientation(rows,turn,expected)
                runs.append((score,turn,rows))
                if plausible>=expected:
                    break
            if turn==0 and rows and plausible>=expected and score>.58*expected:
                break
        if not runs:
            self.cache[key] = []
            return []
        _,turn,rows = max(runs,key=lambda v:v[0])
        img = np.rot90(gray,turn).copy()
        art = Image.fromarray(np.rot90(rgb,turn))
        rows = sorted(rows[:4],key=lambda row:row['face'][0])
        vectors = pc.describe(img,rows)
        pixels = []
        for row in rows:
            anchor = art.crop(row['head'])
            square = ImageOps.pad(anchor,(224,224),method=Image.Resampling.BICUBIC,color='white')
            pixels.append(np.asarray(square,'f')/127.5-1.)
        feats,logits,_ = self.tags.run(None,{'pixel_values':np.stack(pixels).transpose(0,3,1,2)})
        probs = 1/(1+np.exp(-np.clip(logits,-40,40)))
        feats = feats/np.maximum(np.linalg.norm(feats,axis=1,keepdims=True),1e-8)
        out = []
        for r,v,f,p in zip(rows,vectors,feats,probs):
            hints = {cue:round(float(p[list(ix)].max()),4) for cue,ix in studio_acting.TAGS.items()}
            out.append(dict(vector=v,embedding=f,head=r['head'],face=r['face'],rotate=turn*90,
                            probability=r['face_score'],cues=hints))
        self.cache[key] = out
        return out

    def compare(self,refs,image,expected=None):
        anchors = [self.extract(p) for p in refs]
        expected = len(refs) or expected or 1
        current = self.extract(image,expected)
        summary = dict(faces=[{k:v for k,v in row.items() if k not in ('vector','embedding')} for row in current],
                       count=len(current),expected=expected,version=VERSION,status='unverified')
        if not refs:
            return summary
        if not all(len(a)==1 for a in anchors) or len(anchors)!=len(current):
            return dict(summary,status='face-count')
        matrix = pc.affinity([a[0]['vector'] for a in anchors],[s['vector'] for s in current])
        n = len(anchors)
        dist = matrix[:,:n,n:]
        if not np.isfinite(dist).all():
            raise ValueError('Bad character distance')
        options = sorted((sum(np.median(dist[:,i,x]) for i,x in enumerate(order)),order)
                         for order in itertools.permutations(range(n)))
        matches = []
        for i,j in enumerate(options[0][1]):
            cos = float(anchors[i][0]['embedding'] @ current[j]['embedding'])
            matches.append(dict(reference=i,face=j,distances=dist[:,i,j].round(5).tolist(),
                                median=round(float(np.median(dist[:,i,j])),5),face_cosine=round(cos,5)))
        if len(options)>1:
            summary['assignment_margin'] = round(float(options[1][0]-options[0][0]),5)
        return dict(summary,status='measured',matches=matches)
