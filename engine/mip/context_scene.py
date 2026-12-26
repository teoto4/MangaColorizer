"""Advisory light cues from grayscale scans. No dialogue, answers or page names."""
import numpy as np
from PIL import Image

from .context_backends import weights

# Complete words in CLIP's English BPE vocabulary. The fixed, audited vocabulary
# keeps the offline runtime independent of a tokenizer or a text service.
VOCAB = dict(a=320, an=550, at=536, black=1449, bright=4852, buildings=8866, city=1305,
             dark=3144, daytime=22830, glowing=18437, illustration=6052, indoor=9546,
             inside=2912, manga=11873, night=930, of=539, outdoors=10469, panel=3724,
             room=1530, scene=3562, set=1167, sky=2390, street=2012, sunlight=17996,
             the=518, white=1579, windows=5437, with_=593)
VOCAB.update({'in':530, 'and':537, 'with':VOCAB.pop('with_')})
PROMPTS = [
    'a manga panel set outdoors at night', 'a manga panel set outdoors in the daytime',
    'a manga panel set inside a room', 'a dark street at night with glowing windows',
    'a bright sky and sunlight', 'an indoor scene',
    'a black and white illustration of a city at night',
    'a black and white illustration of buildings in the daytime',
    'a black and white illustration of a room',
]


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),.0001)


def tensor(gray):
    frame = Image.fromarray(gray).resize((224,224),Image.Resampling.BICUBIC)
    x = np.asarray(frame.convert('RGB'),np.float32)/255
    return ((x-[.48145466,.4578275,.40821073])/
            [.26862954,.26130258,.27577711]).transpose(2,0,1).astype('f')


def cues(root, gray, panels, cache, stop):
    """CPU at page boundaries only. Avoid retaining the 1.2 GB encoder during diffusion."""
    import onnxruntime as rt
    opt = rt.SessionOptions()
    opt.intra_op_num_threads = 4
    opt.log_severity_level = 3
    files = weights(root, ('ltext','lvision'),cache)

    def net(key):
        return rt.InferenceSession(str(files[key]), opt, providers=['CPUExecutionProvider'])

    stamp = ('clip-templates',files['ltext'].stat().st_mtime_ns)
    if stamp not in cache:
        enc = net('ltext')
        ids = [[49406,*[VOCAB[w] for w in s.split()],49407] for s in PROMPTS]
        cache[stamp] = unit(np.stack([enc.run(None,{'input_ids':np.array([a],np.int64)})[0][0]
                                     for a in ids]))
        del enc
    text = cache[stamp]
    vis = net('lvision')
    rows = []
    for panel in panels:
        if stop():
            raise InterruptedError('Scene pass stopped')
        l,t,r,b = panel['rect']
        p = gray[t:b,l:r]
        h,w = p.shape
        top = p[:max(1,round(h*.42)),int(.06*w):max(1,int(.94*w))]
        views = np.stack([tensor(p),tensor(p[:max(1,round(h*.57))])])
        z = unit(vis.run(None,{'pixel_values':views})[0])
        night,day,room = (z@text.T*100).reshape(-1,3).mean(0)
        rows.append(dict(scores=[round(float(n),3) for n in (night,day,room)],
                         dark=round(float((top<75).mean()),3), mean=round(float(p.mean()),2)))
    return rows


def decide(rows, previous=None):
    """Weak night hints need a nearby visual anchor. A bright establishing shot ends carry."""
    lights = []
    for row in rows:
        n,d,r = row['scores']
        if d-n>1.3 and d>=r-.45 and row['mean']>=167 and row['dark']<.22:
            lights.append('daylight')
        elif n-d>1.15 and n>=r-1.6 and row['dark']>=.29 and row['mean']<178:
            lights.append('night')
        elif r-max(n,d)>1 and (row['dark']<.13 or
                              (lights[-1:]==['daylight'] and r-max(n,d)>2)):
            lights.append('interior')
        else:
            lights.append('unknown')
    routes = []
    last = (previous or {}).get('light','unknown')
    segment = (previous or {}).get('segment',0)
    for i,(row,light) in enumerate(zip(rows,lights)):
        n,d,r = row['scores']
        cue = 'direct'
        if light=='unknown':
            cue = 'abstain'
            if (n>d-.3 and row['dark']>=.13 and row['mean']<197 and
                    ('night' in lights[max(0,i-2):i+2] or (i==0 and last=='night'))):
                # Stop at an explicit conflicting panel, including a one-strip insert.
                if (last=='night' or lights[i+1:i+2]==['night']):
                    light,cue = 'night','neighbor'
        if last!=light:
            segment += 1
        strength = (1. if cue=='direct' else .66) if light=='night' else 0.
        routes.append(dict(**row,light=light,segment=segment,strength=strength,cue=cue))
        last = light
    return routes
