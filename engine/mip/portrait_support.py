"""One-way support for partial, tilted views. They never enter identity memory."""
import numpy as np
from PIL import Image

import semantic
from . import actor_memory as book, portrait_context as pc

VERSION = 'partial-support-1'


def observations(gray, fragments, reader, stop=lambda:False):
    """Match the four whole drawings. Turning the patch does not change the scan."""
    samples = []
    for row in fragments:
        if stop():
            raise InterruptedError('Поиск фрагментов остановлен')
        crop = semantic.crop(gray,row['head'])
        if min(crop.shape)<35:
            continue
        patches = [np.ascontiguousarray(np.rot90(crop,i)) for i in range(4)]
        tags = [reader.observe(Image.fromarray(p)) for p in patches]
        samples.append((row,semantic.identity_features(patches),tags))
    return samples


def candidates(records, probe, groups):
    """Compare every orientation with every full portrait from this block."""
    row,v,traits = probe
    if len(records)<3:
        return []
    f = np.stack([e[1] for e in records])
    t = [e[2] for e in records]
    # The same head is the query for all four independent portrait crops.
    queries = np.repeat(v[:,None,:],4,axis=1)
    n = len(records)
    distance = pc.affinity(f,queries)[:,:n,n:]
    def normalize(x):
        return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-6)
    cosine = (normalize(f[:,[0,2,3],:])@normalize(v).T).mean(1)
    visible = book.appearance_delta(t+traits)[:n,n:]
    score = .65*np.median(distance,axis=0)+.17*(1-cosine)+1.9*visible
    if not np.isfinite(score).all():
        raise ValueError('Некорректная оценка поворота')
    table = []
    index = {x:i for i,g in enumerate(groups) for x in g}
    for i,(r,_,_) in enumerate(records):
        if book.conflict(row,r) or min(r['face_score'],r['head_score'])<.53:
            continue
        turn = int(score[i].argmin())
        table.append(dict(id=r['id'],page=r['page'],index=i,group=index[i],turn=turn,
                          cost=round(float(score[i,turn]),6)))
    return sorted(table,key=lambda p:p['cost'])


def decide(table):
    """Require corroboration. A crowd does not acquire the nearest hero's palette."""
    if not table or table[0]['cost']>=.072:
        return []
    best = table[0]
    group = best['group']
    if any(v['group']!=group and v['cost']<best['cost']+.01 for v in table):
        return []
    matches = [v for v in table if v['group']==group and v['cost']<.09]
    if len({v['id'] for v in matches})<3 or len({v['page'] for v in matches})<2:
        return []
    return matches


def assess(memory, probes):
    if not probes:
        return []
    entries = memory.samples
    if len(entries)<3:
        return [dict(row,id_candidates=[]) for row,_,_ in probes]
    rows,vectors,signals = zip(*entries)
    groups = book.cluster(rows,vectors,pc.affinity([],vectors),signals)
    result = []
    for probe in probes:
        table = candidates(entries,probe,groups)
        supported = decide(table)
        result.append(dict(probe[0],id_candidates=[dict(id=v['id'],page=v['page'],
                           cost=v['cost'],turn=v['turn']) for v in supported]))
    return result
