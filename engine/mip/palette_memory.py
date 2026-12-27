"""One-way pigment evidence for an ordered run. Never read a previous output file."""
from dataclasses import dataclass

import numpy as np

from . import actor_memory as book, moss_light as ml, portrait_context as pc, surface_tint as tint
from .visible_traits import Reader

VERSION = 'palette-memory-1'
WEAR = ('shirt','collared_shirt','tank_top','jacket','suit','dress','armor',
        'cloak','sweater','hoodie','turtleneck','uniform')


@dataclass(frozen=True)
class Memory:
    offset: int = 0
    samples: tuple = ()


def describe(root, gray, portraits, stop=lambda:False):
    if not portraits:
        return [],[]
    features = pc.describe(gray,portraits)
    observations = []
    reader = Reader(root)
    for row in portraits:
        if stop():
            raise InterruptedError('Поиск повторных появлений остановлен')
        observations.append(reader.head(gray,row['head']))
    return features,observations


def _related(rows, index, group):
    r = rows[index]
    for j in group:
        a = rows[j]
        if j==index or min(a['head_score'],a['face_score'])<.53:
            continue
        if a.get('light')!=r.get('light') or (a['page']!=r['page'] and not a.get('light')):
            continue
        if 0<=r['offset']-a['offset']<=16:
            yield j


def _hair(rows, sources, row, sample):
    """Two independent original estimates must support the same hair colour."""
    prior = []
    for j in sources:
        r = rows[j]
        if r.get('pixels',0)<1050 or not r.get('pigment') or r['scatter']>20:
            continue
        if sample['pixels']<370 or abs(sample['tone']-r['tone'])>45:
            continue
        if r['page']==row['page'] and r['pixels']<1.6*sample['pixels']:
            continue
        prior.append(j)
    if len(prior)<2:
        return
    measurements = np.array([rows[j]['pigment'] for j in prior],'f')
    shade = np.median(measurements,axis=0)
    uncertainty = np.median(np.linalg.norm(measurements-shade,axis=1))
    if uncertainty<22 and 6<np.linalg.norm(shade-sample['tint'])<60:
        yield 'hair',prior,shade,.90


def _cloth(rows, sources, index, split, sample, signals):
    """Outfit changes are independent of identity. Never borrow across pages."""
    current = [j for j in sources if j>=split]
    if len(current)<2 or sample['tone']<141 or sample['scatter']>=16:
        return
    compatible = [j for j in current if 'cloth' in rows[j]['observed'] and
                  any(min(signals[index].get(tag,0.),signals[j].get(tag,0.))>.13 for tag in WEAR)]
    if not compatible:
        return
    j = max(compatible,key=lambda j:rows[j]['observed']['cloth']['pixels'])
    main = rows[j]['observed']['cloth']
    if (main['pixels']>max(1100,2.1*sample['pixels']) and abs(main['tone']-sample['tone'])<39 and
            main['scatter']<14 and main['strength']>=169 and sample['strength']>=164):
        shade = np.array(main['tint'],'f')
        if 7<np.linalg.norm(shade-sample['tint'])<54:
            yield 'cloth',[j],shade,.87


def plan(rows, index, group, split, signals):
    row = rows[index]
    if min(row['head_score'],row['face_score'])<.53:
        return
    related = list(_related(rows,index,group))
    if 'hair' in row['observed']:
        yield from _hair(rows,related,row,row['observed']['hair'])
    if 'cloth' in row['observed']:
        yield from _cloth(rows,related,index,split,row['observed']['cloth'],signals)


def _records(history, page, portraits, vectors, traits):
    if len(portraits)>book.GROUP_LIMIT or len(portraits)!=len(vectors) or len(portraits)!=len(traits):
        raise ValueError('Несогласованный набор портретов')
    if len({r['id'] for r in portraits})!=len(portraits) or any(row['page']!=page for row in portraits):
        raise ValueError('Портреты принадлежат другой странице или дублируются')
    current = [dict(p,offset=history.offset+1) for p in portraits]
    previous = [entry for entry in history.samples
                if entry[0]['page']!=page and entry[0]['offset']+16>history.offset]
    # Evict whole pages to avoid suppressing competing identities.
    while len(previous)+len(current)>book.GROUP_LIMIT:
        old = previous[0][0]['offset']
        previous = [e for e in previous if e[0]['offset']!=old]
    samples = previous+list(zip(current,vectors,traits))
    return samples,len(previous)


def _publish(history, samples):
    retain = ('head','face','id','offset','page','frame','head_score','face_score',
              'light','pigment','tone','pixels','scatter','iris','costume','thread')
    return Memory(history.offset+1,tuple(({k:r[k] for k in retain if k in r},v,t) for r,v,t in samples))


def transfer(gray, draft, original, lock, page, portraits, claims, materials, owners, confidence,
             vectors, traits, history, stop=lambda:False):
    """Return a new RGB proposal, evidence and *uncommitted* short-term state."""
    samples,split = _records(history,page,portraits,vectors,traits)
    rows = [r for r,_,_ in samples]
    signals = [t for _,_,t in samples]
    embeddings = [v for _,v,_ in samples]
    groups = []
    if portraits:
        groups = book.cluster(rows,embeddings,pc.affinity([],embeddings),signals)
    image = original.copy()
    luma = ml.luma(original)
    def areas(i):
        return tint.masks(gray,materials,claims,owners,confidence,rows[i],i-split+1)
    for i in range(split,len(rows)):
        if stop():
            raise InterruptedError('Сбор палитры остановлен')
        rows[i]['observed'] = tint.observe(gray,original,luma,areas(i),confidence,lock)
    events = []
    shield = None
    for group in groups:
        if len(group)<2:
            continue
        for i in group:
            if i<split:
                continue
            row = rows[i]
            x,y,r,b = row['head']
            for kind,prior,shade,gain in plan(rows,i,group,split,signals):
                if shield is None:
                    shield = pc.features(gray.shape,portraits)
                origin = np.array(row['observed'][kind]['tint'],'f')
                stats = tint.apply(gray,draft,image,luma,areas(i)[kind],lock,shield,kind,
                                   shade-origin,origin,gain,max(r-x,b-y),stop)
                refs = [dict(id=rows[j]['id'],page=rows[j]['page']) for j in prior]
                events.append(dict(id=row['id'],index=i-split+1,material=kind,references=refs,
                                   target=shade.tolist(),origin=origin.tolist(),**stats))
    if not np.array_equal(image[lock],original[lock]) or not np.array_equal(luma,ml.luma(image)):
        raise ValueError('Нарушена яркость исходного рисунка при переносе цвета')
    report = dict(version=VERSION,tint=tint.VERSION,identity=book.VERSION,status='hypothesis',
                  groups=[[rows[j]['id'] for j in g] for g in groups if any(j>=split for j in g)],
                  observations={r['id']:r['observed'] for r in rows[split:]},events=events)
    return image,report,_publish(history,samples)
