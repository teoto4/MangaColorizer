"""Short-lived chapter identities inferred exclusively from original art.

A cluster is evidence to inspect. Callers must still prove material ownership,
applicability of the lighting and reliability of the pigment before reuse.
"""
from heapq import heappush, heappop
from itertools import combinations

import numpy as np

from .visible_traits import APPEARANCE


VERSION = 'portrait-groups-1'
GROUP_LIMIT = 96
WEIGHTS = {'shape':.088,'length':.036,'fringe':.018,'face':.028,'wear':.027}


def appearance_delta(observations):
    """Missing attributes carry no penalty. Compare distributions only where
    both crops offered evidence for the same family of attributes.
    """
    n = len(observations)
    penalty = np.zeros((n,n),'f')
    for group,weight in WEIGHTS.items():
        scores = np.asarray([[r.get(k,0.) for k in APPEARANCE[group]] for r in observations],'f')
        if not np.isfinite(scores).all() or scores.min()<0 or scores.max()>1:
            raise ValueError('Bad appearance observation')
        shape = group=='shape'
        clipped = (scores-(.015 if shape else .04)).clip(0,1)**.70
        active = np.sqrt(clipped/clipped.sum(axis=1,keepdims=True).clip(.0001))
        strength = (scores.max(axis=1)/(.18 if shape else .55)).clip(0,1)**.64
        shared = strength[:,None]*strength[None,:]
        penalty += weight*shared*(.81-active@active.T)
    return penalty


def conflict(a,b):
    if a['page']!=b['page']:
        return False
    if a.get('frame') and a['frame']==b.get('frame'):
        return True
    x,y,r,s = a['head']
    l,t,u,v = b['head']
    inter = max(0,min(r,u)-max(x,l))*max(0,min(s,v)-max(y,t))
    return inter>.16*min((r-x)*(s-y),(u-l)*(v-t))


def cost(rows,vectors,distances,traits):
    n = len(rows)
    data = np.asarray(vectors,'f').reshape(n,-1)
    lengths = np.linalg.norm(data,axis=1,keepdims=True)
    view = np.asarray(distances,'f')
    if (view.shape!=(4,n,n) or len(traits)!=n or not np.isfinite(data).all() or
            not np.isfinite(view).all() or lengths.min()<1e-6):
        raise ValueError('Bad portrait evidence')
    normalized = data/lengths
    cosine = (1-normalized@normalized.T).clip(0,2)
    penalty = appearance_delta(traits)
    small = np.array([min(r['head'][2]-r['head'][0],r['head'][3]-r['head'][1])<76 for r in rows])
    penalty += .008*(small[:,None]|small[None,:])
    combined = .48*np.median(view,axis=0)+.17*cosine+.18*view.mean(0)+1.9*penalty
    low = np.array([max(0,.72-min(r['face_score'],r['head_score'])) for r in rows])
    combined = combined+.07*(low[:,None]+low[None,:])
    for i,j in combinations(range(n),2):
        if conflict(rows[i],rows[j]):
            combined[i,j] = combined[j,i] = 1.
    return combined


def cluster(rows,vectors,distances,traits,limit=.11):
    """Deterministic bounded agglomeration with non-transitive exclusion.

    No fixed cast size. Every pair of proposed groups must pass a maximum,
    a spread and a mean check. Never let a single intermediary override a
    veto anywhere in the group. Proximity is a small tie-breaker.
    """
    n = len(rows)
    if n>GROUP_LIMIT:
        raise ValueError('Too many portraits in one context block')
    if n<2:
        return [[i] for i in range(n)]
    matrix = cost(rows,vectors,distances,traits)
    offsets = np.int32([r['offset'] for r in rows])
    time = np.abs(offsets[:,None]-offsets[None,:])
    active = {i:(i,) for i in range(n)}
    candidates = []

    def offer(a,b):
        x,y = active[a],active[b]
        ix = np.ix_(x,y)
        d = matrix[ix]
        high,low = float(d.max()),float(d.min())
        if high>.20 or low>limit+.0066:
            return
        mean = float(d.mean())
        if mean>1.48*limit or high-low>.104:
            return
        affinity = float(np.mean(np.r_[d.min(0),d.min(1)]))
        score = .58*affinity+.30*mean+.12*high
        if len(x)+len(y)>=3:
            witnesses = min(2,int((d<limit).sum())-1)
            if witnesses>0:
                score -= .003*witnesses
            elif high-low>.036:
                score += .005
        score -= .006*min(.9,float(np.exp(-time[ix]/2).max()))
        if score<=limit:
            heappush(candidates,(score,a,b))

    for i,j in combinations(range(n),2):
        offer(i,j)
    new = n
    while candidates:
        _,a,b = heappop(candidates)
        if a not in active or b not in active:
            continue
        union = active.pop(a)+active.pop(b)
        active[new] = union
        for other in active:
            if other!=new:
                offer(other,new)
        new += 1
    return sorted((sorted(g) for g in active.values()),key=lambda g:g[0])
