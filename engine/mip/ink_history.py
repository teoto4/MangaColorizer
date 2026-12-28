"""Independent veto for local classifications, based only on native scan features.

A suggested category is evidence for review, not a second detection. No
predicted or repaired colour, human edit or transitive identity is a source.
"""
from dataclasses import dataclass
import numpy as np
from .cloth_book import ensure

VERSION='drawing-neighbours-1'


@dataclass(frozen=True)
class View:
    book:str
    source:str
    index:int
    position:int
    ordinal:int
    record:dict
    vector:np.ndarray


def describe(tokens,size,box):
    width,height=size
    x,y,r,b=box
    ensure(0<=x<r<=width and 0<=y<b<=height and tokens.ndim==3 and
           min(tokens.shape)>0 and np.isfinite(tokens).all(),'Нет признаков этой области.')
    # Separate evidence from the patch itself, its boundary and the nearby pose.
    ix,iy=(x+r)/2,(y+b)/2
    yy,xx=np.mgrid[:tokens.shape[0],:tokens.shape[1]].astype('f')
    dx=((xx+.5)*width/tokens.shape[1]-ix)/max(75,r-x)
    dy=((yy+.5)*height/tokens.shape[0]-iy)/max(75,b-y)
    outputs=[]
    for scale in (.29,.62,1.36):
        weight=np.exp(-.5*((dx/scale)**2+(dy/scale)**2))
        avg=(tokens*weight[...,None]).sum((0,1))
        outputs.append(avg/max(float(np.linalg.norm(avg)),1.e-8))
    return np.concatenate(outputs)/np.sqrt(3.)


def observe(scan,index,rows,tokens):
    return [View(scan['book'],scan['sha256'],index,scan['position'],i,r,
                 describe(tokens,scan['size'],r['box']))
            for i,(r,_) in enumerate(rows) if r['status'] not in ('protected','conflict','limit')]


def compare(observations):
    decisions={}
    for query in observations:
        if query.record['locator']>=.7:
            continue
        top={}
        for ref in observations:
            if (ref.book!=query.book or query.source==ref.source or ref.index==query.index
                    or not 1<=abs(query.position-ref.position)<=5 or ref.record['views']<2
                    or ref.record['locator']<.4 or ref.record.get('context')
                    or ref.record['status'] not in ('candidate','box','uncertain')):
                continue
            score=float(query.vector@ref.vector)
            if score<.71:
                continue
            if ref.source not in top or score>top[ref.source][0]:
                top[ref.source]=(score,ref)
        ranked=sorted(top.values(),key=lambda z:(-z[0],z[1].source))[:4]
        if len(ranked)<3 or ranked[0][0]<.76:
            continue
        label=ranked[0][1].record['category']
        if not all(r.record['category']==label for _,r in ranked):
            continue
        if not any(r.record['status']=='candidate' and r.record['locator']>=.55 for _,r in ranked):
            continue
        witnesses=[dict(index=r.index,source=r.source,ordinal=r.ordinal,category=r.record['category'],
                        similarity=round(s,5)) for s,r in ranked]
        decisions[query.index,query.ordinal]=dict(version=VERSION,suggested=label,
                  disagreement=label!=query.record['category'],sources=witnesses)
    return decisions


def annotate(index,observed,decisions):
    results=[]
    for k,(record,part) in enumerate(observed):
        info=decisions.get((index,k))
        if not info:
            results.append((record,part))
        elif info['disagreement']:
            results.append((dict(record,context=info,original_status=record['status'],status='context-veto'),None))
        else:
            results.append((dict(record,context=info),part))
    return results
