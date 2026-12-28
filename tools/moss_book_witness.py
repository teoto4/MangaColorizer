"""Join extra links to verified, native MOSS portraits in the current book only."""
from pathlib import Path
import cv2
import numpy as np
from mip import cloth_witness as witness,cloth_hair as hairs,cloth_repeated_view as repeated
from mip.runtime import digest,Registry
from mip.wardrobe import check
from moss_author_set import checked
from moss_author_scores import pixels
import moss_hair_balance as hb
ROOT=Path(__file__).resolve().parents[1]


def signatures():
    return dict(code=[digest(Path(m.__file__)) for m in
                     (witness,witness.ht,witness.cm,repeated,repeated.ps,repeated.layout,
                      repeated.scene)]+[digest(Path(__file__))],
                layout=Registry(ROOT).resolve('layout').version())


def followers(source,ids,rows,dists,subjects,goals,groups):
    """A fast high-recall screen is followed by proof on the actual source and a second match."""
    # Distinct dummy labels can only request a layout check. None are used in a real match.
    pool=hairs.followers(groups,[dict(row,frame=k) for k,row in enumerate(rows)],dists,subjects)
    needed={}
    for j,k in pool.items():
        if j in goals or not set(groups[k])<=set(goals):
            continue
        page=rows[j]['page']
        query=needed.setdefault(page,set())
        query.add(j)
        query.update(a for a in groups[k] if rows[a]['page']==page)
    if not needed:
        return {}
    Registry(ROOT).resolve('layout').verify()
    model=repeated.layout.new_session()
    evidence={}
    actual=[dict(r,frame=None) for r in rows]
    for p,wanted in sorted(needed.items()):
        heads={j:r for j,r in enumerate(rows) if r['page']==p}
        windows=repeated.windows(source.image(ids[p]),heads,wanted,model)
        for j,item in windows.items():
            actual[j]['frame']=item['panel']
            evidence[j]=item
    result={}
    for j,k in hairs.followers(groups,actual,dists,subjects).items():
        if j in goals or pool.get(j)!=k or j not in evidence:
            continue
        target=groups[k]
        same=[a for a in target if rows[a]['page']==rows[j]['page']]
        if not same or any(a not in evidence or not repeated.scene.independent(
                evidence[j],evidence[a]) for a in same):
            continue
        check(j not in goals[target[0]]['samples'])
        proof=dict(hypothesis=True,method=repeated.VERSION,members=sorted(target),recipient=j,
                   windows=[evidence[v] for v in [j]+same],
                   sources=[dict(view=v,page=ids[rows[v]['page']],head=rows[v]['head'])
                            for v in [j]+sorted(target)])
        result[j]=dict(goals[target[0]],links=proof)
    return result


def improve(source,ready,fields,stamp,ids,seq,rows,dists,subjects,goals,groups,edges):
    extra,proofs=witness.supported(rows,dists,subjects,groups,edges)
    new=followers(source,ids,rows,dists,subjects,goals,groups)
    for group,links in zip(extra,proofs):
        if set(group)&(set(goals)|set(new)):
            continue
        colour=hairs.palette(group,subjects)
        check(colour is not None)
        links=dict(links,method=witness.VERSION,
                   sources=[dict(view=j,page=ids[rows[j]['page']],head=rows[j]['head'])
                            for j in sorted(set(group)|{v for c in links['support'] for v in c['views']})])
        for j in group:
            new[j]=dict(colour,links=links)
    if not new:
        return
    for i in sorted({subjects[j]['index'] for j in new}):
        active={j:r for j,r in subjects.items() if r['index']==i}
        wanted=set(active)&set(new)
        gray=source.image(i)
        rgb=pixels(checked(ready[i]['raw'],fields.parent),'RGB')
        grid=cv2.resize(source.field(i)[1],gray.shape[::-1])
        heads=seq[ids.index(i)][0]['heads']
        loc=[k for k,r in enumerate(rows) if ids[r['page']]==i]
        all_heads=[r['head'] for r in heads]
        updates={}
        for meta,labels in hb.evidence(fields,i,stamp,heads):
            j=loc[meta['local']]
            if j not in wanted:
                continue
            record=active[j]
            rect=meta['rect']
            head=meta['head']
            check(record['rect']==rect and record['head']['head']==head)
            l,t,u,v=rect
            x,y,r,b=head
            where=np.s_[t:v,l:u]
            old=hairs.hairs(gray,grid,head,rect,labels,all_heads)
            check(old is not None and np.array_equal(old[1][where],record['core']))
            mask=witness.refine(gray[where],rgb[where],grid[where],labels,[x-l,y-t,r-l,b-t],
                                record['core'],record['mask'],old[0][where],record['lab'])
            for k,other in enumerate(all_heads):
                if k==meta['local']:
                    continue
                x1,y1,x2,y2=other
                if x1<u and y1<v and x2>l and y2>t:
                    mask[max(y1-t,0):y2-t,max(x1-l,0):x2-l]=False
            updates[j]=mask
        check(set(updates)==wanted)
        witness.avoid_overlap(active,updates,gray.shape)
    goals.update(new)
