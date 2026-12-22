"""Local examples from explicitly saved Fix revisions, separate from model weights."""
import json
from pathlib import Path
import re
import hashlib
import time
import numpy as np
import cv2
import semantic as s
import materials
from review import lab,unit
from object_mask import blend,place

BANK=Path(__file__).resolve().parents[1]/'Logs'/'lessons'


def series(job):
    path=Path(job['source'])
    match=re.match(r'^(.*?)(\d+)(?:-\d+)?([^\d]*)$',path.stem)
    if not match:return None,None
    prefix,index,suffix=match.groups()
    raw=str(path.parent.resolve()).casefold()+'|'+prefix.casefold()+'|'+suffix.casefold()
    return hashlib.sha256(raw.encode()).hexdigest(),int(index)


def learn(job,g,before,after,output_hash,examples):
    """Keep the saved pixels only. Never train from a rejected or superseded preview."""
    if not job or not examples:return 0
    if job.get('independent'):return 0
    if job.get('chapter',{}).get('guide',{}).get('independent'):return 0
    key,index=series(job)
    if not key:return 0
    rows=[]
    state=job['chapter']
    used=np.zeros_like(g,bool)
    changed=np.any(before!=after,axis=2)&(g>52)
    for label,region in reversed(examples):
        if label not in (1,2,3):continue
        region=region&changed&~used
        used|=region
        if region.sum()<48:continue
        cores=[]
        for i in state.get('anchors',[]):
            r=state['rects'][i]
            support=int(s.crop(region,r).sum())/region.sum()
            if support>.65:cores.append((i,r))
        if len(cores)!=1:continue
        i,r=cores[0]
        pixels=region&place(g,True,r)
        old=lab(before)[pixels]
        ab=lab(after)[pixels]
        mid=np.median(ab,axis=0)
        origin=np.median(old,axis=0)
        if unit(origin-mid)<7 or (unit(ab-mid)<18).mean()<.58:continue
        if label==1 and (mid[1]<5 or mid[0]<-2 or mid[0]>38 or mid[1]>40):continue
        feat=s.identity_features([s.crop(g,r)])[0]
        # A local edit of the midtones is not a request to change a highlight.
        luma=g[pixels]
        rows.append(dict(kind=label,ab=mid.tolist(),slope=[0,0],old=origin.tolist(),
                         tones=[int(luma.min()),int(luma.max())],
                         tolerance=float(np.clip(np.percentile(unit(old-origin),90)+2,6,14)),
                         embedding=feat.tolist(),count=int(pixels.sum())))
    if not rows:return 0
    folder=BANK/key
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/(str(time.time_ns())+'.json')
    with file.open('x',encoding='utf8') as f:
        json.dump(dict(version=1,source=job['source_hash'],page=index,output=output_hash,rows=rows),f)
    return len(rows)


def prior(job):
    key,page=series(job)
    if not key:return []
    entries=[]
    for path in sorted((BANK/key).glob('*.json'),reverse=True):
        try:
            item=json.loads(path.read_text('utf8'))
            if item['version']!=1 or item['page']>=page or item['source']==job['source_hash']:continue
            for row in item['rows']:
                if row['kind'] not in (1,2,3) or len(row['embedding'])!=768:continue
                entries.append(dict(row,page=item['page'],file=path.stem))
        except (ValueError,TypeError,KeyError,OSError):continue
        if len(entries)>=32:break
    return entries[:32]


def apply(g,rgb,mask,labels,job,stop):
    state=job['chapter']
    stats=job['fix_memory']=dict(applied=[],matched=0)
    if job.get('independent') or state.get('approved') or state.get('guide',{}).get('independent') or stop():return rgb
    rows=prior(job)
    anchors=state.get('anchors',[])
    if not rows or not anchors:return rgb
    if state.get('guide',{}).get('scene',{}).get('crowd'):return rgb
    rects=[state['rects'][i] for i in anchors]
    feats=s.identity_features([s.crop(g,r) for r in rects])
    data=np.concatenate((feats,np.array([r['embedding'] for r in rows],'f')))
    if stop():return rgb
    dist=s.session('distance').run(None,{'input':data})[0][:len(rects),len(rects):]
    guard=materials.guarded(mask,state)|(g<66)
    for box in job['boxes'][1]:s.crop(guard,box)[:]=True
    for box in state.get('guide',{}).get('areas',[]):s.crop(guard,box['rect'])[:]=True
    for zone in state.get('guide',{}).get('zones',[]):s.crop(guard,zone['rect'])[:]=True
    ink=lab(rgb)
    result=rgb
    covered=np.zeros_like(g,bool)
    for i,r in enumerate(rects):
        frame=s.panel_for(r,job['boxes'][0])
        if frame<0 or stop():continue
        fields=state.get('frames',{})
        lighting=fields.get(frame,fields.get(str(frame),{})).get('light')
        default=job.get('review_scene',{}).get('light')
        if lighting in ('night','sunset') or default in ('night','sunset'):continue
        allowed=place(g,True,r)&place(g,True,job['boxes'][0][frame])&~guard
        for other in rects:
            if other!=r:s.crop(allowed,other)[:]=False
        for cls in (1,2,3):
            indices=[k for k,row in enumerate(rows) if row['kind']==cls and dist[i,k]<.085]
            if not indices:continue
            k=min(indices,key=lambda k:dist[i,k])
            # Ambiguous identity in the same frame or contradictory examples.
            if any(j!=i and s.panel_for(rects[j],job['boxes'][0])==frame and dist[j,k]<dist[i,k]+.018
                   for j in range(len(rects))):continue
            row=rows[k]
            goal=np.array(row['ab'],'f')
            if any(unit(np.array(rows[u]['ab'])-goal)>13 for u in indices):continue
            stats['matched']+=1
            support=allowed&(labels==cls)&~covered
            if support.sum()<90:continue
            prev=np.array(row['old'],'f')
            delta=unit(ink-goal)
            error=unit(ink-prev)
            lo,hi=row.get('tones',[0,255])
            candidate=support&(g>=lo)&(g<=hi)&(delta>9)&(error<row.get('tolerance',14))&(delta>error+5)
            if candidate.sum()<32:continue
            # A correction requires a matching defect signature AND a verified
            # identity. Keep tiny specks, boundaries and other materials intact.
            n,cc,sizes,_=cv2.connectedComponentsWithStats(candidate.astype('uint8'))
            good=(sizes[:,4]>=32)&(sizes[:,4]<g.size*.09)
            good[0]=False
            target=good[cc]
            if not target.any():continue
            out=blend(result,target,row,cls)
            if not np.array_equal(out[~target],result[~target]):raise ValueError('Memory spill')
            stats['applied'].append(dict(example=row['file'],page=row['page'],kind=cls,
                                         pixels=int(target.sum()),distance=round(float(dist[i,k]),4)))
            covered|=target
            result=out
    return result
