"""Conservative page-local clothing decisions with book-local palette borrowing."""
import cv2
import numpy as np
from .wardrobe import check,confidence

VERSION='moss-cloth-cast-1'


def simultaneous(a,b):
    return a['page']==b['page'] and (
        a['figure']==b['figure'] or (a['frame'] is not None and a['frame']==b['frame']))


def anchors(rows,dists):
    """Find cores. An uncertain view must match several separate original pages directly.

    Palette IDs are *proposals*. No transitive link, same-panel double, anonymous
    head or previous colour output may introduce a new member of a core.
    """
    if len(rows)<3:
        return {}
    check(dists.shape==(4,len(rows),len(rows)) and np.isfinite(dists).all())
    med=np.median(dists,axis=0)
    worst=np.max(dists,axis=0)
    pool={i for i,r in enumerate(rows) if r['figure'] and r['score']>=.48}
    def near(i,j):
        return (i!=j and not simultaneous(rows[i],rows[j]) and
                med[i,j]<.069 and worst[i,j]<.121)
    def core(i):
        # A small clique of reliable poses. At most one witness per page.
        selected=[i]
        seen={rows[i]['page']}
        for j in sorted(pool,key=lambda k:(med[i,k],k)):
            if (rows[j]['page'] not in seen and rows[j]['score']>=.5
                    and all(near(j,k) for k in selected)):
                selected.append(j)
                seen.add(rows[j]['page'])
                if len(selected)>=10:
                    break
        return selected

    groups=[]
    while len(pool)>=3:
        options=[core(i) for i in sorted(pool) if rows[i]['score']>=.61]
        if not options:
            break
        witnesses=min(options,key=lambda c:(-len(c),float(np.mean(med[c[0],c])),c[0]))
        if len(witnesses)<3:
            break
        groups.append(witnesses)
        # Clear direct witnesses, not the weak candidates, before finding rivals.
        remove={i for i in pool if sum(near(i,j) for j in witnesses)>=2}
        pool.difference_update(set(witnesses)|remove)

    proposed={}
    for i,r in enumerate(rows):
        if not r['figure'] or r['score']<.43:
            continue
        choices=[]
        for seed in groups:
            if any(i!=j and simultaneous(r,rows[j]) for j in seed):
                continue
            votes=sorted((float(med[i,j]),j) for j in seed if rows[j]['page']!=r['page']
                         and med[i,j]<.099 and worst[i,j]<.139)
            if len(votes)<2:
                continue
            score=float(np.mean([d for d,j in votes[:3]]))
            if votes[1][0]>.073 and len(votes)<3:
                continue
            if score>.095:
                continue
            choices.append((score,seed[0],votes))
        choices.sort()
        if not choices or len(choices)>1 and choices[1][0]<choices[0][0]+.019:
            continue
        score,anchor,votes=choices[0]
        proposed[i]=dict(track=anchor+1,score=round(score,5),
                         votes=[[rows[k]['page'],rows[k]['figure'],round(v,5)] for v,k in votes])
    # Even a non-core lookalike in the same frame can make a link ambiguous.
    conflicts=set()
    for i in proposed:
        for j in proposed:
            if i>=j or proposed[i]['track']!=proposed[j]['track'] or not simultaneous(rows[i],rows[j]):
                continue
            conflicts.update((i,j))
    return {(r['page'],r['figure']):proposed[i] for i,r in enumerate(rows)
            if i in proposed and i not in conflicts}


def inspect(gray,owner,tokens,scores,heads,layered=False):
    """Use only the current original here. Count upper-body evidence near visible heads."""
    check(gray.ndim==2 and owner.ndim==2 and tokens.shape[:2]==scores.shape[:2])
    h,w=scores.shape[:2]
    assigned=cv2.resize(owner,(w,h),interpolation=cv2.INTER_NEAREST_EXACT)
    light=cv2.resize(gray,(w,h),interpolation=cv2.INTER_AREA)
    label=scores.argmax(-1)
    margin=confidence(scores)
    y,x=np.mgrid[:h,:w]
    u,v=(x+.5)*gray.shape[1]/w,(y+.5)*gray.shape[0]/h
    result={}
    for head in heads:
        who=head['figure']
        if not who:
            continue
        l,t,r,b=head['head']
        dx,dy=max(1,r-l),max(1,b-t)
        box=(abs(u-(l+r)*.5)<1.50*max(dx,dy))&(v>b-.13*dy)&(v<b+2.6*dy)
        support=box&(assigned==who)&(light>28)
        visible=support&np.isin(label,(1,3))&(margin>.12)
        garment=visible&(label==3)
        skin=visible&(label==1)
        n=int(garment.sum())
        m=int(skin.sum())
        strong=int((garment&(margin>.27)).sum())
        # Small uncertain marks on an exposed figure are not proof of clothing.
        mode='unknown'
        if n>=5 and strong>=3 and n/(m+n)>.25:
            mode='cloth'
        elif m>=12 and m>4*n:
            mode='skin'
        mark=dict(mode=mode,cloth=n,skin=m,strong=strong)
        if mode=='cloth':
            vec=tokens[garment].mean(0)
            vec/=max(float(np.linalg.norm(vec)),1.e-6)
            mark.update(tone=int(np.median(light[garment])),vector=vec)
            if layered:
                # Do not let a light collar stand in for the whole suit. Include solid blacks here.
                body=(assigned==who)&(label==3)&(margin>.12)
                mark.update(visible=int(body.sum()),ink=round(float((light[body]<65).mean()),4))
        hair=(assigned==who)&(label==2)&(margin>.22)
        if hair.sum()>=4:
            mark['hair']=int(np.median(light[hair]))
        if layered:
            crown=(u>=l)&(u<r)&(v>=t)&(v<b)&(label==2)&(margin>.13)
            if crown.sum()>=2:
                mark['portrait_tone']=int(np.median(light[crown]))
        result[who]=mark
    return result


def veto_lookalikes(ids,records,links):
    """A low-margin face with a contradictory hairstyle cannot borrow a costume."""
    removed=set()
    for (a,who),value in links.items():
        if value['score']<.067:
            continue
        shade=records[ids[a]][who].get('portrait_tone')
        if shade is None:
            continue
        others={}
        for (page,person),candidate in links.items():
            if page==a or candidate['track']!=value['track'] or candidate['score']>.065:
                continue
            tone=records[ids[page]][person].get('portrait_tone')
            if tone is not None:
                others.setdefault(page,[]).append(tone)
        if len(others)<3:
            continue
        sample=np.array([np.median(points) for points in others.values()])
        contrast=abs(float(np.median(sample))-shade)
        if contrast>=48 and np.ptp(sample)<=46 and np.all(abs(sample-shade)>=35):
            removed.add((a,who))
    result={}
    for k,item in links.items():
        if k not in removed:
            votes=[r for r in item['votes'] if tuple(r[:2]) not in removed]
            if len({r[0] for r in votes})>=2:
                result[k]=dict(item,votes=votes)
    return result


def continuity(ids,records,links):
    """Only choose a colour when the receiving view itself has garment evidence."""
    proposals={}
    for a,i in enumerate(ids):
        for who,state in records[i].items():
            link=links.get((a,who))
            if not link:
                continue
            proposals[(i,who)]=dict(link)
    outputs={}
    for i in ids:
        result={}
        for who,current in records[i].items():
            entry={k:v for k,v in current.items() if k!='vector'}
            link=proposals.get((i,who))
            if link:
                entry.update(link)
                witnessed=[]
                hair=[]
                for (j,person),other in proposals.items():
                    if link['track']!=other['track'] or i==j:
                        continue
                    donor=records[j][person]
                    if 'hair' in donor:
                        hair.append((j,donor['hair']))
                    if current['mode']!='cloth' or donor['mode']!='cloth':
                        continue
                    similarity=float(current['vector']@donor['vector'])
                    # A black coat and white shirt can belong to the same person.
                    if similarity<.53 or min(current['tone'],donor['tone'])<86<max(
                            current['tone'],donor['tone'])-34:
                        continue
                    witnessed.append((j,person,round(similarity,5),donor['tone']))
                if len({t[0] for t in hair})>=2:
                    entry['hair_proposal']=int(np.median([t for j,t in hair]))
                if len({t[0] for t in witnessed})>=2:
                    entry['support']=sorted(witnessed)
                    entry['garment_proposal']=int(np.median([current['tone']]+[t[3] for t in witnessed]))
                    if 'ink' in current:
                        dark={j for j,p,_,_ in witnessed if records[j][p]['visible']>=25
                              and records[j][p]['ink']>=.31}
                        # A single shade cannot stand for a dark outer garment AND its light lining.
                        # Retain the identity and the source evidence, withhold this colour shortcut.
                        if current['ink']>=.31 or len(dark)>=2 or current['visible']<9:
                            entry['defer']='layered' if current['visible']>=9 else 'small'
                            entry.pop('garment_proposal')
            result[who]=entry
        outputs[i]=result
    return outputs
