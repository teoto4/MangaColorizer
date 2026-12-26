"""Local, versioned panels, visible regions and owner hypotheses."""
import json
import hashlib
from pathlib import Path
import re
import time

import cv2
import numpy as np
from PIL import Image

import object_mask as om
import ownership
import registration
import semantic as s

from .knowledge import Knowledge
from .panel_structure import identify, recover
from .runtime import digest, fingerprint


VERSION = 'page-understanding-v1'
CLASSES = {1:'skin', 2:'skin', 3:'hair', 10:'cloth', 11:'accessory'}
OWNER_MATERIAL = {'skin':'skin', 'hair':'hair', 'cloth':'textile'}
OBJECT_QUERY = (
    'Locate the main inanimate solid foreground object. Exclude speech bubbles, hair, '
    'body parts, clothes and background. Return only JSON with keys name and bbox_2d '
    '[x1,y1,x2,y2] in 0-1000 normalized coordinates. Use name "object" when the type '
    'is not clear. If absent or too uncertain return null.'
)
SKIN_QUERY = (
    'Find the largest clearly visible continuous region of bare human skin. Exclude hair, clothing, '
    'fluid, objects and letters. Return only JSON with keys name, set to "skin", and bbox_2d '
    '[x1,y1,x2,y2] in 0-1000 coordinates. Return null if unclear.'
)


def bbox(mask):
    x,y,w,h = cv2.boundingRect(mask.astype('uint8'))
    return [x,y,x+w,y+h]


def object_box(gray, folder, query=OBJECT_QUERY):
    raw = s.vision(gray, folder, query)
    match = re.search(r'\{[^{}]+\}', raw, re.S)
    if not match:
        return None
    try:
        response = json.loads(match[0])
        values = response.get('bbox_2d')
        name = response.get('name')
        if not isinstance(name,str) or not re.fullmatch(r'[a-zA-Z][a-zA-Z -]{0,38}', name):
            return None
        if not isinstance(values,list) or len(values)!=4 or not all(type(v) is int and 0<=v<=1000 for v in values):
            return None
    except (ValueError,TypeError):
        return None
    h,w = gray.shape
    x,y,r,b = [round(v*n/1000) for v,n in zip(values,(w,h,w,h))]
    if min(r-x,b-y)<24 or not .009*gray.size<s.area([x,y,r,b])<.52*gray.size:
        return None
    return [x,y,r,b], name.lower()


def object_mask(gray, rect):
    """Keep the original pixels selected consistently by two SAM prompts."""
    l,t,r,b = rect
    feed = om.encode(om.init('encoder',True),gray)
    points = [[l+(r-l)*x,t+(b-t)*.53] for x in (.46,.56)]
    prompts = [[[l,t],[r-1,b-1],p] for p in points]
    decoder=om.init('decoder',False)
    candidates = []
    for prompt in prompts:
        masks,scores=om.decode(decoder,feed,[prompt],[[2,3,1]],gray.shape)
        group=[]
        for raw,score in zip(masks.reshape(-1,256,256),scores.ravel()):
            if not np.isfinite(score) or score<.63:
                continue
            mask=cv2.resize(raw,gray.shape[::-1],interpolation=cv2.INTER_LINEAR)>0
            n=mask.sum()
            inside=mask[t:b,l:r].sum()
            if n and inside/n>.82 and .19*s.area(rect)<n<.43*gray.size:
                group.append((float(score),mask))
        candidates.append(group)
    best=None
    for score,a in candidates[0]:
        for other,b in candidates[1]:
            common=a&b
            iou=float(common.sum()/np.count_nonzero(a|b))
            if iou>=.65 and (best is None or iou*(score+other)>best[0]):
                best=(iou*(score+other),common,iou)
    return best[1:] if best else (None,0.)


def panel_index(rect, panels):
    scores=[s.intersection(rect,row['rect'])/max(1,s.area(rect)) for row in panels]
    picks=sorted(range(len(scores)),key=scores.__getitem__,reverse=True)
    if not picks or scores[picks[0]]<.72:
        return None
    if len(picks)>1 and scores[picks[0]]-scores[picks[1]]<.18:
        return None
    return picks[0]


def owner_groups(gray, rgb, job, panels, net):
    chapter=job.get('chapter',{})
    items=[]
    for item in chapter.get('guide',{}).get('cast',[]):
        k=panel_index(item['face'],panels)
        if k is not None:
            items.append(dict(item,panel=k))
    if not items:
        return {},[]
    proposed=ownership.infer(gray,rgb,{'cast':items},
                            {**chapter,'ownership_panels':[row['rect'] for row in panels],
                             'rects':chapter.get('rects',[])},net)
    by_panel={}
    appearances=[]
    for item,masks in zip(items,proposed):
        k=item['panel']
        ref='a-'+fingerprint([job['source_hash'],item['face']])[:20]
        appearance=dict(id=ref,panel=panels[k]['id'],face=item['face'],guide_key=item['card']['key'],
                        source='chapter-track' if item.get('automatic') else 'guide-link',status='hypothesis')
        appearances.append(appearance)
        by_panel.setdefault(k,[]).append((appearance,masks))
    return by_panel,appearances


def choose_claim(candidate, material, rect, claims):
    """Return one appearance only when geometry supports most of the region."""
    field=OWNER_MATERIAL.get(material)
    if field is None:
        return None
    n=candidate.sum()
    votes=[]
    for identity,masks in claims:
        l=max(rect[0],masks['rect'][0]); t=max(rect[1],masks['rect'][1])
        r=min(rect[2],masks['rect'][2]); b=min(rect[3],masks['rect'][3])
        if l>=r or t>=b:
            continue
        patch=candidate[t-rect[1]:b-rect[1],l-rect[0]:r-rect[0]]
        ml,mt=masks['rect'][:2]
        claim=masks[field][t-mt:b-mt,l-ml:r-ml]
        supported=int(np.count_nonzero(patch&claim))
        if material=='skin':
            # A region actually inside a linked face has a separate local anchor.
            f=identity['face']
            x,y,u,v=max(l,f[0]),max(t,f[1]),min(r,f[2]),min(b,f[3])
            if x<u and y<v:
                supported=max(supported,int(candidate[y-rect[1]:v-rect[1],x-rect[0]:u-rect[0]].sum()))
        if supported:
            votes.append((supported/n,identity['id']))
    votes.sort(reverse=True)
    if not votes or votes[0][0]<.60 or (len(votes)>1 and votes[1][0]>.18):
        return None
    return votes[0][1]


def objects(gray,panel,folder):
    # Open pages benefit from a second field of view. Crops are only proposals.
    h,w=gray.shape
    starts=(0,h//2) if panel['method']=='open-page' else (0,)
    retained=[]
    for i,start in enumerate(starts):
        view=gray[start:]
        work=folder/f'probe-{i}'
        work.mkdir(parents=True,exist_ok=True)
        result=object_box(view,work)
        if not result:
            continue
        box,name=result
        candidate,agreement=object_mask(view,box)
        if candidate is None:
            continue
        mask=np.zeros((h,w),bool)
        mask[start:]=candidate
        if any(np.count_nonzero(mask&old)>.7*min(mask.sum(),old.sum()) for old in retained):
            continue
        retained.append(mask)
        yield mask, dict(method='vision-box-sam-consensus', object=name, agreement=round(agreement,3))


def sparse_skin(gray,folder):
    """Offer a coarse patch when the face parser has no usable skin coverage."""
    h,w=gray.shape
    windows=[(.06,.44,.64,.91),(.36,.34,.97,.94),(.01,.08,.56,.67)]
    for i,window in enumerate(windows):
        x,y,u,v=[round(a*b) for a,b in zip(window,(w,h,w,h))]
        view=gray[y:v,x:u]
        work=folder/f'skin-{i}'
        work.mkdir(parents=True,exist_ok=True)
        proposal=object_box(view,work,SKIN_QUERY)
        if proposal is None or proposal[1]!='skin':
            continue
        mask,agreement=object_mask(view,proposal[0])
        if mask is None or agreement<.75:
            continue
        image=cv2.cvtColor(view,cv2.COLOR_GRAY2RGB)
        contours,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image,contours,-1,(232,55,121),2)
        check=work/'verify'
        check.mkdir(exist_ok=True)
        answer=s.vision(image,check,'What visible material fills MOST of the region INSIDE the pink outline? '
                        'Ignore overlay and lettering. Reply exactly one word: skin, cloth, hair, object or unknown.')
        if answer.strip().lower().strip('.\x22')!='skin':
            continue
        placed=np.zeros_like(gray,bool)
        placed[y:v,x:u]=mask
        yield placed,round(agreement,3)


def analyze(gray,rgb,job,folder,*,include_objects=True,panels=None,claim_sink=None,colour_vote=None):
    """Build complementary, nonoverlapping mask labels and a graph of their origins."""
    folder.mkdir(parents=True,exist_ok=True)
    if panels is None:
        panels=identify(job['source_hash'],recover(gray,job['boxes'][0]))
    net=s.session('skin',True)
    owners,appearances=owner_groups(gray,rgb,job,panels,net)
    if claim_sink is not None:
        # A connected cloth region can include two people. Preserve agreeing
        # per-person silhouettes for colour planning without changing region IDs.
        for group in owners.values():
            for entry, masks in group:
                claim_sink[entry['id']] = masks
    pixel_labels=np.zeros_like(gray,'uint16')
    protected=registration.protect_text(gray,job['boxes'])
    regions=[]
    def add(p,raw,evidence,owner=None):
        view=s.crop(pixel_labels,p['rect'])
        region=raw&(view==0)&~s.crop(protected,p['rect'])
        size=int(region.sum())
        if size<80:
            return
        n=len(regions)+1
        view[region]=n
        local=bbox(region)
        box=[v+p['rect'][i%2] for i,v in enumerate(local)]
        mask_hash=hashlib.sha256(np.packbits(s.crop(region,local)).tobytes()).hexdigest()
        regions.append(dict(label=n,panel=p['id'],rect=box,pixels=size,owner=owner,
                            id='r-'+fingerprint([p['id'],evidence['material'],box,mask_hash])[:20],
                            status='hypothesis',**evidence))

    for k in sorted(range(len(panels)),key=lambda i:s.area(panels[i]['rect'])):
        panel=panels[k]
        rect=panel['rect']
        if min(rect[2]-rect[0],rect[3]-rect[1])<32:
            continue
        raw=s.crop(gray,rect)
        color=s.crop(rgb,rect)
        original=s.segment(net,raw)
        draft=s.segment(net,color)
        if colour_vote is not None:
            target=s.crop(colour_vote,rect)
            empty=target==0
            target[empty]=draft[empty]
        stop=s.crop(protected,rect)
        occupied=s.crop(pixel_labels,rect)
        # A proposed object must be supported by original-image geometry.
        # Leave larger overlaps in the diagnostic log instead of guessing its material.
        if include_objects and panel['method'] in ('open-page','open-lower-row'):
            for candidate,evidence in objects(raw,panel,folder/panel['id']):
                human=np.isin(original,[1,2,3,10])&np.isin(draft,[1,2,3,10])
                if human[candidate].mean()>.40:
                    continue
                add(panel,candidate&~human,dict(evidence,material='object'))
            if panel['method']=='open-page' and np.isin(original,[1,2]).mean()<.018:
                for candidate,agreement in sparse_skin(raw,folder/panel['id']):
                    add(panel,candidate&~np.isin(original,[3,10]),
                        dict(material='skin',method='vision-and-sam-sparse-skin',agreement=agreement))
        for material in sorted(set(CLASSES.values())):
            ids=[i for i in CLASSES if CLASSES[i]==material]
            use=np.isin(original,ids)&~stop&(occupied==0)
            count,cc,stats,_=cv2.connectedComponentsWithStats(use.astype('uint8'),8)
            labels=sorted(range(1,count),key=lambda j:-stats[j,cv2.CC_STAT_AREA])
            for idx in labels[:12]:
                if stats[idx,cv2.CC_STAT_AREA]<max(130,.00045*raw.size):
                    break
                region=cc==idx
                agreement=float(np.isin(draft[region],ids).mean())
                owner=choose_claim(region,material,rect,owners.get(k,[])) if agreement>=.45 else None
                add(panel,region,dict(method='original-material-parser',agreement=round(agreement,3),
                                      material=material),owner)
    assert not pixel_labels[protected].any()
    data=dict(version=VERSION,source_hash=job['source_hash'],size=list(gray.shape[::-1]),
              panels=panels,appearances=appearances,regions=regions,
              adjacency=adjacency(pixel_labels,regions),timing={},mask='regions.png')
    return data,pixel_labels


def adjacency(labels,regions):
    by_label={r['label']:r for r in regions}
    pairs={}
    # Masks exclude ink, so measure close neighbours through a small gap.
    for a,b in ((labels[:,4:],labels[:,:-4]),(labels[4:,:],labels[:-4,:])):
        hit=(a>0)&(b>0)&(a!=b)
        rows,counts=np.unique(np.sort(np.stack((a[hit],b[hit]),axis=1),axis=1),axis=0,return_counts=True)
        for (u,v),n in zip(rows,counts):
            if by_label[u]['panel']==by_label[v]['panel']:
                pairs[u,v]=pairs.get((u,v),0)+int(n)
    return [dict(a=by_label[u]['id'],b=by_label[v]['id'],near_samples=count)
            for (u,v),count in sorted(pairs.items()) if count>=24]


def record(gray,rgb,job,folder,root):
    begin=time.perf_counter()
    data,labels=analyze(gray,rgb,job,folder)
    return store(data,labels,job,folder,root,begin)


def store(data,labels,job,folder,root,begin,*,analysis_seconds=0.):
    """Keep the exact map used during composition available to Fix."""
    Image.fromarray(labels).save(folder/'regions.png')
    data['mask_sha256']=digest(folder/'regions.png')
    data['timing']['seconds']=round(analysis_seconds+time.perf_counter()-begin,3)
    scope=Path(job['source']).resolve().parent.relative_to((root/'input').resolve())
    work='input/'+scope.as_posix().casefold()
    version=Knowledge(root/'Logs'/'platform'/'knowledge.sqlite3').append(
        work,'page.graph',job['source_hash'],data,
        dict(source='understanding',implementation=VERSION,render=job['output_hash'],
             mask_sha256=data['mask_sha256'],artifacts=job.get('artifacts')))
    (folder/'graph.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    return dict(work=work,revision=version,labels=data['mask_sha256'],version=VERSION,
                panels=len(data['panels']),regions=len(data['regions']),
                owned=sum(r['owner'] is not None for r in data['regions']),
                seconds=data['timing']['seconds'])


def read_graph(record,job):
    entry=job.get('understanding')
    if not entry:
        return None
    folder=record/'understanding'
    graph=json.loads((folder/'graph.json').read_text('utf8'))
    if graph['source_hash']!=job['source_hash'] or digest(folder/'regions.png')!=entry['labels']:
        raise ValueError('Understanding data does not match the render')
    with Image.open(folder/'regions.png') as im:
        labels=np.array(im)
    if labels.shape!=tuple(reversed(graph['size'])):
        raise ValueError('Unexpected label dimensions')
    return graph,labels


def owner_decision(root,job,graph,region_id,owner,expected):
    """A user decision names one observed appearance in the same panel."""
    region=next((r for r in graph['regions'] if r['id']==region_id),None)
    if region is None or region['material'] not in OWNER_MATERIAL:
        raise ValueError('У этой области нельзя указать владельца.')
    if owner is not None and not any(a['id']==owner and a['panel']==region['panel']
                                    for a in graph['appearances']):
        raise ValueError('Выберите персонажа из этого кадра.')
    if type(expected) is not int or expected<0:
        raise ValueError('Обновите список материалов.')
    return Knowledge(root/'Logs'/'platform'/'knowledge.sqlite3').append(
        job['understanding']['work'],'region.owner',region_id,
        dict(page=job['source_hash'],owner=owner),
        dict(source='user',graph_revision=job['understanding']['revision'],material=region['material']),
        status='confirmed',expected=expected)


def decisions(root,job,graph):
    rows=[dict(r) for r in graph['regions']]
    work=job['understanding']['work']
    knowledge=Knowledge(root/'Logs'/'platform'/'knowledge.sqlite3')
    for region in rows:
        if region['material'] not in OWNER_MATERIAL:
            continue
        review=knowledge.get(work,'region.owner',region['id'],confirmed_only=True)
        region['owner_revision']=0
        if review and review.value['page']==job['source_hash']:
            owner=review.value['owner']
            if owner is None or any(a['id']==owner and a['panel']==region['panel']
                                    for a in graph['appearances']):
                region.update(owner=owner,owner_status='confirmed')
            region['owner_revision']=review.number
    return dict(graph,regions=rows)
