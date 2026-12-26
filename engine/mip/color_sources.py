"""Resolve colour evidence without promoting a generated guess to a confirmed field."""
from collections import defaultdict
import re

import cv2
import numpy as np
from PIL import Image

import direction
import semantic as vision
from .studio_cards import Studio, association, work_key

# These are art-direction defaults only for explicit colour names in a garment description.
CLOTH = {'red':'be3028','white':'f5f6f7','black':'25242b','navy':'263658',
         'blue':'3760a2','green':'417e4c','pink':'d9859d','yellow':'e3b743',
         'brown':'805342','grey':'909198','gray':'909198','purple':'765296'}


def chip(value, material):
    if not isinstance(value,str) or not value.strip():
        return None
    _,code = direction.swatch(value.strip())
    if not code and material=='cloth':
        clean = direction.describe_clothes(value.casefold())
        embedded = re.findall(r'#[0-9a-f]{6}\b',clean)
        names = {CLOTH[w] for w in re.findall('[a-z]+',clean) if w in CLOTH}
        if len(embedded)==1:
            code = embedded[0][1:]
        elif not embedded and len(names)==1:
            code = names.pop()
    if not code:
        return None
    rgb = np.array([[list(bytes.fromhex(code))]],np.uint8)
    return (cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)[0,0,1:].astype(float)-128).tolist()


def extract_reference(image, net):
    """Sample an approved *portrait* in Lab. No shape or generated pixels are copied."""
    labels = vision.segment(net,image)
    lab = cv2.cvtColor(image,cv2.COLOR_RGB2LAB).astype('f')
    samples = {}
    for kind,idx in [('hair',3),('skin',2)]:
        use = (labels==idx)&(lab[:,:,0]>48)&(lab[:,:,0]<237)
        use = cv2.erode(use.astype('uint8'),np.ones((3,3),np.uint8))>0
        if use.sum()<max(80,.004*use.size):
            continue
        ab = lab[:,:,1:][use]-128
        median = np.median(ab,axis=0)
        if np.linalg.norm(median)<3 or np.median(np.linalg.norm(ab-median,axis=1))>17:
            continue
        samples[kind] = dict(ab=median.tolist(),pixels=int(use.sum()))
    return samples


def reference(repo,work,link,item,page_hash,cache,net):
    # Revalidate against the actual roster, even for cached colours.
    rev,state = repo.load(work)
    if link['work']!=work or rev!=link['revision']:
        raise ValueError('Studio revision changed')
    card = state['cards'][link['character']]
    if not card['approved'] or card.get('main')!=link['asset']:
        raise ValueError('Studio approval changed')
    if not any(association(r,item['face'],page_hash) for r in card['refs'].values()):
        raise ValueError('Missing source appearance')
    if link.get('outfit'):
        outfit=card['outfits'][link['outfit']]
        if not outfit['approved'] or not any(association(card['refs'][k],item['face'],page_hash)
                                             for k in outfit['refs']):
            raise ValueError('Unconfirmed outfit')
    if not card['main']:
        return {}
    if card['variant_decisions'].get(card['main'])!='confirmed':
        raise ValueError('Unconfirmed portrait')
    row = next(r for r in repo.generation_rows(work,card) if r['id']==card['main'])
    for key in row['inputs']+row['training_inputs']:
        repo.source_file(card['refs'][key])
    path = repo.candidate_file(row)
    token = work,rev,card['id'],row['recipe']['image_sha256']
    if token not in cache:
        samples = {}
        # A whole-body crop may contain secondary faces or an unrelated garment.
        if row.get('view')=='face':
            with Image.open(path) as im:
                samples=extract_reference(np.array(im.convert('RGB')),net)
        cache[token]=dict(asset=row['id'],sha256=token[-1],samples=samples)
    return cache[token]


def auto_items(gray, chapter, cast):
    """Only attach a unique detector face inside a tracked figure. Tracks are local to the run."""
    tracks=chapter.get('hits',{})
    if not tracks:
        return []
    faces = vision.detect(gray,classes=(1,))[0]
    items=[]
    for index,hit in tracks.items():
        rect=chapter['rects'][int(index)]
        inside=[r for r in faces if vision.intersection(rect,r)>.78*vision.area(r)]
        if len(inside)!=1 or not hit.get('track'):
            continue
        face=inside[0]
        if any(vision.intersection(face,c['face'])>.30*min(vision.area(face),vision.area(c['face']))
               for c in cast+items):
            continue
        items.append(dict(face=face,rect=rect,card=dict(key='auto-'+str(hit['track'])),automatic=True))
    return items


def recover_pairs(gray,chapter,panels,items):
    """Reconnect skipped appearances using independent crops of the original.

    The chapter captioner limits how many new colours it names. A skipped
    view is not a new character. Require a reciprocal, separated nearest
    neighbour in head and figure crops, never two people in the same frame.
    """
    import storyboard
    from .understanding import panel_index
    boxes=[p['rect'] for p in panels]
    faces=[]
    for head in storyboard.head_boxes(gray,boxes):
        frame=panel_index(head['face'],panels)
        if frame is None:
            continue
        head['panel']=frame
        faces.append(head)
    if not 2<=len(faces)<=12:
        return
    linked={tuple(v['face']):v for v in items}
    for k,hit in chapter.get('hits',{}).items():
        rect=chapter['rects'][int(k)]
        candidates=[f for f in faces if vision.intersection(rect,f['face'])>.84*vision.area(f['face'])]
        if len(candidates)!=1 or not hit.get('track'):
            continue
        face=candidates[0]['face']
        if tuple(face) in linked or any(vision.intersection(face,v['face'])>.3*vision.area(face) for v in items):
            continue
        item=dict(face=face,rect=rect,card=dict(key='auto-'+str(hit['track'])),automatic=True)
        items.append(item)
        linked[tuple(face)]=item
    if not linked:
        return
    distances=[]
    for field in ('view','rect'):
        mat=vision.distance([vision.crop(gray,f[field]) for f in faces]).copy()
        np.fill_diagonal(mat,np.inf)
        distances.append(mat)
    for i,head in enumerate(faces):
        known=linked.get(tuple(head['face']))
        if known is None or known.get('paired'):
            continue
        j=int(np.argmin(distances[0][i]))
        other=faces[j]
        if other['panel']==head['panel'] or vision.intersection(head['rect'],other['rect'])>.08*min(
                vision.area(head['rect']),vision.area(other['rect'])):
            continue
        if not pair_supported(i,j,distances):
            continue
        second=linked.get(tuple(other['face']))
        if second is None:
            if any(vision.intersection(other['face'],v['face'])>.3*vision.area(other['face']) for v in items):
                continue
            second=dict(face=other['face'],rect=other['rect'],card=known['card'].copy(),automatic=True)
            items.append(second)
            linked[tuple(other['face'])]=second
        elif second['card']['key']!=known['card']['key']:
            continue
        proof=[round(float(m[i,j]),5) for m in distances]
        known['paired']=second['paired']=proof


def pair_supported(i,j,distances):
    if len(distances)!=2 or i==j:
        return False
    for matrix,limit in zip(distances,(.052,.065)):
        for a,b in [(i,j),(j,i)]:
            row=matrix[a]
            if not np.isfinite(row[b]) or row[b]>limit or np.argmin(row)!=b:
                return False
            if np.partition(row,1)[1]-row[b]<.016:
                return False
    return True


def prepare(gray,job,root,cache,repo=None):
    """Build the same anchors for a new job and for a replay of a frozen draft."""
    from pathlib import Path
    chapter=job['chapter']
    guide=(chapter.get('guide') or {}) if job['config'].get('personal_guidance',True) is True else {}
    cast=list(guide.get('cast',[]))
    notes=[]
    if not guide.get('scene',{}).get('crowd'):
        cast+=auto_items(gray,chapter,cast)
        if job['config'].get('personal_guidance',True) is False and job.get('color_panels') and chapter.get('hits'):
            recover_pairs(gray,chapter,job['color_panels'],cast)
    observations={}
    work=work_key(root/'input',Path(job['source']).parent)
    net=None
    for item in cast:
        card=item['card']
        ref={}
        link=item.get('studio',{})
        if link:
            try:
                if repo is None:
                    repo=Studio(root)
                if net is None and link.get('asset'):
                    net=vision.session('skin',False)
                ref=reference(repo,work,link,item,job['source_hash'],cache,net)
            except (OSError,ValueError,KeyError,StopIteration,RuntimeError) as exc:
                # A stale link must not silently become a guide or an inferred palette.
                notes.append(str(exc) or 'Missing Studio candidate')
                continue
        name=card['key']
        ident='studio-'+link['character'] if link else str(name)
        record=dict(identity=ident,key=name,face=item['face'],automatic=bool(item.get('automatic')),
                    outfit=link.get('outfit') or card.get('clothes',''),reference=ref,
                    revision=link.get('revision'),palette={},paired=item.get('paired'))
        for kind,field in [('hair','hair'),('skin','skin'),('cloth','clothes')]:
            explicit=link.get('palette',{}).get(field)
            target=chip(explicit or card.get(field,''),kind)
            if target is not None:
                record['palette'][kind]=dict(ab=target,origin='studio-field' if explicit else 'guide')
            elif not explicit and not card.get(field) and kind in ref.get('samples',{}):
                record['palette'][kind]=dict(ab=ref['samples'][kind]['ab'],origin='portrait-sample')
        observations[tuple(item['face'])]=record
    temp=dict(job,chapter=dict(chapter,guide=dict(guide,cast=cast)))
    return temp,observations,notes


def light(panel,job):
    guide=job['chapter'].get('guide') or {}
    key=panel.get('legacy')
    if guide:
        light=direction.local_light(guide,panel['rect'],fallback=guide['scene'].get('place')!='mixed')
        override=guide.get('panel_light',{}).get(str(key))
        if override or light:
            return override or light
    frames=job['chapter'].get('frames',{})
    value=frames.get(str(key),frames.get(key,{})).get('light')
    if value in ('night','sunset','daylight','artificial'):
        return value
    scene=job.get('review_scene',{})
    if scene.get('place')=='mixed':
        return 'unknown'
    return scene.get('light') or 'unknown'


def outfit_key(person):
    value=person.get('outfit') or ''
    return ' '.join(direction.describe_clothes(value.casefold()).lower().split())


def key_for(person,kind,lighting):
    return (person['identity'],outfit_key(person) if kind=='cloth' else '',kind,
            'daylight' if lighting=='day' else lighting)


class Context:
    """No corrected colors feed back. Require independent panels and a stable majority."""
    def __init__(self):
        self.items=defaultdict(list)
        self.previous={}
        self.tracks={}
        self.refs={}
        self.last=None
        self.context_files={}
        self.context_tracks={}
        self.context_light=None
        self.moss_history=[]
        self.pigments=None
        self.next_scan=None

    def begin(self,job):
        from pathlib import Path
        guide=job['chapter'].get('guide') or {}
        place=guide.get('scene',{})
        scope=(str(Path(job['source']).resolve().parent),job['chapter'].get('segment',0))
        single=job.get('independent') or place.get('crowd')
        # A mixed page can continue the preceding scene in just one panel.
        # Across cuts admit only the preceding page, matching named/Studio
        # character, matching light and unchanged supporting palette fields.
        if single or not self.last or self.last[0]!=scope[0]:
            self.previous={}
        if single or self.last!=scope or place.get('cut') or job.get('review_scene',{}).get('cut')=='cut':
            self.items.clear()
            self.tracks.clear()
            self.context_tracks.clear()
            self.context_light=None
            self.moss_history.clear()
            self.pigments=None
        self.last=None if single else scope

    def target(self,key,token,local,anchor=None):
        pool={}
        extra=self.previous.get((key,anchor),[]) if anchor else []
        for tag,color in self.items.get(key,[])+local.get(key,[])+extra:
            if tag!=token:
                pool.setdefault(tag,[]).append(color)
        if not pool:
            return None
        values=np.array([np.median(points,axis=0) for points in pool.values()])
        mid=np.median(values,axis=0)
        if len(pool)<2 or np.mean(np.linalg.norm(values-mid,axis=1)<=10)<.66:
            return None
        return dict(ab=mid.tolist(),origin='panel-consensus',votes=len(pool),
                    pages=len({t[0] for t in pool}),prior=any(t[0]!=token[0] for t in pool))

    def remember(self,local,anchors=None):
        if self.last is None:
            return
        self.previous={(key,stamp):local[key] for key,stamp in (anchors or {}).items() if key in local}
        for key,pairs in local.items():
            self.items[key].extend(pairs)
            self.items[key]=self.items[key][-24:]
