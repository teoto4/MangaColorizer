"""Short-term chapter memory. Store grayscale identities, not a chain of generated images."""
import re
import cv2
import numpy as np
from PIL import Image
import semantic as s
import registration as reg

CARD="""Examine the colors of the main character in this colored manga panel. Only output the following attributes using simple English words. Ignore all text and dialogue. No sentences. If occluded or ambiguous use unknown. No guesses. Do not list background people.
Character: man or woman or unknown
Hair: color only
Hairstyle: short or long or medium or unknown
Clothes: dominant garment color and type or unknown
Setting: indoor or outdoor or unknown"""
COLORS='black white gray grey silver ash brown copper red auburn blond blonde gold golden yellow orange green teal blue navy violet purple pink peach tan beige cream pale light dark deep sandy chestnut platinum charcoal burgundy turquoise lavender'.split()
WEAR='shirt sweater jacket uniform kimono pants suit coat tie skirt blouse top dress scarf vest hoodie robe shorts jeans shoes t-shirt and'.split()

def tokens(text,key,allowed,limit=4):
    found=re.search(r'^\s*'+key+r'\s*:\s*([^\r\n]+)',text.lower().replace('*',''),re.M)
    words=re.findall('[a-z-]+',found[1]) if found else []
    return ' '.join(w for w in words[:limit] if w in allowed)

def describe(rgb,folder):
    folder.mkdir()
    text=s.vision(rgb,folder,CARD)
    person=tokens(text,'character',['woman','man'],1)
    hair=tokens(text,'hair',COLORS)
    clothes=tokens(text,'clothes',COLORS+WEAR,6)
    if not person or not hair:return None
    net=s.session('skin',True)
    parts=s.segment(net,rgb)
    use=rgb[(parts==3)&(rgb.max(2)>55)]
    if len(use)<max(90,.009*parts.size):return None
    median=np.median(use,axis=0)
    if hair in ('gray','grey','brown') and median.mean()<175 and np.ptp(median)<45 and median[0]>median[1]+6:
        hair='dark ash brown'
    if (parts==10).mean()<.08 or not set(clothes.split())&set(WEAR):clothes=''
    return dict(person=person,hair=hair,clothes=clothes,hair_rgb=median.astype(int).tolist())

def describe_palette(cards):
    if not cards:return ''
    lines=[]
    for c in cards:
        line='The recurring '+c['person']+' has '+c['hair']+' hair and warm peach skin.'
        if c['clothes']:line+=' Where visible keep the '+c['clothes']+'.'
        lines.append(line)
    return ' '.join(lines)+' Natural skin tones even in shadows. Preserve scene lighting, coherent colors across panels.'

def confirm_views(anchors,rects,panels,bank,matrix,hits,taken):
    """A second view must independently agree with both the bank and a direct match."""
    m=len(anchors)
    if m<2:return
    direct={row:hits[i]['track'] for row,i in enumerate(anchors) if i in hits}
    for row,i in enumerate(anchors):
        if i in hits:continue
        scores=matrix[row,m:]
        j=int(scores.argmin())
        frame=s.panel_for(rects[i],panels)
        if frame<0 or (frame,j) in taken or scores[j]>=.11:continue
        if len(bank)>1 and np.partition(scores,1)[1]-scores[j]<=.02:continue
        peers=[r for r in direct if matrix[row,r]<.055 and
               s.panel_for(rects[anchors[r]],panels) not in (-1,frame)]
        if not peers or {direct[r] for r in peers}!={bank[j]['id']}:continue
        other=min(peers,key=lambda r:matrix[row,r])
        hits[i]=dict(track=bank[j]['id'],card=bank[j]['card'],distance=round(float(scores[j]),5),
                     confirmed_by=anchors[other],peer_distance=round(float(matrix[row,other]),5))
        taken.add((frame,j))

def prepare(g,boxes,bank,guard=True):
    rects,faces=s.rects_for(g,list(boxes[0]))
    def portrait(r):
        l,t,x,y=r
        return sum(l<=(a+c)/2<x and t<=(b+d)/2<y for a,b,c,d in faces)>0
    # Prefer the largest view if multiple detections contain the same head.
    anchors=[]
    for i in sorted(range(len(rects)),key=lambda i:-s.area(rects[i])):
        r=rects[i]
        if not portrait(r) or min(r[2]-r[0],r[3]-r[1])<96:continue
        if any(s.intersection(r,rects[j])>.65*s.area(r) for j in anchors):continue
        anchors.append(i)
    anchors=anchors[:4]
    hits={}
    if bank and anchors:
        matrix=s.distance([s.crop(g,rects[i]) for i in anchors]+[entry['image'] for entry in bank])
        taken=set()
        order=sorted(range(len(anchors)),key=lambda row:matrix[row,len(anchors):].min())
        best={}
        for row in order:
            i=anchors[row]
            scores=matrix[row,len(anchors):]
            j=int(scores.argmin())
            margin=float(np.partition(scores,1)[1]-scores[j]) if len(bank)>1 else 1.
            frame=s.panel_for(rects[i],boxes[0])
            # A second, much weaker lookalike should not inherit the same identity.
            close=scores[j]<.085 or scores[j]<=best.get(j,1.)+.020
            if close and scores[j]<.104 and margin>.014 and (frame,j) not in taken:
                hits[i]=dict(track=bank[j]['id'],distance=round(float(scores[j]),5),card=bank[j]['card'])
                best.setdefault(j,float(scores[j]))
                taken.add((frame,j))
        if guard:confirm_views(anchors,rects,boxes[0],bank,matrix,hits,taken)
    cues={}
    for hit in hits.values():cues[hit['track']]=hit['card']
    # Unlabelled prompts for two similar characters risk swapping them.
    unique=[v for v in cues.values() if sum(c['person']==v['person'] for c in cues.values())==1]
    return dict(rects=rects,anchors=anchors,hits=hits,prompt=describe_palette(unique))

def learn(g,a,state,bank,tmp,approved=False,stop=lambda:False):
    new=[]
    for i in state['anchors']:
        if stop():break
        if i in state['hits'] and not approved:continue
        r=state['rects'][i]
        face=s.crop(g,r)
        if bank:
            dist=s.distance([face]+[b['image'] for b in bank])[0,1:]
            if dist.min()<.104 and not (approved and i in state['hits']):continue
        try:
            card=describe(s.crop(a,r),tmp/f'cast_{i}')
        except Exception as exc:
            state.setdefault('warnings',[]).append(str(exc))
            continue
        if not card:continue
        track=state['hits'][i]['track'] if i in state['hits'] else max((b['id'] for b in bank),default=0)+1
        bank[:]=[b for b in bank if b['id']!=track]
        bank.append(dict(image=face.copy(),id=track,card=card))
        state['hits'][i]=dict(track=track,card=card,new=True,approved=approved)
        new.append(track)
        if len(new)>=3:break
    del bank[:-12]
    state['learned']=new
    state['cast']={b['id']:b['card'] for b in bank}

def detail_frames(g,boxes,rects):
    found=[]
    for i,r in enumerate(boxes[0]):
        w,h=r[2]-r[0],r[3]-r[1]
        if min(w,h)<110 or max(w,h)>min(w,h)*3.65 or s.area(r)>.16*g.size:continue
        if any(s.intersection(r,b)>.75*s.area(r) and s.area(b)>1.4*s.area(r) for b in boxes[0]):continue
        bodies=[j for j,b in enumerate(rects) if s.intersection(r,b)>.55*s.area(b)]
        if not bodies and s.crop(g,r).std()<42:continue
        if not bodies and sum(s.intersection(r,b) for b in boxes[1])>.24*s.area(r):continue
        found.append((i,r,bodies))
    return sorted(found,key=lambda v:(not v[2],s.area(v[1])))

def blend(a,b,mask,pad=6):
    edge=cv2.distanceTransform(np.pad(mask.astype('uint8'),1),cv2.DIST_L2,3)[1:-1,1:-1]
    alpha=np.minimum(1,edge/pad)[:,:,None]
    return np.round(a+(b.astype('f')-a)*alpha).clip(0,255).astype('uint8')

def details(g,a,boxes,mask,state,tmp,flux,merge,seed,limit,guard=True,stop=lambda:False):
    result=a.copy()
    state['details']=[]
    occupied=np.zeros_like(g,bool)
    net=None
    candidates=detail_frames(g,boxes,state['rects'])
    explicit=state.get('guide',{}).get('frames',{})
    tasks=[]
    for i in explicit:
        if i>=len(boxes[0]):continue
        r=boxes[0][i]
        bodies=[j for j,b in enumerate(state['rects']) if s.intersection(r,b)>.55*s.area(b)]
        tasks.append((i,r,bodies,False))
    tasks.extend((i,r,bodies,False) for i,r,bodies in candidates[:limit] if i not in explicit)
    for j,b in enumerate(state['rects']):
        i=s.panel_for(b,boxes[0])
        if i<0 or any(i==k for k,_,_,_ in tasks):continue
        l,t,x,y=b
        if s.area(b)>.008*g.size or y-t<55 or y-t<1.15*(x-l):continue
        if s.area(boxes[0][i])<.16*g.size:continue
        dx,dy=round(.84*(y-t)),round(.76*(y-t))
        r=[max(0,l-dx),max(0,t-dy),min(g.shape[1],x+dx),min(g.shape[0],y+dy)]
        if limit:tasks.append((i,r,[j],True))
        break
    for i,r,bodies,tiny in tasks:
        if stop():break
        note=dict(panel=i,rect=r,figures=bodies,accepted=False,tiny=tiny)
        state['details'].append(note)
        folder=tmp/f'panel_{i}'
        folder.mkdir()
        gray=s.crop(g,r)
        cards=[v['card'] for j,v in state['hits'].items() if j in bodies]
        known=cards
        prompt=describe_palette(cards) or 'Natural skin tones even in shadows. Keep the existing lighting and consistent colors.'
        if state.get('guide'):
            import direction
            page=state['guide']
            guided=direction.prompt(page,i)
            if guided:prompt=guided
            elif page['scene'].get('crowd'):prompt='Keep background characters visually distinct.'
        if i in state.get('frames',{}):
            from continuity import hint
            prompt+=hint(state['frames'][i])
        note['prompt']=prompt
        try:
            short=max(gray.shape)<560
            note['side']=1152 if i in explicit and not short else (768 if short else 896)
            raw=flux(gray,folder,prompt,note['side'],seed)
            chosen,check=reg.align(gray,raw)
            note['alignment']=check
            if check['selected']<.67:continue
            local=merge(gray,chosen,False)
            local_mask=reg.protect_text(gray,([],[(max(0,l-r[0]),max(0,t-r[1]),min(gray.shape[1],x-r[0]),min(gray.shape[0],y-r[1])) for l,t,x,y in boxes[1] if s.intersection(r,[l,t,x,y])]))
            base=s.crop(a,r)
            if guard and bodies and not tiny:
                try:
                    import continuity
                    if net is None:net=s.session('skin',True)
                    prior=known[0] if len(known)==len(bodies)==1 else {}
                    vote=continuity.check_detail(net,gray,base,local,prior,local_mask|s.crop(mask,r))
                    note['consistency']=vote
                    if vote['reject']:continue
                except Exception as exc:
                    note['check_error']=str(exc)
                    continue
            # Do not let an independent close-up repaint a neighbour or its gutter.
            active=~(s.crop(mask,r)|s.crop(occupied,r)|local_mask)
            border=~s.crop(occupied,r)
            for k,other in enumerate(boxes[0]):
                if k==i or not s.intersection(r,other):continue
                l,t,x,y=other
                cut=np.s_[max(0,t-r[1]):y-r[1],max(0,l-r[0]):x-r[0]]
                active[cut]=False
                if guard:border[cut]=False
            if not active.any():continue
            # Keep some of the scene's illumination while accepting local texture.
            weight=.87 if bodies else .54
            combined=cv2.addWeighted(local,weight,base,1-weight,0)
            pad=max(8,min(gray.shape)//24)
            if tiny:
                l,t,x,y=state['rects'][bodies[0]]
                region=np.zeros_like(border)
                region[max(0,t-r[1]-10):y-r[1]+10,max(0,l-r[0]-10):x-r[0]+10]=True
                border&=region
                if guard:active&=region
            color=blend(base,combined,border,pad)
            color[~active]=base[~active]
            s.crop(result,r)[:]=color
            s.crop(occupied,r)[active]=True
            note.update(accepted=True,changed=int(np.any(color!=base,axis=2).sum()))
            Image.fromarray(color).save(folder/'detail.png')
        except Exception as exc:
            note['error']=str(exc)
    return result
