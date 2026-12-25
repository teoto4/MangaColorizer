"""Compile optional human guidance. Generated captions never become commands."""
import re
import cv2
import numpy as np
import semantic as s
import storyboard
from materials import bounded
from review import lab,unit

# Colour names are optional. A free-form description still travels to FLUX.
SWATCHES={
    'чёрные':('black','282329'),'тёмно-каштановые':('dark ash brown','564447'),
    'каштановые':('chestnut brown','754632'),'рыжие':('copper','b85924'),
    'русые':('dark blonde','917354'),'светлые':('blonde','d7b275'),
    'седые':('silver','b4b1b8'),'белые':('white','dad7d9'),
    'карие':('brown','6d4631'),'голубые':('light blue','559fc5'),
    'зелёные':('green','49875a'),'серые':('grey','788492'),'синие':('blue','315dac'),
    'фиолетовые':('purple','88549a'),'розовые':('pink','d06786'),
    'светлая':('fair','fac9af'),'тёплая светлая':('light warm peach','f7bd98'),
    'смуглая':('tan','c78663'),'тёмная':('dark brown','784535'),
    'яркие тёмно-каштановые':('rich dark chestnut brown','72372b'),
    'слабо-фиолетовые':('muted soft violet','9283a9'),
    'кремовая':('natural light warm ivory','ffd8ba')}
FIELDS=('name','hair','eyes','skin','clothes','extra')
ROLES={'мама':'mother','мать':'mother','сын':'son','сестра':'sister','бабушка':'grandmother',
       'отец':'father','дочь':'daughter','брат':'brother'}
def clean(x,limit=110):
    if not isinstance(x,str):raise ValueError('Ожидается текст')
    return ' '.join(x.split())[:limit]

def swatch(value):
    name=value.lower().replace('ё','е')
    for key,pair in SWATCHES.items():
        if name in (key.replace('ё','е'),pair[0]):return pair
    if re.fullmatch('#[0-9a-f]{6}',name):return name,name[1:]
    return value,None

def describe_clothes(text):
    vocabulary=[(r'т[её]мно[- ]син\w*','dark navy'),(r'красн\w*','red'),(r'бел\w*','white'),
                (r'ч[её]рн\w*','black'),(r'зелен\w*','green'),(r'син\w*','blue'),
                (r'свитер\w*','sweater'),(r'рубашк\w*','shirt'),(r'плать\w*','dress'),
                (r'костюм\w*','suit'),(r'футболк\w*','T-shirt'),(r'в полоску','with pinstripes')]
    for word,color in vocabulary:
        text=re.sub(r'\b'+word+r'\b',color,text,flags=re.I)
    return text

def compile_plan(data,answers):
    """Check all coordinates against the scan. Use the original names and hashes."""
    chars={}
    for c in answers['chars']:
        key=c['key']
        if not re.fullmatch(r'C\d{1,5}',key) or key in chars:raise ValueError('Некорректная карточка')
        person=c.get('person','unknown')
        if person not in ('man','woman','unknown'):raise ValueError('Некорректная роль')
        chars[key]=dict(key=key,person=person,**{k:clean(c.get(k,'')) for k in FIELDS})
    if len(answers['links'])!=len(data['faces']) or len(answers['scenes'])!=len(data['pages']):
        raise ValueError('Состав главы изменился')
    plan={}
    pages=data['pages']
    for k,page in enumerate(pages):
        form=answers['scenes'][k]
        place=form.get('place','')
        light=form.get('light','')
        if place not in ('',*storyboard.PLACES) or light not in ('',*storyboard.LIGHT):
            raise ValueError('Неизвестный тип освещения')
        scene=dict(place=place,light=light,note=clean(form.get('note',''),240),crowd=bool(form.get('crowd')),
                   cut=bool(form.get('cut')),warm=bool(form.get('warm')))
        if form.get('reuse') and 'repeat' in page:
            scene['reuse']=pages[page['repeat']]['sha']
        plan[page['name']]=dict(sha=page['sha'],scene=scene,cast=[],frames={},areas=[],single=len(page['panels'])==1)
        if len(form.get('zones',[]))>64:raise ValueError('Слишком много зон света')
        zones=[]
        for area in form.get('zones',[]):
            w,h=page['size']
            l,t,r,b=map(int,area['rect'])
            if not (0<=l<r<=w and 0<=t<b<=h and min(r-l,b-t)>=12):
                raise ValueError('Уточните границы сцены')
            value=area['light']
            if value not in ('daylight','night','artificial','sunset'):raise ValueError('Уточните свет')
            zones.append(dict(light=value,rect=[l,t,r,b]))
        if zones:plan[page['name']]['zones']=zones
        for area in form.get('areas',[]):
            kind=area['kind']
            if kind not in ('skin','keep'):raise ValueError('Неизвестный материал')
            w,h=page['size']
            x,y,u,v=map(int,area['rect'])
            if not (0<=x<u<=w and 0<=y<v<=h and min(u-x,v-y)>=12):
                raise ValueError('Неверные границы материала')
            plan[page['name']]['areas'].append(dict(kind=kind,rect=[x,y,u,v]))
        for f,note in form.get('frames',{}).items():
            if not f.isdecimal() or int(f)>=len(page['panels']):raise ValueError('Неизвестный кадр')
            if clean(note):plan[page['name']]['frames'][int(f)]=clean(note)
    def attach(item,key,clothes):
        if not key:return
        if key not in chars:raise ValueError('Нет такой карточки')
        target=plan[pages[item['page']]['name']]
        card=chars[key].copy()
        if clothes:card['clothes']='' if clothes=='-' else clean(clothes)
        target['cast'].append(dict(card=card,panel=item['panel'],view=item['view'],face=item['face'],rect=item['rect']))
    for i,(face,key) in enumerate(zip(data['faces'],answers['links'])):
        attach(face,key,answers.get('outfits',{}).get(str(i),''))
    for entry in answers.get('extra',[]):
        k=entry['page']
        if type(k)!=int or not 0<=k<len(pages):raise ValueError('Нет такой страницы')
        w,h=pages[k]['size']
        l,t,r,b=map(int,entry['face'])
        if not (0<=l<r<=w and 0<=t<b<=h and min(r-l,b-t)>=12):raise ValueError('Выделите лицо крупнее')
        face=[l,t,r,b]
        v=storyboard.expand(face,w,h)
        attach(dict(page=k,face=face,view=v,rect=v,panel=s.panel_for(face,pages[k]['panels'])),
               entry['key'],entry.get('clothes',''))
    return plan

def describe(card):
    fields=[]
    for field in ('hair','eyes','skin'):
        if not card.get(field):continue
        value,color=swatch(card[field])
        # A rare iris colour in a global prompt leaks into objects, clothes
        # and other faces. Restrict known colours to the matched eyes below.
        if field=='eyes' and color:continue
        fields.append(value+' '+field)
    if card.get('clothes'):fields.append('only on the existing garment: '+describe_clothes(card['clothes']))
    if card.get('extra'):fields.append(card['extra'])
    if not fields:return ''
    role=ROLES.get(card['name'].lower(),card['person'] if card['person']!='unknown' else 'person')
    return role.capitalize()+' with '+', '.join(fields)+'.'

def local_light(page,rect,*,fallback=True):
    for zone in reversed(page.get('zones',[])):
        if s.intersection(rect,zone['rect'])>.6*s.area(rect):
            return zone['light']
    return page['scene'].get('light','') if fallback else ''

def grade(g,a,mask,page,state,palette_mask=None):
    """Local reflected light only. Do not copy shapes, replace values or tint paper."""
    zones=list(page.get('zones',[]))
    if page['scene'].get('light')=='night':
        zones.insert(0,dict(light='night',rect=[0,0,g.shape[1],g.shape[0]]))
    if not zones:return a
    protect=mask.copy()
    for area in page.get('areas',[]):
        if area['kind']=='keep':s.crop(protect,area['rect'])[:]=True
    tone=np.zeros_like(g,'uint8')
    for j,z in enumerate(zones,1):s.crop(tone,z['rect'])[:]=j
    delta=np.zeros((*g.shape,2),'f')
    chroma=lab(a)
    stats=state['lighting']=[]
    strength=np.clip((g.astype('f')-38)/65,0,1)*np.clip((248.-g)/65,0,1)
    strength*=np.clip((48-unit(chroma))/28,.18,1)
    if palette_mask is not None:
        # Reflected light is visible on a locked material, but is weaker
        # than the grade used on surrounding surfaces of unknown colour.
        strength[palette_mask]*=.45
    for j,z in enumerate(zones,1):
        q=(tone==j)&~protect
        if not q.any():continue
        if z['light']=='night':
            # Avoid a second blue cast when the model already rendered cool shadows.
            cold=np.clip((chroma[:,:,1]+16)/16,0,1)
            delta[q]=np.float32([1,-12])*cold[q,None]
        elif z['light']=='sunset':delta[q]=np.float32([4,8])
        elif z['light']=='daylight':delta[q]=np.float32([-1,-3])
        else:delta[q]=np.float32([1,3])
        stats.append(dict(**z,eligible=int(q.sum())))
    weight=cv2.GaussianBlur(delta,(0,0),2.5)
    use=(tone>0)&~protect
    return bounded(a,protect,strength*use,chroma+weight)

def prompt(page,panel=None):
    if not page:return ''
    hints=[]
    group=[f for f in page['cast'] if panel is None or f['panel']==panel]
    seen=set()
    for item in group:
        card=item['card']
        cue=describe(card)
        if not cue or cue in seen:continue
        seen.add(cue)
        others=[f for f in group if f['card']['key']!=card['key'] and f['card']['person']==card['person']]
        if others:
            # Give a left/right anchor only where two people really share a panel.
            peers=[f for f in others if f['panel']==item['panel']]
            if len(peers)>1:continue
            if peers:cue=('Left: ' if item['face'][0]<peers[0]['face'][0] else 'Right: ')+cue
            elif not card.get('clothes') and not card.get('extra'):continue
        hints.append(cue)
    scene=page['scene']
    if scene['place'] in ('indoor','outdoor'):hints.append(scene['place'].capitalize()+' scene.')
    light=scene['light']
    if panel is not None:light=page.get('panel_light',{}).get(str(panel),light)
    tone={'daylight':'natural daylight','artificial':'soft artificial lighting','night':'night light','sunset':'sunset lighting'}.get(light)
    if tone:hints.append(tone.capitalize()+'.')
    if scene['warm']:hints.append('Warm memories, soft amber background light. Keep object colors.')
    if scene['crowd']:hints.append('Background people are distinct extras with independent clothing colors.')
    if scene['note']:hints.append(scene['note'])
    if panel is None and set(page.get('frames',{}))=={0} and page.get('single'):
        hints.insert(0,page['frames'][0])
    if panel is not None and panel in page['frames']:hints.insert(0,page['frames'][panel])
    return ' '.join(hints)[:780]

def frame_overrides(state,panels):
    page=state.get('guide')
    if not page:return
    frames=state.setdefault('frames',{})
    scene=page['scene']
    for idx in range(len(panels)):
        row=frames.setdefault(idx,dict(tracks=[],place='unknown',light='unknown',site='other'))
        if scene['place'] in ('indoor','outdoor'):
            row.update(place=scene['place'],guided=True)
            compatible={'indoor':{'room','entry','other'},'outdoor':{'entry','street','park','other'}}
            if row.get('site') not in compatible[scene['place']]:
                row['site']='other'
        if scene['light'] in storyboard.LIGHT and scene['place']!='mixed':
            row.update(light=scene['light'],guided=True)
        if page.get('zones'):
            value=local_light(page,panels[idx],fallback=scene['place']!='mixed')
            if value:
                row.update(light=value,guided=True)
                page.setdefault('panel_light',{})[str(idx)]=value

def face_key(state,rect):
    links={x['card']['key'] for x in state.get('guide',{}).get('cast',[])
           if s.intersection(rect,x['face'])>.62*s.area(x['face'])}
    return next(iter(links)) if len(links)==1 else None

def outfit(g,a,mask,item,net,owned=None):
    """Restrict a named garment tone to the existing textile, excluding adjacent skin."""
    garment=item['card']['clothes'].lower()
    if re.search(r'\b(red|красн\w*)\b',garment):target=np.array([57,32],'f')
    elif re.search(r'\b(navy|т[её]мно[- ]син\w*)\b',garment):target=np.array([4,-18],'f')
    elif re.search(r'\b(white|бел\w*)\b',garment):target=np.array([0,-3],'f')
    else:return 0
    r=item['rect']
    raw=s.crop(g,r)
    view=s.crop(a,r)
    original=s.segment(net,raw)
    labels=s.segment(net,view)
    old=lab(view)
    valid=(raw>48)&~s.crop(mask,r)
    if owned is not None:valid&=owned
    tops=(labels==10)&valid
    shared=tops&(original==10)
    if shared.sum()<max(160,.05*raw.size):return 0
    base=np.median(old[shared],axis=0)
    if unit(base-target)<4:return 0
    # Do not let a small reference tint an entire multicoloured costume.
    if target[0]>35 and base[0]<16:return 0
    if target[1]<-10 and np.median(raw[shared])>188:return 0
    if unit(target)<5 and np.median(raw[shared])<176:return 0
    nearby=unit(old-base)<24
    anchors=tops&nearby
    region=cv2.dilate(anchors.astype('uint8'),np.ones((13,13),np.uint8))>0
    use=(anchors|(region&nearby&(original==10)))&valid
    edge=cv2.distanceTransform(np.pad(use.astype('uint8'),1),cv2.DIST_L2,3)[1:-1,1:-1]
    alpha=np.minimum(edge/5.,1.)*.90
    new=bounded(view,~use,alpha,target+.52*(old-base))
    count=int(np.any(new!=view,axis=2).sum())
    view[:]=new
    return count

def eye_region(raw,view,box,mono,color,net):
    """Look for eyes in both colour and line art, at portrait and head scale."""
    x,y,u,v=box
    dx,dy=u-x,v-y
    both=lambda left,right:np.isin(left,(4,5))&np.isin(right,(4,5))
    joint=both(mono,color)
    if min(dx,dy)>=60:
        rect=[max(0,x-int(dx*.42)),max(0,y-int(dy*.42)),
              min(raw.shape[1],u+int(dx*.42)),min(raw.shape[0],v+int(dy*.42))]
        roi=s.crop(joint,rect)
        roi|=both(s.segment(net,s.crop(raw,rect)),s.segment(net,s.crop(view,rect)))
    # The parser can also flag an open mouth. Restrict changes to eye height.
    # White paper can represent a brightly coloured iris in a monochrome page.
    # Keep neutral catchlights white, and require nearby line work.
    yy,xx=np.ogrid[:raw.shape[0],:raw.shape[1]]
    joint&=(yy>=y)&(yy<y+.64*dy)&(xx>=x)&(xx<u)
    distance=cv2.distanceTransform((raw>=180).astype('uint8'),cv2.DIST_L2,3)
    bright=(unit(lab(view))>16)&(distance<max(3.,.055*min(dx,dy)))
    return joint&(raw>43)&((raw<211)|bright)

def correct(g,a,mask,page,state,net=None,palette_mask=None,panels=None):
    """Apply explicit swatches to agreed material masks near linked faces."""
    seen=np.zeros_like(mask)
    mask=mask.copy()
    for area in page.get('areas',[]):
        if area['kind']=='keep':s.crop(mask,area['rect'])[:]=True
    out=a.copy()
    notes=state['guided_hair']=[]
    def mark(r,affected):
        if palette_mask is not None:s.crop(palette_mask,r)[affected]=True
    owners=[None]*len(page['cast'])
    if panels is not None and page['cast'] and any(
        any(item['card'].get(key) for key in ('hair','skin','clothes')) for item in page['cast']
    ):
        import ownership
        if net is None:net=s.session('skin',True)
        owners=ownership.infer(g,a,page,{**state,'ownership_panels':panels},net)
    for item,owner in zip(page['cast'],owners):
        c=item['card']
        _,code=swatch(c.get('hair',''))
        _,eyes=swatch(c.get('eyes',''))
        _,skin=swatch(c.get('skin',''))
        if not (code or eyes or skin or c.get('clothes')):continue
        x,y,u,v=item['face']
        dx,dy=u-x,v-y
        r=[max(0,x-int(dx*1.2)),max(0,y-int(dy*1.35)),min(g.shape[1],u+int(dx*1.2)),min(g.shape[0],v+int(dy*1.75))]
        tight=r
        if owner is not None:
            w=owner['rect']
            r=[min(w[0],r[0]),min(w[1],r[1]),max(w[2],r[2]),max(w[3],r[3])]
        def place_owned(key):
            placed=np.zeros((r[3]-r[1],r[2]-r[0]),bool)
            if owner is not None:
                l,t,u,v=owner['rect']
                placed[t-r[1]:v-r[1],l-r[0]:u-r[0]]=owner[key]
            return placed
        if net is None:net=s.session('skin',True)
        view=s.crop(out,r)
        raw=s.crop(g,r)
        grid_y,grid_x=np.ogrid[r[1]:r[3],r[0]:r[2]]
        local_face=(x-r[0],y-r[1],u-r[0],v-r[1])
        d0=((grid_x-(x+u)/2)/dx)**2+((grid_y-(y+v)/2)/dy)**2
        avoid=s.crop(mask|seen,r).copy()
        for other in page['cast']:
            if other['card']['key']==c['key'] or not s.intersection(r,other['face']):continue
            x,y,u,v=other['face']
            d1=((grid_x-(x+u)/2)/(u-x))**2+((grid_y-(y+v)/2)/(v-y))**2
            avoid|=d1<=d0
        mono=s.segment(net,raw)
        color=s.segment(net,view)
        hair=(mono==3)&(color==3)&~avoid&(raw>43)
        if owner is not None:
            from ownership import attached
            connected=place_owned('hair')
            local=hair&(grid_x>=tight[0])&(grid_x<tight[2])&(grid_y>=tight[1])&(grid_y<tight[3])
            if connected.sum()>=70:
                hair=(connected|attached(local|connected,connected,5))&~avoid&(raw>43)
            else:hair=local
        note=dict(key=c['key'],rect=r,pixels=int(hair.sum()),changed=0)
        notes.append(note)
        if owner is not None:
            note['ownership']={key:int(owner[key].sum()) for key in ('hair','skin','textile')}
        if c.get('clothes') and face_key(state,item['rect'])==c['key'] and (
            owner is None or note['ownership']['textile']>=160
        ):
            garment=item['rect']
            previous=s.crop(out,garment).copy()
            owned=None
            if owner is not None:
                l,t,u,v=owner['rect']
                full=np.zeros_like(mask)
                full[t:v,l:u]=owner['textile']
                owned=s.crop(full,garment)
            note['garment']=outfit(g,out,mask|seen,item,net,owned)
            affected=np.any(s.crop(out,garment)!=previous,axis=2)
            mark(garment,affected)
            s.crop(seen,garment)[affected]=True
        if skin:
            target=lab(np.array([list(bytes.fromhex(skin))],np.uint8)[None])[0,0]
            l,t,u,v=local_face
            use=(mono==2)&(color==2)&~avoid&(raw>43)&(raw<247)
            use&=(grid_x>=l)&(grid_x<u)&(grid_y>=t)&(grid_y<v)
            if use.sum()>=100:
                before=lab(view)
                base=np.median(before[use],axis=0)
                alpha=np.minimum(cv2.distanceTransform(use.astype('uint8'),cv2.DIST_L2,3)/4,1.)
                revised=bounded(view,~use,alpha*.85,target+.34*(before-base))
                note['skin']=int(np.any(revised!=view,axis=2).sum())
                mark(r,use)
                view[:]=revised
            if owner is not None:
                body=place_owned('skin')&~avoid&~use&(raw>53)&(raw<247)
                if body.sum()>=100:
                    before=lab(view)
                    base=np.median(before[body],axis=0)
                    edge=cv2.distanceTransform(body.astype('uint8'),cv2.DIST_L2,3)
                    feather=max(9,min(40,int(dx*.25)))
                    weight=np.minimum(edge/feather,1.)*.68
                    delta=np.clip(target-before+.42*(before-base),-14,14)
                    revised=bounded(view,~body,weight,before+delta)
                    note['body_skin']=int(np.any(revised!=view,axis=2).sum())
                    mark(r,body)
                    view[:]=revised
        if eyes:
            target=lab(np.array([list(bytes.fromhex(eyes))],np.uint8)[None])[0,0]
            use=eye_region(raw,view,local_face,mono,color,net)&~avoid
            if use.sum()>=12:
                alpha=cv2.GaussianBlur(use.astype('f'),(3,3),.65)*use
                revised=bounded(view,avoid,alpha*.97,target+.06*lab(view))
                changed=np.any(view!=revised,axis=2)
                note['eyes']=int(changed.sum())
                mark(r,use)
                s.crop(seen,r)[changed]=True
                view[:]=revised
        if not code or hair.sum()<max(70,.02*dx*dy):continue
        before=lab(view)
        median=np.median(before[hair],axis=0)
        target=lab(np.array([list(bytes.fromhex(code))],np.uint8)[None])[0,0]
        # A soft edge on the agreed mask retains strands and specular highlights.
        support=cv2.dilate(hair.astype('uint8'),np.ones((9,9),np.uint8))>0
        near=support&((mono==3)|(color==3))&(unit(before-median)<32)
        use=(hair|near)&~avoid
        edge=cv2.distanceTransform(np.pad(use.astype('uint8'),1),cv2.DIST_L2,3)[1:-1,1:-1]
        boundary=cv2.distanceTransform(np.pad(np.ones_like(raw),1),cv2.DIST_L2,3)[1:-1,1:-1]
        alpha=np.minimum(edge/3.,1.)*.94*np.minimum(boundary/max(10,.12*min(raw.shape)),1.)
        shade=cv2.cvtColor(view,cv2.COLOR_RGB2LAB)
        swatch_lab=cv2.cvtColor(np.array([[list(bytes.fromhex(code))]],np.uint8),cv2.COLOR_RGB2LAB)[0,0]
        # Nudge over-bright hair towards a dark swatch while retaining line
        # art and gradients. Preserve bright highlights and avoid lifting shadows.
        shift=np.clip(np.median(shade[:,:,0][hair])-float(swatch_lab[0])-20,0,32)
        material=view.copy()
        if shift>0:
            luma=shade[:,:,0].astype('f')
            shade[:,:,0]=np.rint(luma-shift*alpha*np.clip((245.-luma)/38,0,1)*np.clip(luma/65,0,1)).clip(0,255)
            material[use]=cv2.cvtColor(shade,cv2.COLOR_LAB2RGB)[use]
        candidate=bounded(material,avoid,alpha,target+.28*(before-median))
        mark(r,use)
        changed=np.any(candidate!=view,axis=2)
        note.update(changed=int(changed.sum()),before=median.tolist(),target=target.tolist())
        s.crop(seen,r)[changed]=True
        view[:]=candidate
    return out
