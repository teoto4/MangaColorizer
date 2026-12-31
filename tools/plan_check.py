"""Reconcile ambiguous identifiers and incomplete garment records before MOSS."""
from collections import Counter
from copy import deepcopy
import re

from book_context import key
from mip.cloth_book import ensure


class UnclearGarment(ValueError):
    """The check succeeded but a fragment could not be tied to a garment."""


SETTING_NOTE=(' Сопоставь независимое наблюдение setting_check с текущим сканом. '
    'Сохранение героев не означает того же места. Если видны подтверждения, укажи '
    'в location конкретное место, в place_evidence его признаки. Включи ключевые видимые '
    'поверхности окружения и их цвета в objects. Сохрани сомнения, если признаки не совпадают.')


def establishing_views(boxes,size):
    """A large scene alongside a small landscape insert can hide the actual setting."""
    w,h=size
    def area(bb):
        x,y,r,b=bb
        return (r-x)*(b-y)
    ranked=sorted([b for b in boxes if .025*w*h<=area(b)<.8*w*h],key=area,reverse=True)
    if not ranked or area(ranked[0])<.2*w*h:
        return []
    wide=next((bb for bb in ranked if area(bb)<=.12*w*h and bb[2]-bb[0]>=1.5*(bb[3]-bb[1])),None)
    if wide is None:
        return []
    chosen=ranked[:3]
    if wide not in chosen:
        chosen[-1]=wide
    return [[max(0,l-18),max(0,t-18),min(w,r+18),min(h,b+18)] for l,t,r,b in chosen]


def setting_check(src,ask):
    """Check only the current scan. Never supply the previous room as an answer."""
    import book_pairs as bp
    import numpy as np
    boxes,_=bp.layout.layout(np.asarray(src.convert('L')),session=bp.detector())
    frames=establishing_views(boxes,src.size)
    if not frames:
        return None
    payload=dict(images='Первое изображение — весь скан, следующие — его же фрагменты.',
                 source_size=list(src.size),boxes=frames)
    reading=ask(payload,[src]+[src.crop(b) for b in frames])
    if reading['status']=='uncertain':
        return dict(boxes=frames,reading=dict(setting='',evidence=[],
                    uncertain=(reading['uncertain'] or reading['reason'] or 'Место не установлено.')[:180]))
    observations=[{k:v[:140] for k,v in entry.items()} for entry in reading['evidence'][:6]
                  if entry['where'].strip() and entry['visible'].strip() and entry['meaning'].strip()]
    if not observations or not reading['setting'].strip():
        return None
    return dict(boxes=frames,reading=dict(setting=reading['setting'][:400],
                evidence=observations,uncertain=reading['uncertain'][:180]))


def portrait_corners(frames,matches):
    """Find a pair of likely head locations without assuming the proposed IDs are right."""
    hints={}
    for frame in frames:
        for obj in frame['objects']:
            part=set(key(obj['part']).split())
            if not part.intersection({'face','hair','head','eyes','eye','glasses','spectacles'}):
                continue
            panel=set(re.findall('[a-z]+',frame['where'].lower()))
            detail=set(re.findall('[a-z]+',obj['at'].lower()))
            def side(a,b):
                for words in (panel,detail):
                    if words&a and words&b:
                        return None
                    if words&a:
                        return 0
                    if words&b:
                        return 1
            x=side({'left'},{'right'})
            y=side({'upper','top'},{'lower','bottom'})
            if x is not None and y is not None:
                hints.setdefault(key(obj['owner']),(x,y))
    for name,ids in matches.items():
        if name in hints:
            for other in ids:
                loc=hints.get(key(other))
                if loc and loc!=hints[name]:
                    return [hints[name],loc]
    return []


def questions(answer, data, local_cast=None):
    seen=Counter()
    clothes=[]
    panels=[]
    for frame in answer['frames']:
        who=set()
        for obj in frame['objects']:
            person=key(obj['owner'])
            if person and person!='scene':
                who.add(person)
            if obj['kind']=='garment' and (obj['state'] in ('visible','partial') or not obj['zone']):
                clothes.append(dict(index=len(clothes),where=frame['where'],item=obj))
        seen.update(who)
        panels.append(dict(where=frame['where'],owners=sorted(who)))
    known={key(c['owner']):c['owner'] for c in (data['cast'] if local_cast is None else local_cast)}
    previous={key(c['owner']):c['owner'] for c in data['memory']['base_tones']}
    known.update(previous)
    for entry in data['memory'].get('people',[]):
        known.setdefault(key(entry['owner']),entry['owner'])
    # A new camera angle can split a lead even when the real ID is also on
    # this page. Exclude people seen together, not everyone on this sheet.
    matches={}
    for who in sorted(seen):
        if who in known or seen[who]<2:
            continue
        together={k for p in panels if who in p['owners'] for k in p['owners']}
        choices=[v for k,v in known.items() if k!='scene' and k not in together]
        if choices:
            matches[who]=choices
    candidates=list(matches)
    if not candidates and not clothes:
        return None
    available=list(dict.fromkeys(v for names in matches.values() for v in names))
    return dict(number=data['number'],images=list(data['images']),cast=data['cast'],current_cast=local_cast,
                previous=data['memory']['nearby'][:5],people=data['memory'].get('people',[]),
                events=data['memory'].get('events',[]),
                corners=portrait_corners(answer['frames'],matches),
                focus=[p['where'] for p in panels if set(p['owners']).intersection(candidates)],
                allowed=available,allowed_by_candidate=matches,
                panel_ids=panels if candidates else [],candidates=candidates,garments=clothes)


def focus_images(query, images):
    """Include a native detail. Do not anchor the reader to the disputed summary."""
    focus=query.pop('focus')
    corners=query.pop('corners',[])
    if not focus or len(images)>=4:
        return images
    src=images[0]
    w,h=src.size
    if corners:
        from PIL import Image
        dw,dh=(w+1)//2,max(1,round(.4*h))
        pair=Image.new('RGB',(2*dw+8,dh),'#888888')
        notes=[]
        for i,(x,y) in enumerate(corners):
            l,t=(w-dw)*x,(h-dh)*y
            pair.paste(src.crop((l,t,l+dw,t+dh)),(i*(dw+8),0))
            notes.append(('нижний' if y else 'верхний')+(' правый' if x else ' левый'))
        query['images'].append('Два увеличения первого скана слева направо — '+
            ' и '.join(notes)+' углы. Это не новые кадры. Сопоставь видимые приметы лиц, '
            'включая обрезанные краем скана. Проверь по основному изображению, '
            'показывают ли эти кадры одно продолжающееся действие или разных людей.')
        return [*images,pair]
    import book_pairs as bp
    import numpy as np
    boxes,_=bp.layout.layout(np.asarray(src.convert('L')),session=bp.detector())
    def rank(box):
        x,y,r,b=box
        xmid,ymid=(x+r)/(2*w),(y+b)/(2*h)
        words=set(focus[0].lower().split())
        distance=0
        if words & {'top','upper'}:
            distance+=ymid
        elif words & {'lower','bottom'}:
            distance+=1-ymid
        if 'left' in words:
            distance+=xmid
        elif 'right' in words:
            distance+=1-xmid
        return -1 if distance>.6 else (r-x)*(b-y)/(w*h)-distance
    usable=[box for box in boxes if .04*w*h<(box[2]-box[0])*(box[3]-box[1])<.67*w*h]
    if not usable:
        return images
    x,y,r,b=max(usable,key=rank)
    if rank((x,y,r,b))==-1:
        return images
    box=(max(0,x-12),max(0,y-12),min(w,r+12),min(h,b+12))
    query['images'].append('detail of current original, not another panel')
    return [*images,src.crop(box)]


def compare(query,images,ask):
    """Keep the original labels local when comparing two views on one sheet."""
    if not query['corners'] or query['garments']:
        detail=focus_images(query,images)
        return ask(query,detail),detail
    packet=dict(query,images=query['images'][:1])
    detail=focus_images(packet,images[:1])
    taken={key(o) for p in query['panel_ids'] for o in p['owners']}
    taken.update(key(v) for v in query['allowed'])
    hidden={}
    i=1
    for candidate in query['candidates']:
        while 'figure '+str(i) in taken:
            i+=1
        hidden[candidate]='figure '+str(i)
        i+=1
    packet.update(cast=query['current_cast'],candidates=list(hidden.values()),
        allowed_by_candidate={hidden[k]:v for k,v in query['allowed_by_candidate'].items()},
        panel_ids=[dict(p,owners=[hidden.get(o,o) for o in p['owners']]) for p in query['panel_ids']],
        comparison=('Сначала независимо рассмотри ОБА увеличения. У каждого опиши только видимую '
            'часть головы и контур лица у края кадра, причёску, отличительные приметы и аксессуары. '
            'Для каждого назови адрес детали. Затем сопоставь их со сканом, участниками предыдущих '
            'событий и голосами по репликам. Названия figure условны, не означают нового человека. '
            'Если считаешь, что два человека одновременно в кадре, укажи, где в границах ОДНОГО '
            'рисунка видны две разные головы. Не считай людей в других кадрах на том же листе. '
            'Ответ о совпадении обоснуй в evidence, без пересказа процесса проверки.'))
    trial=ask(packet,detail)
    restore={v:k for k,v in hidden.items()}
    ensure(all(o['candidate'] in restore for o in trial['owners']),'Неизвестный номер фигуры.')
    reply=dict(trial,owners=[dict(o,candidate=restore[o['candidate']]) for o in trial['owners']])
    # Include the real neighbouring scans again when rebuilding the page plan.
    return reply,images


def reconcile(answer, query, reply):
    """A second reading can never add geometry, colours or arbitrary identities."""
    ensure(reply['status']=='ok' and reply['synopsis'].strip(),'Нужна проверка пересказа.')
    names={}
    for a in reply['owners']:
        who,match=a['candidate'],a['match']
        ensure(who in query['candidates'] and who not in names and a['evidence'].strip()
               and (not match or (match in query['allowed_by_candidate'][who] and match not in names.values())),
               'Не подтверждена связь с персонажем книги.')
        names[who]=match
    ensure(set(names)==set(query['candidates']),'Не все персонажи проверены.')
    fixes={a['index']:a for a in reply['garments']}
    ensure(len(fixes)==len(reply['garments']) and set(fixes)==set(range(len(query['garments']))),
           'Ответ о костюме не соответствует списку вещей.')
    out=deepcopy(answer)
    # Keep the first reading intact for a wardrobe-only clarification.
    # A changed identity requires a new panel plan in the caller.
    n=0
    for frame in out['frames']:
        for obj in frame['objects']:
            match=names.get(key(obj['owner']))
            if match:
                obj['owner']=match
            if obj['kind']=='garment' and (obj['state'] in ('visible','partial') or not obj['zone']):
                fix=fixes[n]
                ensure(fix['evidence'].strip(),'Нет основания для привязки вещи.')
                if fix['state']=='unknown':
                    raise UnclearGarment('Не удалось уверенно определить состояние вещи.')
                obj.update(state=fix['state'],zone=fix['zone'],evidence=fix['evidence'])
                n+=1
    return out
