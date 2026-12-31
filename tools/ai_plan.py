"""Convert the shared vision response into the existing checked MOSS instructions."""
from pathlib import Path
import math
import re
from PIL import Image,ImageDraw

import book_pairs as bp
import ai_memory
import book_context as context
import manga_ai as ai
import moss_story_direction as direction
from mip.cloth_book import ensure
from mip.runtime import fingerprint,local
from moss_story_probe import instruction


def source(row):
    scan=row['scan']
    data=local(bp.ROOT/'input',Path(scan['file'])).read_bytes()
    ensure(bp.sha(data)==scan['sha256'],'Скан изменён. Обновите список страниц.')
    return Image.fromarray(bp.pixels(data,'RGB',scan['size']))


def contact(rows,group):
    cols=min(len(group),4)
    w,h=408,570
    sheet=Image.new('RGB',(cols*w,math.ceil(len(group)/cols)*h),'#333333')
    for j,i in enumerate(group):
        a=source(rows[i])
        a.thumbnail((w-8,h-30),Image.Resampling.LANCZOS)
        x,y=(j%cols)*w,(j//cols)*h
        sheet.paste(a,(x+(w-a.width)//2,y+25))
        ImageDraw.Draw(sheet).text((x+10,y+3),'# '+str(i+1),fill='#ffffff')
    return sheet


def group_data(rows,selected,group,previous,record=None):
    data=dict(order=[i+1 for i in group],selected_count=len(selected),total=len(rows),
                color_originals=[i+1 for i in group if rows[i]['mode']=='preserve'],
                previous=previous[-2:])
    if len(previous)>2:
        # The opening can be many thumbnail sheets away. Keep it even before
        # individual page readings exist, e.g. on a first desktop run.
        early=previous[:-2]
        cast={}
        counts={}
        for section in early:
            for c in section['cast']:
                who=context.key(c['owner'])
                if not who or who=='scene':
                    continue
                counts[who]=counts.get(who,0)+1
                cast.setdefault(who,dict(owner=c['owner'],first=section['numbers'][0],
                                        traits=c['traits'][:140]))
        if len(early)>12:
            early=[early[round(i*(len(early)-1)/11)] for i in range(12)]
        data['earlier']=dict(
            sections=[dict(numbers=s['numbers'],summary=s['summary'][:220]) for s in early],
            cast=[cast[k] for k in sorted(cast,key=lambda k:-counts[k])[:16]])
    if record and record['pages']:
        data['memory']=ai_memory.compact(record,group[0]+1)
    return data


def subject(text):
    return ' '.join(direction.wording(text).replace('_',' ').split())


def compact_prompt(page,swatches,*,budget=1024):
    # Include every visible material and address. Full observations remain in the receipt.
    lines=[]
    for frame in page['frames']:
        items=[]
        for o in frame['objects']:
            if o['state'] in direction.HIDDEN:
                continue
            spec=swatches[o['ref']]
            owner=spec['owner']
            who='' if owner=='scene' or o['state']=='detached' else owner+' '
            mode=direction.LABELS.get(o['state'],'')
            if o.get('bare'):
                mode='bare'
            items.append(' '.join(t for t in (who+spec['name'],spec['tone'],mode,o['at'].rstrip('.')) if t))
        if items:
            lines.append(frame['where']+', '+', '.join(items)+'.')
    text=dict(palette='Preserve ink and text.',story=' '.join([page['scene'],*lines]))
    try:
        return instruction(text,'C')[0]
    except ValueError:
        return grouped_prompt(page,swatches,budget=budget)


def panel_prompt(page,swatches,*,budget=1024):
    """Keep the palette inside its panel. Budget boundary hints before decorative detail."""
    blocks=[]
    options=[]
    for frame in page['frames']:
        groups={}
        for obj in frame['objects']:
            if obj['state'] in direction.HIDDEN:
                continue
            spec=swatches[obj['ref']]
            owner=spec['owner']
            if owner=='scene' or obj['state']=='detached':
                owner=''
            words=groups.setdefault(owner,[])
            mode=direction.LABELS.get(obj['state'],'')
            if obj.get('bare'):
                mode='bare'
            short=' '.join(s for s in (spec['tone'],spec['name'],mode) if s)
            where=obj['at'].strip().rstrip('.')
            if mode and mode not in ('worn','bare'):
                # Movement or detachment must stay with the visible location.
                short+=' '+where
            else:
                name=spec['name'].casefold()
                priority=(0 if mode=='bare' or name=='skin' or spec['kind']=='intimate'
                          or context.temporary(spec['kind'],name)
                          else 1 if spec['kind'] in ('fluid','garment') or
                          any(t in name.split() for t in ('hands','hand','rings','ring','bell','bells'))
                          else 2 if spec['kind']=='body' else 3)
                options.append((priority,words,len(words),' '+where))
            words.append(short)
        if groups:
            blocks.append((frame['where'],groups))
    def sentence():
        parts=['comic. Preserve ink and text.']
        for place,groups in blocks:
            phrases=[' '.join(filter(None,(owner,', '.join(terms)))) for owner,terms in groups.items()]
            parts.append(place+', '+'. '.join(phrases)+'.')
        return ' '.join(parts)
    left=budget-len(sentence())
    if left<0:
        return None
    action=' '+page['scene']
    tail=['']
    options.append((.5,tail,0,action))
    for _,terms,i,extra in sorted(options,key=lambda item:item[0]):
        if len(extra)<=left:
            terms[i]+=extra
            left-=len(extra)
    return sentence()+tail[0]


def grouped_prompt(page,swatches,*,budget=1024):
    """Keep entire directives, never cut a colour or address in the middle."""
    scoped=panel_prompt(page,swatches,budget=budget)
    palette={}
    addresses=[]
    places={}
    states={}
    for frame in page['frames']:
        for obj in frame['objects']:
            ref=obj['ref']
            if obj['state'] not in direction.HIDDEN:
                places.setdefault(ref,[]).append(frame['where'])
                states.setdefault(ref,set()).add(obj['state'])
    for frame_number,frame in enumerate(page['frames']):
        for obj in frame['objects']:
            if obj['state'] in direction.HIDDEN:
                continue
            spec=swatches[obj['ref']]
            owner=spec['owner']
            mode=direction.LABELS.get(obj['state'],'')
            if obj.get('bare'):
                mode='bare'
            ref=obj['ref']
            separate=obj['state']=='detached'
            specific=spec.get('temporary') or (owner=='scene' and spec.get('located')) or (
                spec['kind']=='garment' and (separate or len(places[ref])<len(page['frames'])
                                          or len(states[ref])>1))
            scope=', '.join(places[ref])+' ' if specific else ''
            if separate:
                scope=frame['where']+' loose '
            palette.setdefault(scope+('item' if separate else owner),{}).setdefault(
                spec['tone'],{})[spec['name']]=None
            who=owner if owner!='scene' and not separate else ''
            at=obj['at'].rstrip('.')
            # A bare area still needs an address after the long-form fallback.
            # Keep moves and off-body pieces scoped even on especially busy pages.
            rank=(0 if mode not in ('','worn','bare') else
                  1 if mode=='bare' or spec['kind']=='intimate' else
                  1.5 if spec['kind']=='fluid' or spec.get('temporary') else
                  2 if spec['name'].casefold()=='skin' else
                  3 if spec['kind']=='garment' else
                  4 if spec['kind']=='body' else 5)
            addresses.append((rank,frame_number,who,spec['name'],mode,at))
    groups={}
    for owner,tones in palette.items():
        parts=[color+' '+' and '.join(names) for color,names in tones.items()]
        groups[owner]=', '.join(parts)
    def format_header():
        return 'comic. Preserve ink and text. '+'. '.join(k+' '+v for k,v in groups.items())+'.'
    header=format_header()
    if len(header)>budget:
        if scoped is not None:
            return scoped
        raise ValueError('Палитра слишком длинная. Сократи формулировки.')
    sites={}
    remaining=budget-len(header)
    def add(j,who,phrase):
        nonlocal remaining
        label=page['frames'][j]['where']
        cost=len(phrase)+2
        if j not in sites:
            cost+=len(label)+2
        if who and who not in sites.get(j,{}):
            cost+=len(who)+1
        if cost>remaining:
            return False
        sites.setdefault(j,{}).setdefault(who,[]).append(phrase)
        remaining-=cost
        return True
    scene=''
    bare=[]
    # Reuse an existing panel/owner label for the exposed area when the text
    # is otherwise too long. Do not globalise an outfit across a page.
    def inline_state(j,who,name):
        nonlocal remaining
        prefix=page['frames'][j]['where']+' '+who
        extra='bare '+name+', '
        if not who or prefix not in groups or len(extra)>remaining:
            return False
        groups[prefix]=extra+groups[prefix]
        remaining-=len(extra)
        return True
    # Reserve the state for every visible panel before allocating optional addresses.
    for rank,j,who,name,mode,at in addresses:
        if mode=='bare':
            if scoped is None and inline_state(j,who,name):
                continue
            if not add(j,who,name+' bare'):
                if scoped is not None:
                    return scoped
                raise ValueError('Сократи названия. Не поместились состояния одежды.')
            bare.append((sites[j][who],len(sites[j][who])-1,at))
    for rank,j,who,name,mode,at in sorted(addresses,key=lambda a:a[0]):
        if rank and bare:
            for terms,k,hint in bare:
                if len(hint)+1<=remaining:
                    terms[k]+=' '+hint
                    remaining-=len(hint)+1
            bare.clear()
        if mode=='bare':
            continue
        if rank>=3 and not scene and len(page['scene'])+1<=remaining:
            scene=' '+page['scene']
            remaining-=len(scene)
        phrase=' '.join(s for s in (name,mode,at) if s)
        if not add(j,who,phrase) and rank==0:
            if scoped is not None:
                return scoped
            raise ValueError('Сократи адреса смены одежды в кадре.')
    if not scene and len(page['scene'])+1<=remaining:
        scene=' '+page['scene']
    lines=[]
    for j in sorted(sites):
        detail=[' '.join(filter(None,(who,', '.join(parts)))) for who,parts in sites[j].items()]
        lines.append(page['frames'][j]['where']+', '+'. '.join(detail)+'.')
    header=format_header()
    result=header+' '+' '.join(lines) if lines else header
    result+=scene
    ensure(len(result)<=budget,'Превышен размер текстовой инструкции.')
    if scoped is not None:
        # A panel-first form already binds each occurrence to its own frame.
        # Only trade it for a shorter shared palette if it recovers actual sites.
        def score(text):
            return sum(1 for rank,_,_,_,_,at in addresses if rank<=3 and at and at in text)
        if score(result)<=score(scoped) or any(mode=='bare' and at in scoped and at not in result
                                                for _,_,_,_,mode,at in addresses):
            return scoped
    return result


def compile_page(answer,memory,last,cover_present,*,budget=1024):
    ensure(type(budget) is int and 1024<=budget<=1780,'Недопустимый размер инструкции.')
    frames=[]
    tokens={}
    swatches={}
    seen=set()
    prior={(context.key(s['owner']),context.key(s['part']),s['kind']):s
           for s in memory['base_tones']}
    places={(context.key(s['location']),context.key(s['part']),s['kind']):s
            for s in memory.get('locations',[])}
    scene_parts={}
    garment_zones={}
    for frame in answer['frames']:
        for raw in frame['objects']:
            if raw['kind']=='garment':
                key=(context.key(subject(raw['owner'])),context.key(subject(raw['part'])))
                garment_zones.setdefault(key,set()).add(raw['zone'])
    observations=[]
    summaries=[]
    for j,frame in enumerate(answer['frames'],1):
        objects=[]
        where=subject(frame['where'])
        location=context.place(frame)
        fixtures={context.key(text) for text in frame.get('fixtures',[])}
        summaries.append(where+' — '+direction.wording(frame['action']))
        for raw in frame['objects']:
            owner,part=subject(raw['owner']),subject(raw['part'])
            kind=raw['kind']
            key=(context.key(owner),context.key(part),kind)
            if key[0]=='scene':
                owner='scene'
            ensure(len(owner)<=60 and len(part)<=72,'Сократите названия объектов.')
            owner=tokens.setdefault(owner.casefold(),owner)
            ref='.'.join(key)
            fixed=bool(owner=='scene' and location and kind=='prop' and key[1] in fixtures
                       and raw['state'] in ('visible','partial'))
            ephemeral=context.temporary(kind,part)
            if ephemeral:
                fixed=False
                if (kind=='fluid' and key[1] in context.AMBIGUOUS_FLUIDS
                        and raw['state'] not in direction.HIDDEN and
                        set(context.key(raw['tone']).split()) & {'yellow','gold','golden','ochre','amber','brown','straw'}):
                    raise ValueError('Уточни состав по источнику и репликам. Если он неизвестен, оставь нейтральные блики.')
            if owner=='scene' or ephemeral:
                # The same noun can appear in separate rooms in one panel sequence.
                ref+='@'+str(j)
            spec=dict(owner=owner,kind=kind,name=part,tone=subject(raw['tone']),temporary=ephemeral)
            if kind=='garment':
                zones=garment_zones[key[:2]]
                # Only a view of the whole garment can link two differently cropped views.
                whole='both' in zones and zones<={'both','upper','lower'}
                ensure(len(zones)==1 or whole,'У одной вещи разные зоны. Разделите наряды.')
                spec['zone']='both' if whole else raw['zone']
            if raw['cover'] and cover_present and owner!='scene':
                spec['cover']=dict(owner=owner,where='color original',evidence=raw['cover'])
            # A previously observed base tone is kept only for the same stable identity.
            previous=prior.get(key) if owner!='scene' and not ephemeral else None
            if fixed:
                place_key=(context.key(location),key[1],kind)
                previous=places.get(place_key)
                places.setdefault(place_key,dict(tone=spec['tone'],source='proposed'))
            if previous and not spec.get('cover'):
                spec['tone']=previous['tone']
            if owner=='scene' or ephemeral:
                scene_parts.setdefault(key,set()).add(spec['tone'])
                spec['located']=fixed
            spec=swatches.setdefault(ref,spec)
            obj=dict(ref=ref,at=raw['at'],state=raw['state'],evidence=raw['evidence'])
            if kind=='garment' and raw['zone']!=spec['zone']:
                obj['visible_zone']=raw['zone']
            for k in ('bare','return_basis','change'):
                if raw[k]:
                    obj[k]=raw[k]
            objects.append(obj)
            if raw['state'] not in direction.HIDDEN:
                seen.add(kind)
                observations.append(dict(owner=owner,part=part,kind=kind,tone=spec['tone'],
                    panel=j,timeline=frame['timeline'],state=obj['state'],at=obj['at'],
                    evidence=obj['evidence'],location=location,fixed=fixed,zone=raw['zone'],
                    place_evidence=frame.get('place_evidence','')[:200] if location else '',
                    prior_number=(previous or {}).get('number') if not spec.get('cover') else None,
                    source='cover' if spec.get('cover') else
                    (previous or {}).get('source','proposed')))
        frames.append(dict(id='P'+str(j),where=where,action=frame['action'],
                           timeline=subject(frame['timeline']),objects=objects))
    ensure(bool(frames) and bool(observations),'Нет видимых объектов для цветовой инструкции.')
    page=dict(scene=direction.wording(answer['scene']),frames=frames,
              review={kind:('visible' if kind in seen else 'none') for kind in direction.KINDS})
    plan=dict(owners={v:v for v in tokens.values()},swatches=swatches)
    compiled,state=direction.render(plan,page,last,check_length=False)
    if any(len(tones)>1 for tones in scene_parts.values()):
        # Avoid an unscoped "wall blue, wall green" palette.
        for spec in swatches.values():
            if spec['owner']=='scene':
                spec['located']=True
        prompt=compact_prompt(page,swatches,budget=budget)
    else:
        try:
            prompt=instruction(compiled,'C')[0]
        except ValueError:
            prompt=compact_prompt(page,swatches,budget=budget)
    return dict(synopsis=direction.wording(answer['synopsis']),panels='\n'.join(summaries),
                story=compiled['story'],palette=compiled['palette'],observations=observations,
                uncertain=answer['uncertain'],prompt=prompt,format=direction.VERSION,
                wardrobe=[[list(k),v] for k,v in sorted(state.items())]),state


def achromatic(observations):
    neutral={'black','gray','grey','white','dark','light','pale','mid','deep','neutral',
             'charcoal','silver','medium','soft','shiny','transparent','clear','ivory'}
    return bool(observations) and all(set(re.findall('[a-z]+',o['tone'].lower()))<=neutral
                                      for o in observations)


def page_reading(answer,observations):
    """Keep only named people tied to a visible owner and a specific text panel."""
    owners={context.key(o['owner']):o['owner'] for o in observations if o['owner']!='scene'}
    names=[]
    for rec in answer.get('names',[]):
        owner=owners.get(context.key(rec['owner']))
        name,quote,evidence=(' '.join(rec[k].split()) for k in ('name','quote','evidence'))
        if (not owner or not 1<=rec['panel']<=len(answer['frames']) or
                not name or not name[0].isalpha() or len(name)>70 or not quote or not evidence):
            continue
        names.append(dict(owner=owner,name=name,panel=rec['panel'],quote=quote[:160],
                          evidence=evidence[:240]))
    return dict(names=names,event=' '.join(answer.get('event','').split())[:240])


def address_conflicts(names,people):
    """A prior reading is evidence, not proof. Never move an owner or a colour by name."""
    known={context.key(p['name']).replace('ё','е'):p for p in people}
    out=[]
    for r in names:
        prior=known.get(context.key(r['name']).replace('ё','е'))
        if prior and context.key(r['owner'])!=context.key(prior['owner']):
            out.append(dict(name=r['name'],panel=r['panel'],candidate=r['owner'],
                            earlier=prior['owner'],source=prior['number']))
    return out


ADDRESS_REVIEW=(
    'В address_check указано расхождение имени с предыдущим чтением. Проверь каждое '
    'обращение отдельно. Найди, кому в памяти уже принадлежит это имя, и сверь его '
    'приметы с рисунком. Имя в обращении обычно обозначает адресата. По хвосту пузыря, '
    'ответу и смене реплик установи говорящего и того, кому он говорит. Проверь их роли '
    'ещё по одной реплике или другому кадру. Если чтение противоречит прежней записи, '
    'укажи конкретное свидетельство или оставь спорную роль неопределённой в uncertain. '
    'При сомнении пропусти спорное имя в names. Не объединяй тёзок. Согласуй вывод '
    'о лицах с пересказом, event, действиями и владельцами предметов. Не переноси '
    'палитру на другого человека по имени.')


def analyze(rows,index,selected,overview,record,provider,ask=None):
    """The first image is always the target. Neighbour thumbnails never replace its scan."""
    ask=ask or ai.ask
    number=index+1
    memory=ai_memory.compact(record,number)
    # The transport is bounded. The local resolver can check all verified occurrences.
    full=context.palette(record['pages'],number)
    earlier=[p for p in record['pages'] if p['number']<number]
    state={tuple(k):v for k,v in max(earlier,key=lambda p:p['number'],default={}).get('wardrobe',[])}
    group=next((x for x in overview if number in x['numbers']),{})
    cast={}
    for section in [group,*overview]:
        if not section:
            continue
        for c in section['cast']:
            cast.setdefault(c['owner'],c)
    # Long books retain the opening, the surrounding sequence and the ending.
    focus=overview.index(group) if group else 0
    story=overview if len(overview)<=12 else [
        overview[j] for j in sorted({0,len(overview)-1,*range(max(0,focus-5),min(len(overview),focus+5))})]
    data=dict(number=number,images=['current original'],memory=memory,
              overview={k:group[k] for k in ('summary','continuity') if k in group},
              story=[dict(numbers=s['numbers'],summary=s['summary'][:380]) for s in story],cast=list(cast.values())[:20],
              wardrobe=[(list(k),v) for k,v in state.items()][-28:])
    images=[source(rows[index])]
    cover=next((i for i in selected if rows[i]['mode']=='preserve'),None)
    order=[index-1,index+1,cover]
    for j in dict.fromkeys(order):
        if j in selected and j!=index:
            im=source(rows[j])
            im.thumbnail((720,896),Image.Resampling.LANCZOS)
            data['images'].append(('color original ' if rows[j]['mode']=='preserve' else 'context ')+str(j+1))
            images.append(im)
    for attempt in range(2):
        answer=ask(provider,'page',data,images)
        try:
            ctx,_=compile_page(answer,full,state,cover is not None)
        except ValueError as err:
            if attempt:
                raise ValueError(f'Лист {number}. Не удалось собрать проверенный план. {str(err)[:135]}') from err
            data['review']='Проверка отклонила черновик. Уточните только видимое. Не пропускайте панели. Сократите английские поля. '+str(err)[:150]
            continue
        if (not attempt and cover is None and not memory['base_tones']
                and achromatic(ctx['observations'])):
            data['review']=('Весь план получился серым. Выбери для основного предмета конкретный '
                'насыщенный цвет, а для разных материалов окружения согласованные оттенки. '
                'Отсутствие обложки разрешает творческий выбор. В tone запиши цвет, а не яркость. '
                'В scene укажи действие без названий цветов. Сохрани форму и детали.')
            continue
        ctx.update(page_reading(answer,ctx['observations']))
        disputes=address_conflicts(ctx['names'],memory['people'])
        if disputes and not attempt:
            # Share the existing retry budget with validation. Only re-read
            # the plan, before any pixels have been rendered.
            data['address_check']=disputes[:8]
            data['review']=ADDRESS_REVIEW
            continue
        earlier=data.get('address_check',[])
        if earlier or disputes:
            resolved={(context.key(r['name']).replace('ё','е'),context.key(r['owner']))
                      for r in ctx['names']}
            pending=[r for r in earlier if
                     (context.key(r['name']).replace('ё','е'),context.key(r['earlier'])) not in resolved]
            ctx['name_check']=dict(rechecked=bool(earlier),initial=earlier,
                                   unresolved=disputes+[r for r in pending if r not in disputes])
        # An explicit trace to the original naming panel is separate from the
        # model's prose. Reusing the ID is not a new independent observation.
        visible={context.key(o['owner']) for o in ctx['observations']}
        supplied={context.key(m['owner']) for m in ctx['names']}
        ctx['linked_people']=[p for p in memory['people']
                              if context.key(p['owner']) in visible-supplied]
        ctx.update(provider=provider,policy=fingerprint(ai.contract('page')),analysis=answer,
                   overview=group.get('summary',''))
        return ctx
